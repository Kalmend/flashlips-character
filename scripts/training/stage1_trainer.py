"""
Trainer class for Stage 1 (Visual Editor + Lips Encoder) training.

Encapsulates training logic, checkpointing, and logging for better
code organization and testability.

Runs on one device, or as one rank of a DistributedDataParallel job (when
torch.distributed is initialised): every rank trains on its own shard of the
data and gradients are averaged across ranks at each optimizer step; rank 0
alone keeps the EMA weights, validates, logs and writes checkpoints.
"""

import logging
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader


def _compile(model: torch.nn.Module) -> torch.nn.Module:
    """torch.compile with inductor when Triton is available, else CUDA Graphs.

    - reduce-overhead (inductor): fused CUDA kernels via Triton — fastest, but
      Triton is not available on Windows.
    - cudagraphs: replays the captured CUDA Graph — same latency reduction,
      no Triton required.
    """
    try:
        import triton  # noqa: F401  (presence check only)
        return torch.compile(model, mode='reduce-overhead')
    except ImportError:
        return torch.compile(model, backend='cudagraphs')


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove the '_orig_mod.' prefix that torch.compile adds to state_dict keys.

    When a model is wrapped by torch.compile, state_dict() returns keys like
    '_orig_mod.layer.weight'. Loading that into an uncompiled model (e.g. EMA)
    requires stripping the prefix first.
    """
    return {k.removeprefix('_orig_mod.'): v for k, v in state_dict.items()}


class _VisualEditorDDP(DistributedDataParallel):
    """DDP wrapper of a VisualEditor that also exposes its encode().

    The training strategies call visual_editor.encode() (frozen VAE, no gradient,
    nothing to synchronise) besides the forward pass, which goes through DDP.
    """

    def encode(self, *args, **kwargs) -> torch.Tensor:
        return self.module.encode(*args, **kwargs)


from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data.latent_cache import CACHED_SUFFIX, FLIPPED_KEY, LATENT_KEYS, REFERENCE_KEY, LatentCache, PartialLatents
from ..models import (
    FlashLipsEncoder,
    VisualEditor,
    load_flashlips_encoder,
    load_visual_editor,
    save_flashlips_encoder,
    save_visual_editor,
)
from ..models.config import VISUAL_EDITOR_CONFIG
from .losses import VisualEditorLoss
from .training_strategy import (
    CROSS_REFERENCE_VISIBLE,
    CROSS_TARGETS_APPEARANCE,
    TrainingStrategy,
    create_strategy,
)

logger = logging.getLogger(__name__)


def _sync_summary(metrics: Dict[str, float]) -> str:
    """One log line of a sync validation (evaluation.validation.sync_summary): self-driven
    Sync-C, opening ratio and the opening's correlation with the reference's, then the
    cross-driven Sync-C, spread ratio and the opening's correlation with the driver, the
    edited frame and the reference. Imported here, as train_stage1 imports the check,
    only when a sync validation runs."""
    from ..evaluation.validation import sync_summary

    return sync_summary(metrics)


class Stage1Trainer:
    """
    Trainer for Stage 1: Joint training of Lips Encoder and Visual Editor.
    
    Handles:
    - Model initialization and loading
    - Training loop orchestration with advanced features
    - Gradient accumulation for larger effective batch sizes
    - Mixed precision training (AMP) for speed
    - Exponential moving average (EMA) for stable models
    - Learning rate warmup for stable initialization
    - Validation
    - Checkpointing and logging
    - Learning rate scheduling
    
    Args:
        lips_encoder: Lips encoder model
        visual_editor: Visual editor model
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        output_dir: Directory for checkpoints
        log_dir: Directory for TensorBoard logs
        training_strategy: A strategy name for training_strategy.create_strategy, or a
            TrainingStrategy (default: "self_recon")
        gradient_accumulation_steps: Number of steps to accumulate gradients (default: 1)
        use_amp: Whether to use automatic mixed precision (default: True if CUDA)
        use_ema: Whether to use exponential moving average (default: True)
        ema_decay: EMA decay rate (default: 0.999)
        total_epochs: Total number of training epochs (used to calculate proportional warmup/patience)
        lr_schedule_pct: Percentage of total_epochs for warmup and patience (default: 0.05 = 5%)
        val_every_n_epochs: Validate every N epochs; the last epoch is always validated.
            The best and EMA-best checkpoints are chosen among the validated epochs only
            (default: 1, every epoch)
        sync_validation: Lip sync and mouth opening on a held-out clip, self- and
            cross-driven, called as sync_validation(lips_encoder, visual_editor) ->
            {'sync_c': ..., 'opening_ratio': ..., 'cross_sync_c': ...,
            'cross_opening_std_ratio': ..., 'cross_opening_corr': ...,
            'cross_opening_corr_edited': ..., ...}
            (evaluation.validation.Stage1SyncValidation). Rank 0 runs it on the
            validation epochs, for the live and the EMA models, logs it under 'sync/' and
            'sync_ema/', and saves the models of the highest self-driven Sync-C as
            *_best_sync.pt and *_ema_best_sync.pt. None: off (default)
        keep_ema_every_n_epochs: Keep the EMA models of every Nth epoch as
            lips_encoder_ema_epochNNN.pt and visual_editor_ema_epochNNN.pt (NNN the 0-based
            epoch, as in *_latest_epochNNN.pt), so that the epoch can be chosen afterwards
            with the evaluation harness. Needs use_ema. 0: off (default)
        cross_fraction: The share of cross-reconstruction batches of the "mixed" strategy
            (training_strategy.MixedStrategy), which requires it. None (default) for the
            other strategy names and for a TrainingStrategy given built; set, it raises
            ValueError there
        cross_reference: The reference of the cross-reconstruction batches, one of
            training_strategy.CROSS_REFERENCES (default CROSS_REFERENCE_VISIBLE), for the
            strategy create_strategy builds from a name, which refuses an unknown one and a
            blanked one without cross batches. Another value with a TrainingStrategy given
            built raises ValueError
        cross_targets: The loss targets of the cross-reconstruction batches, one of
            training_strategy.CROSS_TARGETS (default CROSS_TARGETS_APPEARANCE), for the
            strategy create_strategy builds from a name, which refuses unknown ones and shape
            ones where they do not apply. Another value with a TrainingStrategy given built
            raises ValueError. A strategy whose needs_shape_judge is set (shape targets) gets
            the EMA lips encoder as its shape judge, in training and in both validations:
            it needs use_ema, and every rank keeps the EMA lips encoder for it
        provenance: Entries merged into the extra_state of every checkpoint saved, the
            editor's and the lips encoder's, live, EMA and final: what the models were
            trained on (train_stage1 records the frames' crop, models/provenance.py
            crop_record). None: nothing (default)
        latent_cache: The datasets' latent cache (VisualEditorDataset.latent_cache), which
            the latents a step encodes for samples it holds none of are written to; needed
            when the batches come with a latent cache's latents. None: none (default)

    Example:
        >>> trainer = Stage1Trainer(
        ...     lips_encoder, visual_editor,
        ...     gradient_accumulation_steps=4,  # Effective batch_size *= 4
        ...     use_amp=True,  # Faster training on GPU
        ...     use_ema=True,  # More stable models
        ... )
        >>> trainer.train(train_loader, val_loader, epochs=100)
    """
    
    def __init__(
        self,
        lips_encoder: FlashLipsEncoder,
        visual_editor: VisualEditor,
        criterion: VisualEditorLoss,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        output_dir: Path,
        log_dir: Optional[Path] = None,
        training_strategy: Optional[str] = None,
        gradient_accumulation_steps: int = 1,
        use_amp: bool = None,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        total_epochs: int = 100,
        lr_schedule_pct: float = 0.05,
        lr_min: float = 0.0,
        use_compile: bool = False,
        use_gradient_checkpointing: bool = False,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
        log_interval: int = 1,
        val_every_n_epochs: int = 1,
        sync_validation: Optional[Callable[[nn.Module, nn.Module], Dict[str, float]]] = None,
        keep_ema_every_n_epochs: int = 0,
        cross_fraction: Optional[float] = None,
        cross_reference: str = CROSS_REFERENCE_VISIBLE,
        cross_targets: str = CROSS_TARGETS_APPEARANCE,
        provenance: Optional[Mapping[str, Any]] = None,
        latent_cache: Optional[LatentCache] = None,
    ):
        self.lips_encoder = lips_encoder
        self.visual_editor = visual_editor
        self.provenance = dict(provenance or {})
        self.latent_cache = latent_cache
        # Latents encoded for the cache, on their way to the host: written at the next
        # micro-batch or at the end of the pass (_write_latents), so a step never waits for
        # the GPU to hand them over
        self._unwritten_latents: List[tuple] = []
        self.criterion = criterion.to(device)  # Move criterion to device (VGG/VGGFace have parameters)
        self.optimizer = optimizer
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Distributed data parallel: one process per GPU (torchrun), rank 0 is the main one.
        self.distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.is_main = self.rank == 0

        # Micro-batches between read-backs of the losses from the device. The losses of
        # every micro-batch are still logged; reading them once per interval avoids a GPU
        # sync on each micro-batch.
        if log_interval < 1:
            raise ValueError(f"log_interval must be >= 1, got {log_interval}")
        self.log_interval = log_interval

        if val_every_n_epochs < 1:
            raise ValueError(f"val_every_n_epochs must be >= 1, got {val_every_n_epochs}")
        self.val_every_n_epochs = val_every_n_epochs
        self.sync_validation = sync_validation if self.is_main else None

        if keep_ema_every_n_epochs < 0:
            raise ValueError(f"keep_ema_every_n_epochs must be >= 0, got {keep_ema_every_n_epochs}")
        if keep_ema_every_n_epochs and not use_ema:
            raise ValueError("keep_ema_every_n_epochs keeps the EMA models: it needs use_ema")
        self.keep_ema_every_n_epochs = keep_ema_every_n_epochs

        # Training strategy
        if training_strategy is None:
            training_strategy = VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY
        if isinstance(training_strategy, str):
            self.strategy = create_strategy(
                training_strategy,
                sigma_max=sigma_max,
                corrupt_probability=corrupt_probability,
                cross_fraction=cross_fraction,
                cross_reference=cross_reference,
                cross_targets=cross_targets,
            )
        elif (cross_fraction is not None or cross_reference != CROSS_REFERENCE_VISIBLE
              or cross_targets != CROSS_TARGETS_APPEARANCE):
            raise ValueError(
                "cross_fraction, cross_reference and cross_targets set the strategy "
                "create_strategy builds from a name; the strategy given is already built "
                f"({training_strategy.get_description()})"
            )
        else:
            self.strategy = training_strategy
        self.needs_shape_judge = self.strategy.needs_shape_judge
        if self.needs_shape_judge and not use_ema:
            raise ValueError(
                "The cross-reconstruction batches' shape targets (training.cross_targets=shape) "
                "read the mouth with the EMA lips encoder: they need performance.ema."
            )

        # Advanced training features
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        
        # Calculate proportional warmup (minimum 1 epoch)
        self.warmup_epochs = max(1, int(total_epochs * lr_schedule_pct))
        cosine_epochs = max(1, total_epochs - self.warmup_epochs)
        
        # Auto-detect AMP support
        if use_amp is None:
            use_amp = torch.cuda.is_available()
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler('cuda') if use_amp else None

        # Gradient checkpointing: applied at construction time via VisualEditor param.
        # The flag is stored so _create_ema_model can replicate the setting.
        self.use_gradient_checkpointing = use_gradient_checkpointing
        if use_gradient_checkpointing and hasattr(visual_editor, 'unet'):
            visual_editor.unet.use_gradient_checkpointing = True
            logger.info("Gradient checkpointing enabled on UNet")

        # torch.compile: traces the two trainable modules once and emits fused
        # CUDA kernels. First batch is slow (~10s compilation); every subsequent
        # batch is faster. Disabled on CPU (no benefit).
        # EMA and criterion are NOT compiled (eval-only / infrequently called).
        if use_compile and torch.cuda.is_available():
            try:
                import triton  # noqa: F401
                backend_desc = "inductor/reduce-overhead"
            except ImportError:
                backend_desc = "cudagraphs (Triton not available)"
            logger.info("Compiling lips_encoder and visual_editor.unet (%s)...", backend_desc)
            self.lips_encoder = _compile(lips_encoder)
            visual_editor.unet = _compile(visual_editor.unet)
            logger.info("torch.compile done")
        
        # The modules a training step calls: DDP wrappers when distributed (their forward
        # and backward average the gradients across ranks), else the modules themselves.
        # Validation, EMA and checkpoints use the modules themselves.
        if self.distributed:
            device_ids = [device.index] if device.type == "cuda" else None
            # gradient_as_bucket_view: gradients live in DDP's communication buckets
            # instead of a second copy of every gradient.
            self.step_lips_encoder = DistributedDataParallel(
                self.lips_encoder, device_ids=device_ids, gradient_as_bucket_view=True,
            )
            self.step_visual_editor = _VisualEditorDDP(
                visual_editor, device_ids=device_ids, gradient_as_bucket_view=True,
            )
        else:
            self.step_lips_encoder = self.lips_encoder
            self.step_visual_editor = visual_editor

        # Exponential Moving Average for stable models; rank 0 keeps it (and saves it).
        self.use_ema = use_ema and self.is_main
        self.ema_decay = ema_decay
        if self.use_ema:
            self.ema_lips_encoder = self._create_ema_model(lips_encoder)
            self.ema_visual_editor = self._create_ema_model(visual_editor)
        elif self.needs_shape_judge:
            # The other ranks keep the EMA lips encoder alone, as their shape judge. Their
            # weights follow rank 0's; their BatchNorm statistics are each rank's own, which
            # DDP sets to rank 0's at every forward before the rank's batch updates them.
            self.ema_lips_encoder = self._create_ema_model(lips_encoder)
        
        # TensorBoard logging (rank 0)
        if log_dir is None:
            log_dir = self.output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir) if self.is_main else None
        
        # LR scheduler: cosine decay over epochs after warmup.
        # ReduceLROnPlateau is unsuitable here because consistently improving
        # loss resets the patience counter before it fires.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=lr_min
        )
        
        # Training state; the live and the EMA models each keep their best validation loss
        # and their best Sync-C.
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_ema_val_loss = float('inf')
        self.best_sync_c = float('-inf')
        self.best_ema_sync_c = float('-inf')
        
        # Base learning rates of the warmup and the cosine (restore_schedule replaces
        # them on resume: the optimizer's rates are decayed by then)
        self.base_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
        
        logger.info(
            f"Trainer initialized: strategy={self.strategy.get_description()}, "
            f"grad_accum={gradient_accumulation_steps}, "
            f"amp={use_amp}, ema={use_ema}, warmup={self.warmup_epochs} epochs ({lr_schedule_pct*100:.0f}%), "
            f"cosine decay for remaining epochs, "
            f"compile={use_compile}, grad_ckpt={use_gradient_checkpointing}, "
            f"ranks={self.world_size}, log_interval={log_interval}, "
            f"val_every_n_epochs={val_every_n_epochs}"
        )
    
    def _create_ema_model(self, model: nn.Module) -> nn.Module:
        """Create EMA copy of model."""
        import copy
        if isinstance(model, VisualEditor) and model.freeze_vae:
            ema_model = VisualEditor(
                z_lips_dim=model.z_lips_dim,
                vae_model_id=model.vae_model_id,
                freeze_vae=True,
                vae=model.vae,  # share frozen VAE to avoid duplicating weights
                ref_proj_channels=model.ref_proj_channels,
                unet_base_channels=model.unet_base_channels,
                unet_channel_mults=model.unet_channel_mults,
                use_gradient_checkpointing=False,  # EMA is eval-only; no backward needed
                editor_mask=model.editor_mask,
                input_size=model.input_size,
            )
            ema_model.ref_proj.load_state_dict(_strip_compile_prefix(model.ref_proj.state_dict()))
            ema_model.unet.load_state_dict(_strip_compile_prefix(model.unet.state_dict()))
        else:
            ema_model = copy.deepcopy(model)
        ema_device = next(model.parameters()).device
        ema_model.to(ema_device)
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad = False
        return ema_model
    
    def _update_ema(self):
        """Update the EMA models from the live ones.

        Trainable parameters are averaged with ema_decay. Buffers (BatchNorm running
        statistics and num_batches_tracked) are copied: they are statistics of the data,
        not weights, and the EMA model is evaluated on the same data.

        The ranks other than 0 keep and update the EMA lips encoder alone when it is the
        shape judge (needs_shape_judge).

        Raises:
            KeyError: a parameter or buffer of a live model has no counterpart in its EMA model.
        """
        if not self.use_ema and not self.needs_shape_judge:
            return

        def ema_counterpart(ema_tensors: Dict[str, torch.Tensor], name: str, kind: str) -> torch.Tensor:
            # torch.compile wraps compiled sub-modules and inserts '_orig_mod' into
            # parameter and buffer paths (e.g. 'unet._orig_mod.layer.weight' when unet is
            # compiled, or '_orig_mod.layer.weight' when the whole model is compiled).
            # The EMA model is always uncompiled, so its names have no such prefix.
            # Stripping '_orig_mod' path components is the accepted workaround.
            # See: https://github.com/pytorch/pytorch/issues/101107
            ema_name = '.'.join(p for p in name.split('.') if p != '_orig_mod')
            ema_tensor = ema_tensors.get(ema_name)
            if ema_tensor is None:
                raise KeyError(f"The EMA model has no {kind} '{ema_name}' (live model: '{name}')")
            return ema_tensor

        def update(ema_model: nn.Module, model: nn.Module) -> None:
            ema_params = dict(ema_model.named_parameters())
            for name, param in model.named_parameters():
                ema_param = ema_counterpart(ema_params, name, "parameter")
                if param.requires_grad:
                    ema_param.mul_(self.ema_decay).add_(param, alpha=1 - self.ema_decay)
            ema_buffers = dict(ema_model.named_buffers())
            for name, buffer in model.named_buffers():
                ema_counterpart(ema_buffers, name, "buffer").copy_(buffer)

        with torch.no_grad():
            update(self.ema_lips_encoder, self.lips_encoder)
            if self.use_ema:
                update(self.ema_visual_editor, self.visual_editor)

    def _shape_judge(self) -> Dict[str, nn.Module]:
        """The strategy's shape_judge argument when it needs_shape_judge, the EMA lips
        encoder; else no argument."""
        return {'shape_judge': self.ema_lips_encoder} if self.needs_shape_judge else {}

    def restore_schedule(self, extra_state: Dict) -> None:
        """Continue the learning-rate schedule of the run a checkpoint comes from: its
        warmup base rates and its cosine scheduler's state (save_checkpoint stores both).

        Args:
            extra_state: The checkpoint's extra_state.

        Raises:
            KeyError: the checkpoint holds no schedule state, so the run could not
                continue on the schedule its config asks for.
        """
        missing = [key for key in ('scheduler_state', 'base_lrs') if key not in extra_state]
        if missing:
            raise KeyError(
                f"The checkpoint has no {missing}: a resumed run could not follow its "
                "learning-rate schedule. Start a new run instead of resuming this one."
            )
        self.scheduler.load_state_dict(extra_state['scheduler_state'])
        self.base_lrs = list(extra_state['base_lrs'])

    def _apply_warmup_lr(self, epoch: int):
        """
        Apply learning rate warmup.
        
        Linear warmup from 0 to base_lr over warmup_epochs.
        
        Args:
            epoch: Current epoch
        """
        if epoch < self.warmup_epochs:
            # Linear warmup
            scale = (epoch + 1) / self.warmup_epochs
            for i, param_group in enumerate(self.optimizer.param_groups):
                param_group['lr'] = self.base_lrs[i] * scale
        else:
            # After warmup, leave LR scheduling to the scheduler.
            return
    
    def _batch_to_device(self, batch: Dict) -> Dict[str, Any]:
        """The strategy inputs of a batch, on the device (copies are asynchronous from
        pinned memory). The latents are the dataset's pre-computed ones, None when it has
        none; when its samples come with a latent cache's (VisualEditorDataset's
        latent_cache), the PartialLatents that encode the missing rows the strategy uses,
        which the trainer writes to its latent_cache (_write_latents).

        Raises:
            ValueError: the batch holds a latent cache's latents and the trainer has no
                latent_cache to store the latents it encodes in.
        """
        def to_device(key: str) -> Optional[torch.Tensor]:
            value = batch.get(key)
            return None if value is None else value.to(self.device, non_blocking=True)

        def latents(key: str):
            value = to_device(key)
            if value is None or key + CACHED_SUFFIX not in batch:
                return value
            if self.latent_cache is None:
                raise ValueError(
                    "The batch holds latents read from a latent cache, and the trainer has no latent_cache "
                    "to store the ones it encodes in: give it the dataset's (VisualEditorDataset.latent_cache)"
                )
            group, of = LATENT_KEYS[key]
            frames = np.asarray(batch["frame_idx"] if of == "frame" else batch[REFERENCE_KEY])
            flipped = np.asarray(batch[FLIPPED_KEY], dtype=bool)

            def store(positions: np.ndarray, rows: torch.Tensor) -> None:
                if rows.is_cuda:
                    host = torch.empty(rows.shape, dtype=rows.dtype, pin_memory=True)
                    host.copy_(rows, non_blocking=True)
                    copied = torch.cuda.Event()
                    copied.record()
                else:
                    host, copied = rows, None
                self._unwritten_latents.append((group, frames[positions], flipped[positions], host, copied))

            return PartialLatents(value, np.asarray(batch[key + CACHED_SUFFIX], dtype=bool), store)

        return dict(
            gt_frame=to_device('target'),
            gt_frame_masked=to_device('target_masked'),
            ref_frame=to_device('reference'),
            gt_mask=to_device('mouth_mask'),
            ref_mask=to_device('reference_mask'),
            gt_editor_mask=to_device('editor_mask'),
            ref_editor_mask=to_device('reference_editor_mask'),
            lips_mask=to_device('lips_mask'),
            blendshapes=to_device('blendshapes'),
            z_gt=latents('z_target'),
            z_gt_masked=latents('z_target_masked'),
            z_ref=latents('z_reference'),
            z_cross_input=latents('z_reference_masked'),
        )

    def _write_latents(self) -> None:
        """Write the latents encoded for the cache to the latent cache, once each has reached
        the host (rows first, then their flags: LatentCache.store)."""
        for group, frames, flipped, host, copied in self._unwritten_latents:
            if copied is not None:
                copied.synchronize()
            self.latent_cache.store(group, frames, flipped, host.numpy())
        self._unwritten_latents = []

    def _barrier(self) -> None:
        """Wait for every rank (no-op on one device)."""
        if self.distributed:
            if self.device.type == "cuda":
                dist.barrier(device_ids=[self.device.index])
            else:
                dist.barrier()

    def _read_losses(self, pending: List[Dict[str, torch.Tensor]]) -> List[Dict[str, float]]:
        """Copy the buffered per-micro-batch losses to the host in one transfer.

        When distributed, each value is first averaged across ranks, so every rank
        reads the loss of the whole global micro-batch.
        """
        flat = torch.stack([v.detach().float().reshape(()) for losses in pending for v in losses.values()])
        if self.distributed:
            dist.all_reduce(flat)
            flat /= self.world_size
        values = iter(flat.cpu().tolist())
        return [{key: next(values) for key in losses} for losses in pending]

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch with gradient accumulation and mixed precision.

        The losses stay on the device and are read back every log_interval
        micro-batches (and at the end of the epoch); TensorBoard still gets the
        losses of every micro-batch, at the same global steps.
        
        Args:
            dataloader: Training dataloader

        Returns:
            Dictionary of average losses: each key over the micro-batches whose losses have
            it (a mixed strategy's 'self_*' and 'cross_*' keys over the batches of their kind)
        """
        self.step_lips_encoder.train()
        self.step_visual_editor.train()
        
        # Apply learning rate warmup
        self._apply_warmup_lr(self.current_epoch)
        current_lr = self.optimizer.param_groups[0]['lr']
        
        total_losses, loss_counts = {}, {}
        n_batches = 0
        accumulation_count = 0
        
        total_batches = len(dataloader)
        trainable_params = list(self.lips_encoder.parameters()) + list(self.visual_editor.parameters())

        # Losses not yet read back, the global step of the first, and the samples seen
        # since the last read-back (for the throughput).
        pending: List[Dict[str, torch.Tensor]] = []
        pending_first_step = 0
        interval_samples = 0
        interval_start = time.perf_counter()
        
        # Configure tqdm for smooth updates (avoid buffering issues)
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {self.current_epoch}",
            mininterval=0.2,  # Update at least every 0.2 seconds
            miniters=1,  # Update every iteration (but throttled by mininterval)
            file=sys.stdout,  # Force stdout to avoid hidden stderr in some terminals
            dynamic_ncols=True,  # Adjust width to terminal
            disable=not self.is_main,
        )
        for batch_idx, batch in enumerate(pbar):
            self._write_latents()  # the previous micro-batch's, copied to the host by now
            inputs = self._batch_to_device(batch)
            global_step = self.current_epoch * total_batches + batch_idx
            if not pending:
                pending_first_step = global_step

            accumulation_count += 1
            # Optimizer step (every accumulation window or at last batch)
            is_last_batch = batch_idx == (total_batches - 1)
            is_optimizer_step = (
                accumulation_count % self.gradient_accumulation_steps == 0 or is_last_batch
            )

            with ExitStack() as stack:
                # Between optimizer steps, DDP accumulates gradients locally; the backward
                # of the step's last micro-batch averages them across ranks.
                if self.distributed and not is_optimizer_step:
                    stack.enter_context(self.step_lips_encoder.no_sync())
                    stack.enter_context(self.step_visual_editor.no_sync())

                # Forward pass with AMP
                # fp16 (not bf16): Turing GPUs such as the T4 have no bf16 support.
                with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
                    # Use training strategy to compute losses
                    # Strategy handles self-recon, cross-recon, or a mix
                    losses = self.strategy.compute_losses(
                        batch_idx=batch_idx,
                        epoch=self.current_epoch,
                        lips_encoder=self.step_lips_encoder,
                        visual_editor=self.step_visual_editor,
                        criterion=self.criterion,
                        device=self.device,
                        **inputs,
                        **self._shape_judge(),
                    )

                    # Scale loss for gradient accumulation
                    # Always scale by intended accumulation steps for consistent learning rate
                    loss = losses['total'] / self.gradient_accumulation_steps

                # Backward pass with gradient scaling
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

            if is_optimizer_step:
                # Unscale gradients for clipping
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=VISUAL_EDITOR_CONFIG.GRAD_CLIP_NORM)
                
                # Optimizer step
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Update EMA
                self._update_ema()

            pending.append({key: value.detach() for key, value in losses.items()})
            interval_samples += inputs['gt_frame'].shape[0] * self.world_size
            n_batches += 1

            if len(pending) < self.log_interval and not is_last_batch:
                continue

            # Read back the buffered losses (the one sync of the interval)
            for offset, step_losses in enumerate(self._read_losses(pending)):
                step = pending_first_step + offset
                for key, value in step_losses.items():
                    total_losses[key] = total_losses.get(key, 0.0) + value
                    loss_counts[key] = loss_counts.get(key, 0) + 1
                if self.is_main:
                    for key, value in step_losses.items():
                        self.writer.add_scalar(f'train/{key}', value, step)
                    # Diagnostic: Check for NaN in individual loss components
                    if not math.isfinite(step_losses['total']):
                        pbar.write(f"NaN/Inf detected in total loss at step {step}! Checking components:")
                        for key, value in step_losses.items():
                            state = "NaN/Inf" if not math.isfinite(value) else "OK"
                            pbar.write(f"  {key}: {value:.4f} ({state})")
            elapsed = time.perf_counter() - interval_start
            if self.is_main:
                samples_per_s = interval_samples / elapsed
                self.writer.add_scalar('perf/samples_per_s', samples_per_s, global_step)
                pbar.set_postfix({
                    'loss': f"{step_losses['total']:.4f}",
                    'l1_pix': f"{step_losses['l1_pixel_masked']:.4f}",
                    'lr': f"{current_lr:.2e}",
                    'samples/s': f"{samples_per_s:.2f}",
                })
            pending = []
            interval_samples = 0
            interval_start = time.perf_counter()
        self._write_latents()

        # Average losses
        if n_batches == 0:
            logger.warning("No batches processed in epoch!")
            return {key: 0.0 for key in ['total', 'l1_latent', 'l1_pixel_masked', 'vgg', 'vggface']}
        
        avg_losses = {k: v / loss_counts[k] for k, v in total_losses.items()}

        return avg_losses

    def _evaluate(
        self,
        dataloader: DataLoader,
        lips_encoder: nn.Module,
        visual_editor: nn.Module,
        tag: str,
    ) -> Dict[str, float]:
        """Average validation losses of the given models, logged to TensorBoard under `tag`.

        Each batch is measured with the strategy's validation losses, which are the same
        measurement in every epoch, so epochs can be compared. A strategy that needs a
        shape judge gets the EMA lips encoder, whichever models are validated.
        """
        lips_encoder.eval()
        visual_editor.eval()

        total_losses = {}
        n_batches = 0

        with torch.no_grad():
            pbar = tqdm(
                dataloader,
                desc=f"Validation ({tag})",
                mininterval=0.2,
                miniters=1,
                file=sys.stdout,
                dynamic_ncols=True,
            )
            for batch_idx, batch in enumerate(pbar):
                self._write_latents()
                losses = self.strategy.compute_validation_losses(
                    batch_idx=batch_idx,
                    epoch=self.current_epoch,
                    lips_encoder=lips_encoder,
                    visual_editor=visual_editor,
                    criterion=self.criterion,
                    device=self.device,
                    **self._batch_to_device(batch),
                    **self._shape_judge(),
                )

                # Accumulate losses
                for key, value in losses.items():
                    if key not in total_losses:
                        total_losses[key] = 0.0
                    total_losses[key] += value.item()

                n_batches += 1
        self._write_latents()

        # Average losses
        if n_batches == 0:
            logger.warning("No batches processed in validation!")
            return {key: 0.0 for key in ['total', 'l1_latent', 'l1_pixel_masked', 'vgg', 'vggface']}

        avg_losses = {k: v / n_batches for k, v in total_losses.items()}

        # Log to tensorboard
        for key, value in avg_losses.items():
            self.writer.add_scalar(f'{tag}/{key}', value, self.current_epoch)

        return avg_losses

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Validate the live models (rank 0 only when distributed); logged under 'val/'.

        Args:
            dataloader: Validation dataloader

        Returns:
            Dictionary of average losses
        """
        return self._evaluate(dataloader, self.lips_encoder, self.visual_editor, 'val')

    def validate_ema(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate the EMA models (rank 0 only); logged under 'val_ema/'."""
        return self._evaluate(dataloader, self.ema_lips_encoder, self.ema_visual_editor, 'val_ema')

    def _evaluate_sync(self, lips_encoder: nn.Module, visual_editor: nn.Module, tag: str) -> Dict[str, float]:
        """sync_validation of the given models, logged to TensorBoard under `tag`, with
        the ground truth's Sync-C as `tag`/gt_sync_c for comparison."""
        metrics = self.sync_validation(lips_encoder, visual_editor)
        for key, value in metrics.items():
            self.writer.add_scalar(f'{tag}/{key}', value, self.current_epoch)
        ground_truth = getattr(self.sync_validation, 'ground_truth', None)
        if ground_truth is not None:
            self.writer.add_scalar(f'{tag}/gt_sync_c', ground_truth['sync_c'], self.current_epoch)
        return metrics

    def validate_sync(self) -> Dict[str, float]:
        """Lip sync and mouth opening of the live models (rank 0 only); logged under 'sync/'."""
        return self._evaluate_sync(self.lips_encoder, self.visual_editor, 'sync')

    def validate_sync_ema(self) -> Dict[str, float]:
        """Lip sync and mouth opening of the EMA models (rank 0 only); logged under 'sync_ema/'."""
        return self._evaluate_sync(self.ema_lips_encoder, self.ema_visual_editor, 'sync_ema')
    
    def save_checkpoint(
        self,
        epoch: int,
        val_losses: Optional[Dict[str, float]],
        is_best: bool = False,
        ema_val_losses: Optional[Dict[str, float]] = None,
        is_ema_best: bool = False,
        sync_metrics: Optional[Dict[str, float]] = None,
        is_best_sync: bool = False,
        ema_sync_metrics: Optional[Dict[str, float]] = None,
        is_ema_best_sync: bool = False,
    ):
        """
        Save model checkpoints (latest and best only to save disk space).

        Saves:
        - "latest_epochXXX" checkpoint (for resuming training, includes epoch number)
        - "best" checkpoint (best validation loss of the live models)
        - EMA versions of both when EMA is on; "ema_best" when the EMA models' own
          validation loss is the best so far
        - "best_sync" / "ema_best_sync" when the live / EMA models' Sync-C on the sync
          validation clip is the best so far

        Old "latest" checkpoints are automatically deleted.

        Args:
            epoch: Current epoch number
            val_losses: Validation losses of the live models for this epoch; None when
                the epoch was not validated (see val_every_n_epochs)
            is_best: Whether the live models are the best so far
            ema_val_losses: Validation losses of the EMA models for this epoch; None
                when the epoch was not validated or EMA is off
            is_ema_best: Whether the EMA models are the best so far
            sync_metrics, ema_sync_metrics: The sync validation of the live / EMA models
                for this epoch; None when not run
            is_best_sync, is_ema_best_sync: Whether the live / EMA models have the best
                Sync-C so far
        """
        extra_state = {
            **self.provenance,
            'val_losses': val_losses,
            'sync_metrics': sync_metrics,
            'best_val_loss': self.best_val_loss,
            'best_ema_val_loss': self.best_ema_val_loss,
            'best_sync_c': self.best_sync_c,
            'best_ema_sync_c': self.best_ema_sync_c,
            'use_ema': self.use_ema,
            'gradient_accumulation_steps': self.gradient_accumulation_steps,
            # The learning-rate schedule, for resume (restore_schedule)
            'scheduler_state': self.scheduler.state_dict(),
            'base_lrs': list(self.base_lrs),
        }
        ema_extra_state = {**extra_state, 'val_losses': ema_val_losses, 'sync_metrics': ema_sync_metrics}
        
        # Delete old "latest" checkpoints before saving new ones
        for pattern in [
            "lips_encoder_latest_epoch*.pt",
            "visual_editor_latest_epoch*.pt",
            "lips_encoder_ema_latest_epoch*.pt",
            "visual_editor_ema_latest_epoch*.pt",
        ]:
            for old_ckpt in self.output_dir.glob(pattern):
                try:
                    old_ckpt.unlink()
                    logger.debug(f"Deleted old checkpoint: {old_ckpt.name}")
                except Exception as e:
                    logger.warning(f"Failed to delete old checkpoint {old_ckpt.name}: {e}")
        
        # Save as "latest_epochXXX" (for resuming)
        save_flashlips_encoder(
            self.lips_encoder,
            self.optimizer,
            epoch,
            self.output_dir,
            filename=f"lips_encoder_latest_epoch{epoch:03d}.pt",
            extra_state=extra_state,
        )
        
        save_visual_editor(
            self.visual_editor,
            self.optimizer,
            epoch,
            self.output_dir,
            filename=f"visual_editor_latest_epoch{epoch:03d}.pt",
            extra_state=extra_state,
        )
        
        # Also save EMA as latest if enabled
        if self.use_ema:
            save_flashlips_encoder(
                self.ema_lips_encoder,
                None,  # EMA models don't need optimizer state
                epoch,
                self.output_dir,
                filename=f"lips_encoder_ema_latest_epoch{epoch:03d}.pt",
                extra_state=ema_extra_state,
            )

            save_visual_editor(
                self.ema_visual_editor,
                None,
                epoch,
                self.output_dir,
                filename=f"visual_editor_ema_latest_epoch{epoch:03d}.pt",
                extra_state=ema_extra_state,
            )

        # Also save as "best" if this is the best model
        if is_best:
            logger.info(f"New best model! Val loss: {self.best_val_loss:.4f}")
            save_flashlips_encoder(
                self.lips_encoder,
                self.optimizer,
                epoch,
                self.output_dir,
                filename="lips_encoder_best.pt",
                extra_state=extra_state,
            )
            save_visual_editor(
                self.visual_editor,
                self.optimizer,
                epoch,
                self.output_dir,
                filename="visual_editor_best.pt",
                extra_state=extra_state,
            )

        # The EMA models are "best" by their own validation loss
        if is_ema_best:
            logger.info(f"New best EMA model! Val loss: {self.best_ema_val_loss:.4f}")
            save_flashlips_encoder(
                self.ema_lips_encoder,
                None,
                epoch,
                self.output_dir,
                filename="lips_encoder_ema_best.pt",
                extra_state=ema_extra_state,
            )
            save_visual_editor(
                self.ema_visual_editor,
                None,
                epoch,
                self.output_dir,
                filename="visual_editor_ema_best.pt",
                extra_state=ema_extra_state,
            )

        # The models of the best lip sync, by Sync-C on the sync validation clip
        if is_best_sync:
            logger.info(f"New best Sync-C: {self.best_sync_c:.3f}")
            save_flashlips_encoder(
                self.lips_encoder, self.optimizer, epoch, self.output_dir,
                filename="lips_encoder_best_sync.pt", extra_state=extra_state,
            )
            save_visual_editor(
                self.visual_editor, self.optimizer, epoch, self.output_dir,
                filename="visual_editor_best_sync.pt", extra_state=extra_state,
            )
        if is_ema_best_sync:
            logger.info(f"New best EMA Sync-C: {self.best_ema_sync_c:.3f}")
            save_flashlips_encoder(
                self.ema_lips_encoder, None, epoch, self.output_dir,
                filename="lips_encoder_ema_best_sync.pt", extra_state=ema_extra_state,
            )
            save_visual_editor(
                self.ema_visual_editor, None, epoch, self.output_dir,
                filename="visual_editor_ema_best_sync.pt", extra_state=ema_extra_state,
            )
    
    def save_ema_epoch(
        self,
        epoch: int,
        ema_val_losses: Optional[Dict[str, float]] = None,
        ema_sync_metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Keep the EMA models of an epoch as lips_encoder_ema_epochNNN.pt and
        visual_editor_ema_epochNNN.pt (see keep_ema_every_n_epochs), with the epoch's EMA
        validation losses and sync metrics when it was validated (else None)."""
        extra_state = {**self.provenance, 'val_losses': ema_val_losses, 'sync_metrics': ema_sync_metrics}
        save_flashlips_encoder(
            self.ema_lips_encoder, None, epoch, self.output_dir,
            filename=f"lips_encoder_ema_epoch{epoch:03d}.pt", extra_state=extra_state,
        )
        save_visual_editor(
            self.ema_visual_editor, None, epoch, self.output_dir,
            filename=f"visual_editor_ema_epoch{epoch:03d}.pt", extra_state=extra_state,
        )

    def _is_validation_epoch(self, epoch: int, epochs: int) -> bool:
        """Whether the 0-based epoch of a run of `epochs` epochs is validated: every
        val_every_n_epochs-th epoch, and always the last one."""
        return (epoch + 1) % self.val_every_n_epochs == 0 or epoch == epochs - 1

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        start_epoch: int = 0,
    ):
        """
        Main training loop.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            epochs: Total number of epochs to train
            start_epoch: Starting epoch (for resume)
        """
        logger.info(f"Starting training from epoch {start_epoch} to {epochs}...")
        
        # Calculate checkpoint save interval (every 10% of total epochs, minimum 1)
        save_interval = max(1, epochs // 10)
        logger.info(f"Will save checkpoints every {save_interval} epoch(s)")
        
        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch
            
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch+1}/{epochs}")
            logger.info(f"{'='*50}")

            # A DistributedSampler shuffles by epoch: each epoch gets a new order.
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            
            # Train
            train_losses = self.train_epoch(train_loader)
            
            logger.info(
                f"Train losses: total={train_losses['total']:.4f}, "
                f"l1_pix={train_losses['l1_pixel_masked']:.4f}"
            )

            # Learning rate scheduling: step cosine only after warmup
            if self.current_epoch >= self.warmup_epochs:
                self.scheduler.step()

            # Validation and checkpoints on rank 0; the other ranks wait for it.
            # Validation (and the sync validation) runs every val_every_n_epochs epochs
            # and on the last epoch; the best checkpoints are chosen among the validated
            # epochs.
            if self.is_main:
                validate_now = self._is_validation_epoch(epoch, epochs)
                val_losses, is_best = None, False
                ema_val_losses, is_ema_best = None, False
                sync_metrics, is_best_sync = None, False
                ema_sync_metrics, is_ema_best_sync = None, False

                if validate_now:
                    val_losses = self.validate(val_loader)
                    logger.info(
                        f"Val losses: total={val_losses['total']:.4f}, "
                        f"l1_pix={val_losses['l1_pixel_masked']:.4f}"
                    )
                    is_best = val_losses['total'] < self.best_val_loss
                    if is_best:
                        self.best_val_loss = val_losses['total']

                    if self.use_ema:
                        ema_val_losses = self.validate_ema(val_loader)
                        logger.info(f"EMA val losses: total={ema_val_losses['total']:.4f}")
                        is_ema_best = ema_val_losses['total'] < self.best_ema_val_loss
                        if is_ema_best:
                            self.best_ema_val_loss = ema_val_losses['total']

                    if self.sync_validation is not None:
                        sync_metrics = self.validate_sync()
                        logger.info(f"Sync: {_sync_summary(sync_metrics)}")
                        is_best_sync = sync_metrics['sync_c'] > self.best_sync_c
                        if is_best_sync:
                            self.best_sync_c = sync_metrics['sync_c']
                        if self.use_ema:
                            ema_sync_metrics = self.validate_sync_ema()
                            logger.info(f"EMA sync: {_sync_summary(ema_sync_metrics)}")
                            is_ema_best_sync = ema_sync_metrics['sync_c'] > self.best_ema_sync_c
                            if is_ema_best_sync:
                                self.best_ema_sync_c = ema_sync_metrics['sync_c']

                # Save checkpoint every 10% of epochs or when best
                if ((epoch + 1) % save_interval == 0 or is_best or is_ema_best
                        or is_best_sync or is_ema_best_sync):
                    self.save_checkpoint(
                        epoch, val_losses, is_best=is_best,
                        ema_val_losses=ema_val_losses, is_ema_best=is_ema_best,
                        sync_metrics=sync_metrics, is_best_sync=is_best_sync,
                        ema_sync_metrics=ema_sync_metrics, is_ema_best_sync=is_ema_best_sync,
                    )
                if self.keep_ema_every_n_epochs and (epoch + 1) % self.keep_ema_every_n_epochs == 0:
                    self.save_ema_epoch(epoch, ema_val_losses, ema_sync_metrics)
            self._barrier()
        
        # Save final models
        if self.is_main:
            logger.info("Training complete! Saving final checkpoints...")
            save_flashlips_encoder(
                self.lips_encoder,
                self.optimizer,
                epochs,
                self.output_dir,
                filename="lips_encoder_final.pt",
                extra_state=dict(self.provenance),
            )
            save_visual_editor(
                self.visual_editor,
                self.optimizer,
                epochs,
                self.output_dir,
                filename="visual_editor_final.pt",
                extra_state=dict(self.provenance),
            )
            self.writer.close()
        self._barrier()
    
    @classmethod
    def from_checkpoints(
        cls,
        visual_editor_checkpoint: Path,
        lips_encoder_checkpoint: Path,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        output_dir: Path = Path("checkpoints"),
        log_dir: Optional[Path] = None,
        training_strategy: Optional[str] = None,
        gradient_accumulation_steps: int = 1,
        total_epochs: int = 100,
        lr_schedule_pct: float = 0.05,
        lr_min: float = 0.0,
        use_compile: bool = False,
        use_gradient_checkpointing: bool = False,
        use_amp: bool = None,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
        log_interval: int = 1,
        val_every_n_epochs: int = 1,
        sync_validation: Optional[Callable[[nn.Module, nn.Module], Dict[str, float]]] = None,
        keep_ema_every_n_epochs: int = 0,
        cross_fraction: Optional[float] = None,
        cross_reference: str = CROSS_REFERENCE_VISIBLE,
        cross_targets: str = CROSS_TARGETS_APPEARANCE,
        provenance: Optional[Mapping[str, Any]] = None,
        latent_cache: Optional[LatentCache] = None,
    ) -> "Stage1Trainer":
        """Create trainer from existing checkpoints (for resuming training). The editor
        keeps the input mask and input size its checkpoint records. The EMA models start
        from the live models' weights (the EMA checkpoints are not read), and so does the
        shape judge. provenance: as Stage1Trainer's; the caller checks it against what the
        checkpoints record. latent_cache: as Stage1Trainer's."""
        visual_editor_ckpt = load_visual_editor(visual_editor_checkpoint, device=device)
        lips_encoder_ckpt = load_flashlips_encoder(lips_encoder_checkpoint, device=device)

        lips_encoder = lips_encoder_ckpt.model
        visual_editor = visual_editor_ckpt.model

        criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)
        optimizer = torch.optim.AdamW(
            list(lips_encoder.parameters()) + list(visual_editor.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        if visual_editor_ckpt.optimizer_state is not None:
            optimizer.load_state_dict(visual_editor_ckpt.optimizer_state)
            logger.info("Loaded optimizer state from checkpoint")

        trainer = cls(
            lips_encoder=lips_encoder,
            visual_editor=visual_editor,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=output_dir,
            log_dir=log_dir,
            training_strategy=training_strategy,
            gradient_accumulation_steps=gradient_accumulation_steps,
            total_epochs=total_epochs,
            lr_schedule_pct=lr_schedule_pct,
            lr_min=lr_min,
            use_compile=use_compile,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_amp=use_amp,
            use_ema=use_ema,
            ema_decay=ema_decay,
            sigma_max=sigma_max,
            corrupt_probability=corrupt_probability,
            log_interval=log_interval,
            val_every_n_epochs=val_every_n_epochs,
            sync_validation=sync_validation,
            keep_ema_every_n_epochs=keep_ema_every_n_epochs,
            cross_fraction=cross_fraction,
            cross_reference=cross_reference,
            cross_targets=cross_targets,
            provenance=provenance,
            latent_cache=latent_cache,
        )

        # Restore training state
        trainer.current_epoch = visual_editor_ckpt.metadata.get('epoch', 0)
        extra_state = visual_editor_ckpt.metadata.get('extra_state', {})
        trainer.best_val_loss = extra_state.get('best_val_loss', float('inf'))
        trainer.best_ema_val_loss = extra_state.get('best_ema_val_loss', float('inf'))
        trainer.best_sync_c = extra_state.get('best_sync_c', float('-inf'))
        trainer.best_ema_sync_c = extra_state.get('best_ema_sync_c', float('-inf'))
        trainer.restore_schedule(extra_state)

        logger.info(
            f"Resumed from epoch {trainer.current_epoch}, "
            f"best_val_loss={trainer.best_val_loss:.4f}, "
            f"best_ema_val_loss={trainer.best_ema_val_loss:.4f}"
        )
        
        return trainer
