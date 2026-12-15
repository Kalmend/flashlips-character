"""
LipsChange trainer — Stage 1b: mask-free self-refinement (FlashLips §3.1.2 + Appendix A.2).

After the reconstruction editor R_φ converges (Stage 1), this trainer fine-tunes L_θ
(initialised from R_φ's weights) on pairs WITHOUT any mouth mask in the UNet input — the
network learns to localise edits on its own — and saves L_θ as a VisualEditor checkpoint
(same format) for maskless inference. The pairs come in two modes (pair_mode):

  synthetic (PAIRS_SYNTHETIC, the paper's)
    1. Frozen R_φ synthesises lip-altered variants S̃ = R_φ(S_masked; z_lips_sampled).
    2. The pairs are the symmetric pseudo-pairs (S → S̃) and (S̃ → S).

  real (PAIRS_REAL, docs/tickets/experiments/tickets/EX-33-lipschange-on-real-pairs)
    The pair of a frame A is made by the dataset (data/real_pairs.RealPairDataset): the input
    is A with R_φ's hole region taken from a donor frame B of A's own video in the
    character's footage, the mouth code is A's own z_lips and the target is A. Every target
    is a real frame and the mouth in the input is never the target's. R_φ only initialises
    L_θ: it is not run, and not kept. Its editor mask must be a fixed one (a landmark hole
    follows A's jaw).

Pair-direction sampling of the synthetic pairs (paper Appendix A.2):
  p = 2/3 : (S → S̃)   real frame as input, synthetic as target
  p = 1/3 : (S̃ → S)   synthetic as input, real as target

Each sample's z_lips_sampled is another sample's z_lips from the same batch (a cyclic shift
of the batch, so no sample keeps its own).

The loss is identical to §3.1.3 — VisualEditorLoss with mouth_mask / lips_mask
used only for weighted pixel losses; the UNet input is never zeroed.

R_φ masks S with the editor mask it was trained with (VisualEditor.editor_mask), so S̃
differs from S inside that mask; a real pair's input differs from A inside the same mask
(and a few pixels of feathering around it). The masked losses cover that mask. L_θ records
R_φ's editor mask: it is the region L_θ learns to edit.

Validation of the synthetic pairs takes the (S̃ → S) direction only, so every target is a
real frame: it measures how well an editor turns a lip-altered frame back into the real
one, not how closely it imitates R_φ. Its pairs are drawn from a seeded generator, the same
every epoch. Validation of the real pairs takes the validation split's real pairs, whose
donors the dataset draws once from its seed. Both L_θ and its EMA are validated.

The losses, the reference frame, the schedule, the EMA and the checkpoints are the same in
both modes; every checkpoint records its pair mode (PAIR_MODE_KEY in extra_state).
"""

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data.real_pairs import check_fixed_hole
from ..models.editor_mask import editor_mask_of
from ..models.flashlips_encoder import FlashLipsEncoder
from ..models.visual_editor import VisualEditor, load_visual_editor, save_visual_editor
from ..models.flashlips_encoder import load_flashlips_encoder
from ..models.config import VISUAL_EDITOR_CONFIG

logger = logging.getLogger(__name__)

# Probability of (S → S̃) direction per paper Appendix A.2
_REAL_TO_SYNTH_PROB: float = 2.0 / 3.0

# The pair modes (the module's docstring), and the extra_state key that records a run's mode
PAIRS_SYNTHETIC = "synthetic"
PAIRS_REAL = "real"
PAIR_MODES = (PAIRS_SYNTHETIC, PAIRS_REAL)
PAIR_MODE_KEY = "pair_mode"


def batch_derangement(batch_size: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """A permutation of range(batch_size) that moves every index: a cyclic shift by 1 to
    batch_size - 1. Sample i takes the z_lips of sample perm[i], never its own.

    Raises:
        ValueError: batch_size < 2 (one sample has no other z_lips to take).
    """
    if batch_size < 2:
        raise ValueError(
            f"LipsChange takes each sample's z_lips from another sample of its batch: "
            f"a batch of {batch_size} has none. Use a batch size of at least 2 and drop_last=True."
        )
    shift = int(torch.randint(1, batch_size, (1,), generator=generator))
    return (torch.arange(batch_size) + shift) % batch_size


class LipsChangeTrainer:
    """
    Trains the LipsChange editor (L_θ) for maskless inference.

    Args:
        reconstruction_editor: Converged R_φ — kept frozen, used only to synthesise S̃; with
                               real pairs only its editor mask is read, and it is not kept.
        lipschange_editor:     L_θ — trainable; initialised from R_φ weights by the caller.
        lips_encoder:          Frozen lips encoder for computing z_lips_actual per frame:
                               the one trained with R_φ.
        criterion:             VisualEditorLoss (same weights as Stage 1).
        optimizer:             Optimiser for L_θ parameters only.
        device:                Torch device.
        output_dir:            Checkpoint save directory.
        log_dir:               TensorBoard log directory (defaults to output_dir/logs).
        use_amp:               Automatic mixed precision (auto-detected from CUDA).
        use_ema:               Exponential moving average of L_θ weights.
        ema_decay:             EMA decay rate; required with use_ema.
        total_epochs:          Total fine-tuning epochs (controls cosine LR decay period).
        asymmetric_pixel_loss: If True, a synthetic target (S → S̃) is scored with the loss's
                               unmasked terms only: the masked latent and pixel terms and the
                               lips term get a zero mask. Prevents brightness drift when R_φ
                               produces muted mouths (small-data regime). If False, the full
                               paper loss in both directions. Synthetic pairs only.
        val_seed:              Seed of the synthetic validation pairs' draws, the same every epoch.
        keep_ema_every_n_epochs: Keep the EMA weights of every Nth epoch and of the last
                               (lipschange_ema_epochNNN.pt), for scoring; 0 keeps none.
        provenance:            Recorded in every checkpoint's extra_state: what L_θ was
                               trained from (train_lipschange records R_φ, the lips encoder
                               and the character).
        pair_mode:             PAIRS_SYNTHETIC (R_φ's pseudo-pairs) or PAIRS_REAL (the
                               batches of a data/real_pairs.RealPairDataset).

    Raises:
        ValueError: an unknown pair mode; real pairs with a landmark-mask R_φ or with
            asymmetric_pixel_loss (they have no synthetic target); use_ema without ema_decay.
    """

    def __init__(
        self,
        reconstruction_editor: VisualEditor,
        lipschange_editor: VisualEditor,
        lips_encoder: FlashLipsEncoder,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        output_dir: Path,
        log_dir: Optional[Path] = None,
        use_amp: Optional[bool] = None,
        use_ema: bool = True,
        ema_decay: Optional[float] = None,
        total_epochs: int = 10,
        asymmetric_pixel_loss: bool = False,
        val_seed: int = 0,
        keep_ema_every_n_epochs: int = 0,
        provenance: Optional[Dict[str, Any]] = None,
        pair_mode: str = PAIRS_SYNTHETIC,
    ):
        if pair_mode not in PAIR_MODES:
            raise ValueError(f"The pair mode must be one of {PAIR_MODES}, got {pair_mode!r}")
        self.pair_mode = pair_mode
        self.asymmetric_pixel_loss = asymmetric_pixel_loss
        self.val_seed = val_seed
        self.keep_ema_every_n_epochs = keep_ema_every_n_epochs
        self.provenance = dict(provenance or {})

        # The region L_θ learns to edit, and that the masked losses cover: R_φ's editor mask
        self.R_phi_mask = editor_mask_of(reconstruction_editor)
        if pair_mode == PAIRS_REAL:
            check_fixed_hole(self.R_phi_mask)
            if asymmetric_pixel_loss:
                raise ValueError("The asymmetric loss scores synthetic targets; real pairs have none")
            # R_φ only initialises L_θ: real pairs need no synthesis
            self.R_phi = None
        else:
            # R_phi is frozen — only used for pseudo-pair synthesis, with the mask it was trained with
            self.R_phi = reconstruction_editor.to(device)
            self.R_phi.eval()
            self.R_phi.requires_grad_(False)

        self.L_theta = lipschange_editor.to(device)
        self.encoder = lips_encoder.to(device)
        self.encoder.eval()
        self.encoder.requires_grad_(False)

        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # AMP
        if use_amp is None:
            use_amp = torch.cuda.is_available()
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler("cuda") if use_amp else None

        # EMA: a second editor sharing L_θ's frozen VAE, with copies of its trainable parts
        self.use_ema = use_ema
        if use_ema:
            if ema_decay is None:
                raise ValueError("use_ema needs ema_decay (the config's performance.ema_decay)")
            self.ema_decay = ema_decay
            self.ema_editor = _copy_sharing_vae(lipschange_editor).to(device)
            self.ema_editor.eval()
            self.ema_editor.requires_grad_(False)
            ema_names = {name for name, _ in self.ema_editor.named_parameters()}
            missing = [name for name, p in self.L_theta.named_parameters()
                       if p.requires_grad and name not in ema_names]
            if missing:
                raise ValueError(f"The EMA editor lacks L_θ's trainable parameters {missing[:5]}")

        # LR scheduling — cosine decay from base_lr to 0 over total_epochs.
        # ReduceLROnPlateau is unsuitable for short fine-tuning runs because
        # oscillating val loss resets the patience counter before it ever fires.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=0.0
        )
        self.total_epochs = total_epochs

        # TensorBoard
        if log_dir is None:
            log_dir = self.output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_ema_val_loss = float("inf")

        logger.info(
            f"LipsChangeTrainer ready: {pair_mode} pairs, "
            f"amp={use_amp}, ema={use_ema}, cosine_lr over {total_epochs} epochs, "
            f"asymmetric_pixel_loss={asymmetric_pixel_loss}, "
            f"R_phi editor mask={self.R_phi_mask.describe()}, "
            f"output={self.output_dir}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _synthesize(
        self,
        S: torch.Tensor,
        reference: torch.Tensor,
        z_lips_sampled: torch.Tensor,
        mouth_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Use frozen R_φ, with its editor mask, to generate S̃.

        Args:
            mouth_mask: (B, 1, H, W) landmark mouth masks of S; R_φ's editor mask of them
                (EditorMask.for_frames) is zeroed.
        """
        S_masked = S * (1.0 - self.R_phi_mask.for_frames(mouth_mask))
        return self.R_phi(S_masked, reference, z_lips_sampled)

    def _update_ema(self) -> None:
        if not self.use_ema:
            return
        ema_params = dict(self.ema_editor.named_parameters())
        with torch.no_grad():
            for name, param in self.L_theta.named_parameters():
                if param.requires_grad:
                    ema_params[name].data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    # ------------------------------------------------------------------
    # Pseudo-pairs and losses
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _pseudo_pairs(
        self,
        batch: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
        real_targets_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """One pseudo-pair per sample of the batch.

        Args:
            batch:             A VisualEditorDataset batch (target, reference, mouth_mask,
                               lips_mask, blendshapes).
            generator:         CPU generator of the z_lips and direction draws; None draws
                               from torch's global one.
            real_targets_only: Every sample takes the (S̃ → S) direction (validation).

        Returns:
            source, target, z_lips, reference, edit_mask (R_φ's editor mask of S, where S̃
            differs from S) and lips_mask (the target's lips: for a synthetic target, the
            union of S's lips and those of the frame its z_lips came from).
        """
        S = batch["target"].to(self.device)
        reference = batch["reference"].to(self.device)
        mouth_mask = batch["mouth_mask"].to(self.device)
        lips_mask = batch["lips_mask"].to(self.device)
        blendshapes = batch["blendshapes"].to(self.device)
        B = S.shape[0]

        # Actual z_lips from the lips encoder (frozen)
        z_lips_actual = self.encoder(blendshapes, S, mouth_mask)  # (B, M)

        # Each sample takes another sample's z_lips
        perm = batch_derangement(B, generator).to(self.device)
        z_lips_sampled = z_lips_actual[perm]

        # Synthesise S̃ with frozen R_φ, masked as R_φ was trained
        S_tilde = self._synthesize(S, reference, z_lips_sampled, mouth_mask)
        # The masked losses cover the region where S̃ differs from S: R_φ's editor mask
        edit_mask = self.R_phi_mask.for_frames(mouth_mask)

        # Choose direction per element: 2/3 → (S → S̃), 1/3 → (S̃ → S)
        # Per-element mixing ensures both directions appear in every batch,
        # matching the paper's intent more closely than a per-batch coin flip.
        if real_targets_only:
            direction = torch.zeros(B, dtype=torch.bool)
        else:
            direction = torch.rand(B, generator=generator) < _REAL_TO_SYNTH_PROB  # (B,)
        direction = direction.to(self.device)
        d_img = direction[:, None, None, None]   # broadcast over C, H, W
        d_z = direction[:, None]                 # broadcast over M
        # S̃'s lips are shaped by the frame its z_lips came from (the same character, in
        # aligned crops), drawn in S: its lips term covers both frames' lips.
        synthetic_lips = torch.maximum(lips_mask, lips_mask[perm])
        return {
            "source": torch.where(d_img, S, S_tilde),
            "target": torch.where(d_img, S_tilde, S),
            "z_lips": torch.where(d_z, z_lips_sampled, z_lips_actual),
            "reference": reference,
            "edit_mask": edit_mask,
            "lips_mask": torch.where(d_img, synthetic_lips, lips_mask),
            "synthetic_target": direction,
        }

    @torch.no_grad()
    def _real_pairs(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """One real pair per sample of a RealPairDataset batch (data/real_pairs.py).

        Args:
            batch: target (the frame A), source (A with R_φ's hole region taken from its
                   donor), reference, mouth_mask, lips_mask and blendshapes, all of A.

        Returns:
            _pseudo_pairs' entries: source, target (A), z_lips (A's own, from the lips
            encoder as _pseudo_pairs computes a frame's), reference, edit_mask (R_φ's
            editor mask: the region the source takes from the donor), lips_mask (A's lips)
            and synthetic_target (none).

        Raises:
            ValueError: the batch has no source (it is not a RealPairDataset's).
        """
        if "source" not in batch:
            raise ValueError(
                "Real pairs need batches of a RealPairDataset (data/real_pairs.py): this batch has no 'source'"
            )
        A = batch["target"].to(self.device)
        mouth_mask = batch["mouth_mask"].to(self.device)
        blendshapes = batch["blendshapes"].to(self.device)
        z_lips = self.encoder(blendshapes, A, mouth_mask)  # (B, M)
        return {
            "source": batch["source"].to(self.device),
            "target": A,
            "z_lips": z_lips,
            "reference": batch["reference"].to(self.device),
            "edit_mask": self.R_phi_mask.for_frames(mouth_mask),
            "lips_mask": batch["lips_mask"].to(self.device),
            "synthetic_target": torch.zeros(A.shape[0], dtype=torch.bool, device=self.device),
        }

    def _pairs(
        self,
        batch: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
        validation: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """The pairs of a batch in the trainer's pair mode; validation draws the synthetic
        pairs' real-target direction only, from the generator."""
        if self.pair_mode == PAIRS_REAL:
            return self._real_pairs(batch)
        return self._pseudo_pairs(batch, generator=generator, real_targets_only=validation)

    def _losses(self, editor: VisualEditor, pairs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The loss of one editor (L_θ or its EMA) on a batch of pseudo-pairs."""
        source, target = pairs["source"], pairs["target"]
        edit_mask, lips_mask = pairs["edit_mask"], pairs["lips_mask"]

        # Target latent for latent-space loss terms
        with torch.no_grad():
            z_target = editor.encode(target, deterministic=True)

        # LipsChange forward: source is UNMASKED — no mouth zeroing.
        # The UNet sees the full frame and must learn to localise the edit itself.
        out = editor(
            target_masked=source,   # full frame (name kept for API compatibility)
            reference=pairs["reference"],
            z_lips=pairs["z_lips"],
            ref_mouth_mask=None,    # reference also unmasked (paper §3.1.1)
            return_latent=True,
        )

        if not self.asymmetric_pixel_loss:
            # Paper-faithful: full loss applied uniformly to both directions
            return self.criterion(out.image, target, out.z_out, z_target, edit_mask, lips_mask)

        # Asymmetric mode: a synthetic target's masked terms get a zero mask
        synthetic = pairs["synthetic_target"][:, None, None, None]
        zero = torch.zeros_like(edit_mask)
        return self.criterion(
            out.image, target, out.z_out, z_target,
            torch.where(synthetic, zero, edit_mask), torch.where(synthetic, zero, lips_mask),
        )

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """L_θ's loss on the pairs of one batch, synthetic ones freshly drawn."""
        return self._losses(self.L_theta, self._pairs(batch))

    # ------------------------------------------------------------------
    # Epoch loops
    # ------------------------------------------------------------------

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.L_theta.train()
        current_lr = self.optimizer.param_groups[0]["lr"]

        total_losses: Dict[str, float] = {}
        n_batches = 0

        pbar = tqdm(
            dataloader,
            desc=f"LipsChange epoch {self.current_epoch}",
            mininterval=0.2,
            file=sys.stdout,
            dynamic_ncols=True,
        )

        for batch in pbar:
            # fp16 (not bf16): Turing GPUs such as the T4 have no bf16 support.
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                losses = self._train_step(batch)
                loss = losses["total"]

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.L_theta.parameters(), max_norm=VISUAL_EDITOR_CONFIG.GRAD_CLIP_NORM)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.L_theta.parameters(), max_norm=VISUAL_EDITOR_CONFIG.GRAD_CLIP_NORM)
                self.optimizer.step()

            self.optimizer.zero_grad()
            self._update_ema()

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()
            n_batches += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{current_lr:.2e}",
            })

        return {k: v / n_batches for k, v in total_losses.items()}

    @torch.no_grad()
    def val_epoch(self, dataloader: DataLoader) -> Dict[str, Dict[str, float]]:
        """Mean losses of L_θ ("live") and of its EMA ("ema") on the validation set's pairs,
        the same every epoch: the (S̃ → S) pairs drawn from val_seed, or the real pairs,
        whose donors the dataset draws once."""
        self.L_theta.eval()
        editors = {"live": self.L_theta}
        if self.use_ema:
            editors["ema"] = self.ema_editor
        generator = torch.Generator().manual_seed(self.val_seed)
        totals: Dict[str, Dict[str, float]] = {name: {} for name in editors}
        n_batches = 0

        for batch in dataloader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                pairs = self._pairs(batch, generator=generator, validation=True)
                for name, editor in editors.items():
                    for k, v in self._losses(editor, pairs).items():
                        totals[name][k] = totals[name].get(k, 0.0) + v.item()
            n_batches += 1

        if n_batches == 0:
            raise ValueError("The validation loader gave no batch: the val split is smaller than one batch")
        return {name: {k: v / n_batches for k, v in losses.items()} for name, losses in totals.items()}

    # ------------------------------------------------------------------
    # Main train loop
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
    ) -> None:
        """Train for epochs epochs, validating and saving after each. A training sampler
        with set_epoch (epoch_sampling.EpochSampler) is set to each epoch before it, so
        that each epoch draws its own samples."""
        for epoch in range(epochs):
            self.current_epoch = epoch

            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            train_losses = self.train_epoch(train_loader)
            val = self.val_epoch(val_loader)
            val_loss = val["live"]["total"]
            self.scheduler.step()  # CosineAnnealingLR: step unconditionally each epoch

            # TensorBoard
            for k, v in train_losses.items():
                self.writer.add_scalar(f"lipschange/train/{k}", v, epoch)
            for name, losses in val.items():
                for k, v in losses.items():
                    self.writer.add_scalar(f"lipschange/val_{name}/{k}", v, epoch)
            self.writer.add_scalar(
                "lipschange/lr", self.optimizer.param_groups[0]["lr"], epoch
            )

            logger.info(
                f"LipsChange epoch {epoch}: train_loss={train_losses['total']:.4f}, "
                + ", ".join(f"val_{name}={losses['total']:.4f}" for name, losses in val.items())
            )

            # Delete previous latest checkpoints before writing the new one
            for old in self.output_dir.glob("lipschange_latest_epoch*.pt"):
                old.unlink()
            self._save(f"lipschange_latest_epoch{epoch:03d}.pt", epoch, val["live"])

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save("lipschange_best.pt", epoch, val["live"])
                logger.info(f"  → New best val loss: {val_loss:.4f}")

            if self.use_ema:
                ema_loss = val["ema"]["total"]
                if ema_loss < self.best_ema_val_loss:
                    self.best_ema_val_loss = ema_loss
                    self._save_ema("lipschange_ema_best.pt", epoch, val["ema"])
                    logger.info(f"  → New best EMA val loss: {ema_loss:.4f}")
                n = self.keep_ema_every_n_epochs
                if n > 0 and ((epoch + 1) % n == 0 or epoch == epochs - 1):
                    self._save_ema(f"lipschange_ema_epoch{epoch:03d}.pt", epoch, val["ema"])

        self.writer.close()
        logger.info("LipsChange training complete.")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _extra_state(self, val_losses: Dict[str, float]) -> Dict[str, Any]:
        return {
            **self.provenance,
            PAIR_MODE_KEY: self.pair_mode,
            "val_losses": dict(val_losses),
            "best_val_loss": self.best_val_loss,
            "best_ema_val_loss": self.best_ema_val_loss,
        }

    def _save(self, filename: str, epoch: int, val_losses: Dict[str, float]) -> Path:
        # Without the optimizer state: a LipsChange run is not resumed
        return save_visual_editor(
            model=self.L_theta,
            optimizer=None,
            epoch=epoch,
            checkpoint_dir=self.output_dir,
            filename=filename,
            extra_state=self._extra_state(val_losses),
        )

    def _save_ema(self, filename: str, epoch: int, val_losses: Dict[str, float]) -> Path:
        return save_visual_editor(
            model=self.ema_editor,
            optimizer=None,
            epoch=epoch,
            checkpoint_dir=self.output_dir,
            filename=filename,
            extra_state=self._extra_state(val_losses),
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_reconstruction_checkpoint(
        cls,
        reconstruction_checkpoint: Path,
        lips_encoder_checkpoint: Path,
        device: torch.device,
        lr: float,
        weight_decay: float,
        output_dir: Path,
        **kwargs,
    ) -> "LipsChangeTrainer":
        """
        Build a LipsChangeTrainer from a converged Stage 1 checkpoint.

        R_φ is loaded and frozen. L_θ is a fresh copy of R_φ (same weights). The lips
        encoder is the one trained with R_φ (train_lipschange.paired_lips_encoder).
        kwargs go to the constructor.
        """
        from ..training.losses import VisualEditorLoss

        logger.info(f"Loading R_phi from {reconstruction_checkpoint}")
        R_phi = load_visual_editor(reconstruction_checkpoint, device=device)
        R_phi.eval()
        R_phi.requires_grad_(False)

        logger.info("Cloning R_phi weights into L_theta (initialisation per §3.1.2)")
        L_theta = _copy_sharing_vae(R_phi).to(device)
        L_theta.ref_proj.requires_grad_(True)
        L_theta.unet.requires_grad_(True)

        logger.info(f"Loading lips encoder from {lips_encoder_checkpoint}")
        lips_encoder = load_flashlips_encoder(lips_encoder_checkpoint, device=device).model

        criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)

        # Only L_theta parameters are trained
        optimizer = torch.optim.AdamW(
            [p for p in L_theta.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )

        return cls(
            reconstruction_editor=R_phi,
            lipschange_editor=L_theta,
            lips_encoder=lips_encoder,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=output_dir,
            **kwargs,
        )


def _copy_sharing_vae(editor: nn.Module) -> nn.Module:
    """A deep copy of an editor (its weights, configuration and editor mask) that shares
    its frozen VAE instead of copying it."""
    vae = getattr(editor, "vae", None)
    return copy.deepcopy(editor, {} if vae is None else {id(vae): vae})
