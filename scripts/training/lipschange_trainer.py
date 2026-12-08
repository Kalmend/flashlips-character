"""
LipsChange trainer — Stage 1b: mask-free self-refinement (FlashLips §3.1.2 + Appendix A.2).

After the reconstruction editor R_φ converges (Stage 1), this trainer:
  1. Uses frozen R_φ to synthesise lip-altered variants S̃ = R_φ(S_masked; z_lips_sampled).
  2. Forms symmetric pseudo-pairs (S → S̃) and (S̃ → S).
  3. Fine-tunes L_θ (initialised from R_φ weights) on these pairs WITHOUT any mouth mask
     in the UNet input — the network learns to localise edits on its own.
  4. Saves L_θ as a VisualEditor checkpoint (same format) for maskless inference.

Pair-direction sampling (paper Appendix A.2):
  p = 2/3 : (S → S̃)   real frame as input, synthetic as target
  p = 1/3 : (S̃ → S)   synthetic as input, real as target

The loss is identical to §3.1.3 — VisualEditorLoss with mouth_mask / lips_mask
used only for weighted pixel losses; the UNet input is never zeroed.

R_φ masks S with the editor mask it was trained with (VisualEditor.editor_mask), so S̃
differs from S inside that mask; the masked losses cover the same region. L_θ records
R_φ's editor mask: it is the region L_θ learns to edit.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..models.editor_mask import editor_mask_of
from ..models.flashlips_encoder import FlashLipsEncoder
from ..models.visual_editor import VisualEditor, load_visual_editor, save_visual_editor
from ..models.flashlips_encoder import load_flashlips_encoder
from ..models.config import VISUAL_EDITOR_CONFIG

logger = logging.getLogger(__name__)

# Probability of (S → S̃) direction per paper Appendix A.2
_REAL_TO_SYNTH_PROB: float = 2.0 / 3.0


class LipsChangeTrainer:
    """
    Trains the LipsChange editor (L_θ) for maskless inference.

    Args:
        reconstruction_editor: Converged R_φ — kept frozen, used only to synthesise S̃.
        lipschange_editor:     L_θ — trainable; initialised from R_φ weights by the caller.
        lips_encoder:          Frozen lips encoder for computing z_lips_actual per frame.
        criterion:             VisualEditorLoss (same weights as Stage 1).
        optimizer:             Optimiser for L_θ parameters only.
        device:                Torch device.
        output_dir:            Checkpoint save directory.
        log_dir:               TensorBoard log directory (defaults to output_dir/logs).
        use_amp:               Automatic mixed precision (auto-detected from CUDA).
        use_ema:               Exponential moving average of L_θ weights.
        ema_decay:             EMA decay rate (default 0.999).
        total_epochs:          Total fine-tuning epochs (controls cosine LR decay period).
        asymmetric_pixel_loss: If True, pixel losses (l1_pixel_masked, l1_pixel_lips) are
                               only applied in the (S̃→S) direction where the target is a real
                               frame. Prevents brightness drift when R_φ produces muted mouths
                               (small-data regime). If False, full paper loss in both directions.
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
        ema_decay: float = 0.999,
        total_epochs: int = 10,
        asymmetric_pixel_loss: bool = False,
    ):
        self.asymmetric_pixel_loss = asymmetric_pixel_loss

        # R_phi is frozen — only used for pseudo-pair synthesis, with the mask it was trained with
        self.R_phi = reconstruction_editor.to(device)
        self.R_phi.eval()
        self.R_phi.requires_grad_(False)
        self.R_phi_mask = editor_mask_of(reconstruction_editor)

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

        # EMA
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        if use_ema:
            import copy
            self.ema_editor = copy.deepcopy(lipschange_editor).to(device)
            self.ema_editor.eval()
            for p in self.ema_editor.parameters():
                p.requires_grad_(False)

        # LR scheduling — cosine decay from base_lr to 0 over total_epochs.
        # ReduceLROnPlateau is unsuitable for short fine-tuning runs because
        # oscillating val loss resets the patience counter before it ever fires.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=0.0
        )

        # TensorBoard
        if log_dir is None:
            log_dir = self.output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

        self.current_epoch = 0
        self.best_val_loss = float("inf")

        logger.info(
            f"LipsChangeTrainer ready: "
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
                if not param.requires_grad:
                    continue
                ep = ema_params.get(name)
                if ep is not None:
                    ep.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)


    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Single LipsChange training step.

        Synthesises a pseudo-pair using frozen R_φ, samples a direction,
        and runs L_θ without zeroing the mouth region in the input.
        """
        S = batch["target"].to(self.device)
        reference = batch["reference"].to(self.device)
        mouth_mask = batch["mouth_mask"].to(self.device)
        lips_mask = batch.get("lips_mask")
        if lips_mask is not None:
            lips_mask = lips_mask.to(self.device)
        blendshapes = batch.get("blendshapes")
        if blendshapes is not None:
            blendshapes = blendshapes.to(self.device)
        else:
            blendshapes = torch.zeros(S.shape[0], 52, device=self.device)

        B = S.shape[0]

        # Actual z_lips from the lips encoder (frozen)
        with torch.no_grad():
            z_lips_actual = self.encoder(blendshapes, S, mouth_mask)  # (B, M)

        # Sample different z_lips by permuting within batch
        perm = torch.randperm(B, device=self.device)
        z_lips_sampled = z_lips_actual[perm]

        # Synthesise S̃ with frozen R_φ, masked as R_φ was trained
        S_tilde = self._synthesize(S, reference, z_lips_sampled, mouth_mask)
        # The masked losses cover the region where S̃ differs from S: R_φ's editor mask
        edit_mask = self.R_phi_mask.for_frames(mouth_mask)

        # Choose direction per element: 2/3 → (S → S̃), 1/3 → (S̃ → S)
        # Per-element mixing ensures both directions appear in every batch,
        # matching the paper's intent more closely than a per-batch coin flip.
        direction = torch.rand(B, device=self.device) < _REAL_TO_SYNTH_PROB  # (B,)
        d_img = direction[:, None, None, None]   # broadcast over C, H, W
        d_z = direction[:, None]                 # broadcast over M
        source = torch.where(d_img, S, S_tilde)
        target = torch.where(d_img, S_tilde, S)
        z_lips = torch.where(d_z, z_lips_sampled, z_lips_actual)

        # Target latent for latent-space loss terms
        with torch.no_grad():
            z_target = self.L_theta.encode(target, deterministic=True)

        # LipsChange forward: source is UNMASKED — no mouth zeroing.
        # The UNet sees the full frame and must learn to localise the edit itself.
        out = self.L_theta(
            target_masked=source,   # full frame (name kept for API compatibility)
            reference=reference,
            z_lips=z_lips,
            ref_mouth_mask=None,    # reference also unmasked (paper §3.1.1)
            return_latent=True,
        )

        if not self.asymmetric_pixel_loss:
            # Paper-faithful: full loss applied uniformly to both directions
            losses = self.criterion(
                out.image, target, out.z_out, z_target, edit_mask, lips_mask
            )
            return losses

        # Asymmetric mode: pixel losses only for real targets to avoid
        # brightness drift from R_φ's muted synthetic outputs.
        has_real_target = ~direction  # (B,) — True where target = S (real)

        if has_real_target.any():
            # Full loss (pixel + latent + perceptual) for real targets
            real_losses = self.criterion(
                out.image[has_real_target],
                target[has_real_target],
                out.z_out[has_real_target],
                z_target[has_real_target],
                edit_mask[has_real_target],
                lips_mask[has_real_target] if lips_mask is not None else None,
            )
        else:
            real_losses = None

        has_synth_target = direction  # (B,) — True where target = S̃
        if has_synth_target.any():
            # Latent + perceptual only (no pixel-level) for synthetic targets
            synth_losses = self.criterion(
                out.image[has_synth_target],
                target[has_synth_target],
                out.z_out[has_synth_target],
                z_target[has_synth_target],
                # Zero mask → pixel losses contribute 0
                torch.zeros_like(edit_mask[has_synth_target]),
                None,
            )
        else:
            synth_losses = None

        # Merge: weighted average by proportion in batch
        n_real = has_real_target.sum().item()
        n_synth = has_synth_target.sum().item()
        n_total = n_real + n_synth

        losses: Dict[str, torch.Tensor] = {}
        if real_losses is not None and synth_losses is not None:
            for k in real_losses:
                losses[k] = (real_losses[k] * n_real + synth_losses[k] * n_synth) / n_total
        elif real_losses is not None:
            losses = real_losses
        else:
            losses = synth_losses

        return losses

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
                torch.nn.utils.clip_grad_norm_(self.L_theta.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.L_theta.parameters(), max_norm=1.0)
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
    def val_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.L_theta.eval()
        total_losses: Dict[str, float] = {}
        n_batches = 0

        for batch in dataloader:
            losses = self._train_step(batch)
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()
            n_batches += 1

        return {k: v / n_batches for k, v in total_losses.items()}

    # ------------------------------------------------------------------
    # Main train loop
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        start_epoch: int = 0,
    ) -> None:
        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch

            train_losses = self.train_epoch(train_loader)
            val_losses = self.val_epoch(val_loader)

            val_loss = val_losses["total"]
            self.scheduler.step()  # CosineAnnealingLR: step unconditionally each epoch

            # TensorBoard
            for k, v in train_losses.items():
                self.writer.add_scalar(f"lipschange/train/{k}", v, epoch)
            for k, v in val_losses.items():
                self.writer.add_scalar(f"lipschange/val/{k}", v, epoch)
            self.writer.add_scalar(
                "lipschange/lr", self.optimizer.param_groups[0]["lr"], epoch
            )

            logger.info(
                f"LipsChange epoch {epoch}: "
                f"train_loss={train_losses['total']:.4f}, "
                f"val_loss={val_loss:.4f}"
            )

            # Delete previous latest checkpoints before writing the new one
            for old in self.output_dir.glob("lipschange_latest_epoch*.pt"):
                try:
                    old.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete old checkpoint {old.name}: {e}")

            # Save latest checkpoint
            self._save(f"lipschange_latest_epoch{epoch:03d}.pt", epoch)

            # Save best
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save("lipschange_best.pt", epoch)
                if self.use_ema:
                    self._save_ema("lipschange_ema_best.pt", epoch)
                logger.info(f"  → New best val loss: {val_loss:.4f}")

        self.writer.close()
        logger.info("LipsChange training complete.")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save(self, filename: str, epoch: int) -> Path:
        path = self.output_dir / filename
        save_visual_editor(
            model=self.L_theta,
            optimizer=self.optimizer,
            epoch=epoch,
            checkpoint_dir=self.output_dir,
            filename=filename,
            extra_state={"best_val_loss": self.best_val_loss},
        )
        return path

    def _save_ema(self, filename: str, epoch: int) -> Path:
        save_visual_editor(
            model=self.ema_editor,
            optimizer=None,
            epoch=epoch,
            checkpoint_dir=self.output_dir,
            filename=filename,
        )
        return self.output_dir / filename

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_reconstruction_checkpoint(
        cls,
        reconstruction_checkpoint: Path,
        device: torch.device,
        lips_encoder_checkpoint: Optional[Path] = None,
        lr: float = 5e-5,
        output_dir: Optional[Path] = None,
        log_dir: Optional[Path] = None,
        total_epochs: int = 10,
        **kwargs,
    ) -> "LipsChangeTrainer":
        """
        Build a LipsChangeTrainer from a converged Stage 1 checkpoint.

        R_φ is loaded and frozen. L_θ is a fresh copy of R_φ (same weights).
        The lips encoder is loaded from the matching checkpoint.
        """
        from ..training.losses import VisualEditorLoss
        import copy

        logger.info(f"Loading R_phi from {reconstruction_checkpoint}")
        R_phi = load_visual_editor(reconstruction_checkpoint, device=device)
        R_phi.eval()
        R_phi.requires_grad_(False)

        logger.info("Cloning R_phi weights into L_theta (initialisation per §3.1.2)")
        L_theta = VisualEditor(
            z_lips_dim=R_phi.z_lips_dim,
            vae_model_id=R_phi.vae_model_id,
            freeze_vae=True,
            vae=R_phi.vae,  # share frozen VAE
            ref_proj_channels=R_phi.ref_proj_channels,
            editor_mask=R_phi.editor_mask,
        ).to(device)
        L_theta.ref_proj.load_state_dict(R_phi.ref_proj.state_dict())
        L_theta.unet.load_state_dict(R_phi.unet.state_dict())

        # Load lips encoder
        if lips_encoder_checkpoint is not None:
            logger.info(f"Loading lips encoder from {lips_encoder_checkpoint}")
            lips_encoder = load_flashlips_encoder(lips_encoder_checkpoint, device=device).model
        else:
            from ..models.config import FLASHLIPS_ENCODER_CONFIG
            lips_encoder = FlashLipsEncoder(
                z_main_dim=FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM,
                z_add_dim=FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM,
                blendshape_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM,
                blendshape_hidden_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_HIDDEN_DIM,
            ).to(device)
            logger.warning(
                "No lips encoder checkpoint provided — using random weights. "
                "Pass lips_encoder_checkpoint for correct z_lips."
            )

        criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)

        # Only L_theta parameters are trained
        optimizer = torch.optim.AdamW(
            [p for p in L_theta.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=1e-4,
        )

        if output_dir is None:
            output_dir = reconstruction_checkpoint.parent

        return cls(
            reconstruction_editor=R_phi,
            lipschange_editor=L_theta,
            lips_encoder=lips_encoder,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=output_dir,
            log_dir=log_dir,
            total_epochs=total_epochs,
            **kwargs,
        )
