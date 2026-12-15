"""
Training strategy for Stage 1 (Visual Editor + Lips Encoder).

Strategies (create_strategy):
    self_recon   self-reconstruction, the paper's (SelfReconStrategy, below)
    mixed        self- and cross-reconstruction batches, a set share of them cross
                 (MixedStrategy); cross-reconstruction (CrossReconStrategy) paints the
                 mouth of z_lips' frame onto the reference
    alternating  mixed at a share of one half: strict 1:1 alternation

The cross-reconstruction samples of mixed and alternating take their reference in one of
CROSS_REFERENCES (training.cross_reference): the edited frame itself, or the edited frame
with its editor mask zeroed. Their hole is judged by one of CROSS_TARGETS
(training.cross_targets): the appearance of the frame z_lips came from, or its mouth's
shape alone, read by a frozen lips encoder (the shape judge, which the trainer passes).

Self-reconstruction with optional reference mouth corruption (paper §3.1.1 + Appendix A.1):
    z_lips is extracted from blendshapes + mouth crop, then the visual editor
    reconstructs the masked frame. Loss compares against the original unmasked frame.
    ColorJitter is applied to the GT before extracting z_lips to break any
    z_lips→colour association.

    Reference mouth corruption: before ref_proj sees the reference frame, the mouth
    region is blurred with a random Gaussian kernel (σ ~ Uniform(0, sigma_max)).
    This makes the reference mouth an unreliable signal, forcing the model to use
    z_lips as the authoritative source of mouth shape. sigma_max=0 or probability=0
    disables corruption entirely, giving pure self-reconstruction (paper default).

Both augmentations are random, so validation (compute_validation_losses) runs without
them: the same model gives the same validation loss on every pass.
"""

import logging
import math
import numbers
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from torchvision import transforms

from ..data.latent_cache import PartialLatents
from ..models.config import VISUAL_EDITOR_CONFIG

logger = logging.getLogger(__name__)


def create_color_jitter_transform() -> Optional[transforms.ColorJitter]:
    """
    Create ColorJitter transform based on config settings.
    
    Following FlashLips paper (Appendix A.1):
    "ColorJitter with coefficient of 0.4 for hue, brightness, and contrast,
     3.2 for saturation, and application probability of 0.9"
    
    Returns:
        ColorJitter transform if enabled, None otherwise
    """
    if not VISUAL_EDITOR_CONFIG.COLOR_JITTER_ENABLED:
        return None
    
    return transforms.ColorJitter(
        brightness=VISUAL_EDITOR_CONFIG.COLOR_JITTER_BRIGHTNESS,
        contrast=VISUAL_EDITOR_CONFIG.COLOR_JITTER_CONTRAST,
        saturation=VISUAL_EDITOR_CONFIG.COLOR_JITTER_SATURATION,
        hue=VISUAL_EDITOR_CONFIG.COLOR_JITTER_HUE,
    )


def apply_color_jitter(
    target: torch.Tensor,
    transform: Optional[transforms.ColorJitter],
    probability: float = 0.9,
) -> torch.Tensor:
    """
    Apply ColorJitter to target with given probability.
    
    CRITICAL: This breaks z_lips → color associations by ensuring
    the same mouth shape appears with different colors during training.
    
    Args:
        target: Target tensor (B, C, H, W) in [0, 1] range
        transform: ColorJitter transform (or None to skip)
        probability: Probability of applying jitter (default: 0.9 per FlashLips)
    
    Returns:
        Augmented target (or original if transform is None or probability fails)
    """
    if transform is None:
        return target
    
    # Apply per-sample with given probability
    batch_size = target.shape[0]
    augmented = target.clone()
    
    for i in range(batch_size):
        if torch.rand(1).item() < probability:
            # ColorJitter expects (C, H, W), works in [0, 1] range
            augmented[i] = transform(target[i])
    
    return augmented


def _gaussian_kernel_1d(sigma: float, radius: int, device: torch.device) -> torch.Tensor:
    """1-D Gaussian kernel for separable blur."""
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def corrupt_reference_mouth(
    ref_frame: torch.Tensor,
    ref_mask: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """
    Blur the mouth region of the reference frame with a Gaussian of strength sigma.

    Only the pixels inside ref_mask are blurred; surrounding face pixels are
    untouched. The blurred mouth is composited back so there is no sharp cut.

    Args:
        ref_frame: (B, 3, H, W) in [0, 1]
        ref_mask:  (B, 1, H, W) binary, 1 = mouth region
        sigma:     Gaussian blur sigma (pixels). 0 = no-op.

    Returns:
        (B, 3, H, W) reference with mouth blurred.
    """
    if sigma <= 0.0:
        return ref_frame

    radius = max(1, int(math.ceil(3.0 * sigma)))
    k = _gaussian_kernel_1d(sigma, radius, ref_frame.device)

    # Separable depthwise blur across spatial dims
    k_h = k.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    k_w = k.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    pad = radius

    blurred = F.conv2d(ref_frame, k_h, padding=(pad, 0), groups=3)
    blurred = F.conv2d(blurred, k_w, padding=(0, pad), groups=3)
    blurred = blurred.clamp(0.0, 1.0)

    # Composite: blurred inside mask, original outside
    return ref_frame * (1.0 - ref_mask) + blurred * ref_mask


def vae_latents(
    visual_editor: torch.nn.Module, images: torch.Tensor, latents: Union[torch.Tensor, PartialLatents, None],
) -> torch.Tensor:
    """(B, 4, S/8, S/8) the frozen VAE's latents of images: latents when they are a tensor
    (pre-computed), the cached rows with the others encoded when they are a latent cache's
    (PartialLatents.complete), all encoded when None (VisualEditor.encode, deterministic)."""
    if latents is None:
        return visual_editor.encode(images, deterministic=True)
    if isinstance(latents, PartialLatents):
        return latents.complete(visual_editor, images)
    return latents


def check_editor_masks(gt_editor_mask: Optional[torch.Tensor], ref_editor_mask: Optional[torch.Tensor]) -> None:
    """Raises ValueError unless both editor masks are given."""
    if gt_editor_mask is None or ref_editor_mask is None:
        raise ValueError(
            "gt_editor_mask and ref_editor_mask are required: the regions zeroed in the editor's "
            "input, over which the masked losses are taken. The dataset provides them as "
            "'editor_mask' and 'reference_editor_mask'."
        )


# The reference of a cross-reconstruction sample (training.cross_reference, CrossReconStrategy)
CROSS_REFERENCE_VISIBLE = "visible"  # the edited frame unmasked
CROSS_REFERENCE_BLANKED = "blanked"  # the edited frame with its editor mask zeroed
CROSS_REFERENCES = (CROSS_REFERENCE_VISIBLE, CROSS_REFERENCE_BLANKED)


def check_cross_reference(cross_reference: str) -> None:
    """Raises ValueError unless cross_reference is one of CROSS_REFERENCES."""
    if cross_reference not in CROSS_REFERENCES:
        raise ValueError(
            "training.cross_reference is the reference of a cross-reconstruction sample, "
            f"one of {CROSS_REFERENCES}; got {cross_reference!r}"
        )


# The targets of a cross-reconstruction sample (training.cross_targets, CrossReconStrategy)
CROSS_TARGETS_APPEARANCE = "appearance"  # the hole against A's pixels and latent; VGG and VGGFace on the whole image against B
CROSS_TARGETS_SHAPE = "shape"            # the hole against A's mouth shape alone; VGG and VGGFace outside the hole against B
CROSS_TARGETS = (CROSS_TARGETS_APPEARANCE, CROSS_TARGETS_SHAPE)


def check_cross_targets(cross_targets: str) -> None:
    """Raises ValueError unless cross_targets is one of CROSS_TARGETS."""
    if cross_targets not in CROSS_TARGETS:
        raise ValueError(
            "training.cross_targets are the loss targets of a cross-reconstruction sample, "
            f"one of {CROSS_TARGETS}; got {cross_targets!r}"
        )


class TrainingStrategy(ABC):
    """Abstract base class for training strategies."""

    # Whether compute_losses and compute_validation_losses need shape_judge: a frozen lips
    # encoder that reads the output's mouth (CrossReconStrategy with CROSS_TARGETS_SHAPE)
    needs_shape_judge: bool = False

    @abstractmethod
    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        gt_editor_mask: torch.Tensor,
        ref_editor_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
        z_cross_input: Optional[torch.Tensor] = None,
        augment: bool = True,
        shape_judge: Optional[torch.nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute losses for this batch according to the strategy.

        Args:
            batch_idx:       Current batch index.
            epoch:           Current epoch number.
            lips_encoder:    Lips encoder model.
            visual_editor:   Visual editor model.
            criterion:       Loss function (VisualEditorLoss).
            gt_frame:        Ground truth frames (B, 3, H, W) unmasked.
            gt_frame_masked: GT frames with their editor mask (gt_editor_mask) zeroed.
            ref_frame:       Reference frames (B, 3, H, W) unmasked.
            gt_mask:         Landmark mouth mask of the GT frame (B, 1, H, W): the lips
                             encoder crops the mouth from it.
            ref_mask:        Landmark mouth mask of the reference (B, 1, H, W): the
                             reference-mouth blur covers it.
            gt_editor_mask:  Editor mask of the GT frame (B, 1, H, W), the region zeroed in
                             gt_frame_masked: the editor generates it, and the masked
                             losses cover it.
            ref_editor_mask: Editor mask of the reference (B, 1, H, W): the region zeroed in
                             the cross-reconstruction input.
            device:          Compute device.
            lips_mask:       Optional tight lips mask (B, 1, H, W).
            blendshapes:     (B, 52) blendshape coefficients. Zeros if None.
            z_gt:            Pre-computed VAE latent of gt_frame.
            z_gt_masked:     Pre-computed VAE latent of gt_frame_masked.
            z_ref:           Pre-computed VAE latent of ref_frame.
            z_cross_input:   Pre-computed VAE latent of ref_frame * (1 - ref_editor_mask),
                             the editor input of cross-reconstruction (and its reference,
                             when that is blanked).
                             Each of the four latents is a tensor, or a latent cache's
                             rows of some of the batch (data/latent_cache.PartialLatents),
                             the others encoded only if the strategy uses them, or None:
                             encoded (vae_latents).
            augment:         Apply the strategy's random augmentations (ColorJitter on the
                             z_lips source, reference-mouth blur). Off for validation.
            shape_judge:     A frozen lips encoder in eval mode, required when
                             needs_shape_judge (the trainer passes its EMA lips encoder);
                             the other strategies ignore it.

        Returns:
            Dictionary of losses including 'total'.
        """
        pass

    def compute_validation_losses(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Losses of one validation batch (same arguments as compute_losses, without augment).

        A validation pass must measure the same thing in every epoch, so that the
        best checkpoint is chosen by comparing like with like. For a single strategy
        that is its training loss without the random augmentations.
        """
        return self.compute_losses(**kwargs, augment=False)

    @abstractmethod
    def get_description(self) -> str:
        """Return human-readable description of this strategy."""
        pass


class SelfReconStrategy(TrainingStrategy):
    """
    Self-reconstruction with optional reference mouth corruption (paper §3.1.1).

    Each batch:
      1. Extract z_lips from blendshapes + mouth crop of gt_frame.
      2. Optionally blur the reference mouth region with a random Gaussian.
      3. Reconstruct gt_frame_masked using the (possibly corrupted) reference and z_lips.
      4. Loss compares the output against the original gt_frame.

    Reference corruption (sigma_max > 0, corrupt_probability > 0):
        Each batch samples σ ~ Uniform(0, sigma_max) then blurs the reference
        mouth by σ pixels before ref_proj sees it. When σ is large, ref_proj
        cannot read the reference mouth, so the model must rely on z_lips for
        mouth shape. Varying σ per batch prevents the model learning a binary
        "blurred → use z_lips, clear → copy" policy.

        sigma_max=0 or corrupt_probability=0 disables corruption entirely,
        giving pure paper-style self-reconstruction.

    ColorJitter on the z_lips source breaks any z_lips→colour coupling
    (FlashLips Appendix A.1).
    """

    def __init__(
        self,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
    ):
        super().__init__()
        self.sigma_max = sigma_max
        self.corrupt_probability = corrupt_probability
        self.color_jitter = create_color_jitter_transform()
        if self.color_jitter is not None:
            logger.info(
                f"ColorJitter enabled: brightness={VISUAL_EDITOR_CONFIG.COLOR_JITTER_BRIGHTNESS}, "
                f"contrast={VISUAL_EDITOR_CONFIG.COLOR_JITTER_CONTRAST}, "
                f"saturation={VISUAL_EDITOR_CONFIG.COLOR_JITTER_SATURATION}, "
                f"hue={VISUAL_EDITOR_CONFIG.COLOR_JITTER_HUE}, "
                f"p={VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY}"
            )
        if sigma_max > 0 and corrupt_probability > 0:
            logger.info(
                f"Reference mouth corruption enabled: "
                f"sigma_max={sigma_max}, p={corrupt_probability}"
            )

    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        gt_editor_mask: torch.Tensor,
        ref_editor_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
        z_cross_input: Optional[torch.Tensor] = None,
        augment: bool = True,
        shape_judge: Optional[torch.nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        # ColorJitter applied to GT before extracting z_lips (FlashLips Appendix A.1):
        # breaks any z_lips→colour association. Loss compares against ORIGINAL gt_frame.
        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter if augment else None,
            VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY,
        )

        if blendshapes is None:
            raise ValueError(
                "blendshapes is None — the dataset must always provide a 'blendshapes' key. "
                "Check that blendshapes.npy exists and the DataLoader key is correct."
            )
        check_editor_masks(gt_editor_mask, ref_editor_mask)

        z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)

        # Pre-computed or cached latents, where given, spare the frozen VAE's encodes
        with torch.no_grad():
            z_gt = vae_latents(visual_editor, gt_frame, z_gt)
            z_gt_masked = vae_latents(visual_editor, gt_frame_masked, z_gt_masked)

            # Optionally corrupt reference mouth before ref_proj sees it.
            # Pre-computed z_ref is for the clean reference — cannot be used
            # when corruption is applied, so we re-encode the corrupted version.
            if augment and self.sigma_max > 0 and torch.rand(1).item() < self.corrupt_probability:
                sigma = torch.empty(1).uniform_(0, self.sigma_max).item()
                ref_for_proj = corrupt_reference_mouth(ref_frame, ref_mask, sigma)
                z_ref_for_proj = visual_editor.encode(ref_for_proj, deterministic=True)
            else:
                ref_for_proj = ref_frame
                z_ref_for_proj = vae_latents(visual_editor, ref_frame, z_ref)

        # Paper §3.1.1: reference passed to model, z_lips controls mouth shape.
        out = visual_editor(
            gt_frame_masked, ref_for_proj, z_lips,
            ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref_for_proj,
            return_latent=True,
        )
        pred, z_pred = out.image, out.z_out

        # The masked losses cover the region the editor generates: its input mask
        return criterion(pred, gt_frame, z_pred, z_gt, gt_editor_mask, lips_mask)

    def get_description(self) -> str:
        if self.sigma_max > 0 and self.corrupt_probability > 0:
            return (
                f"Self-reconstruction + ref mouth corruption "
                f"(sigma_max={self.sigma_max}, p={self.corrupt_probability})"
            )
        return "Self-reconstruction (paper §3.1.1)"


class CrossReconStrategy(TrainingStrategy):
    """
    Cross-reconstruction training.

    Extracts z_lips from gt_frame (frame A), then asks the Visual Editor to paint that
    mouth shape onto ref_frame (frame B): the editor's input is B with its editor mask
    zeroed. The loss targets are one of CROSS_TARGETS:
      appearance  region-specific (VisualEditorLoss.compute_cross_recon_losses):
                    - mouth region → L1 against gt_frame (where z_lips came from)
                    - non-mouth    → latent L1 against ref_frame (identity to preserve)
                    - whole image  → VGG and VGGFace against ref_frame
      shape       the mouth region judged by its shape alone
                  (VisualEditorLoss.compute_cross_shape_losses):
                    - mouth region → L1 between the shape judge's reading of the output's
                                     mouth and of gt_frame's, in gt_frame's crop box
                                     (gt_mask); no appearance target
                    - non-mouth    → latent L1 against ref_frame
                    - outside the mouth region → VGG and VGGFace against ref_frame, with
                                     ref_frame's pixels in the mouth region
                  The shape judge is a frozen lips encoder (shape_judge, which the trainer
                  passes). The mouth region's appearance is left to the self-reconstruction
                  samples, so shape is for the mixed strategy at a cross fraction below 1.
    The mouth region is the reference's editor mask, the region zeroed in the editor's input.

    The editor's reference is B, in one of CROSS_REFERENCES:
      visible  B unmasked, as the paper's self-reconstruction passes its reference
               (§3.1.1). It shows B's own mouth while z_lips carries A's.
      blanked  B with its editor mask zeroed, ref_frame * (1 - ref_editor_mask): the
               editor's input itself, whose latent is z_cross_input. B's mouth is in
               neither of the editor's inputs.
    The loss targets are the same for both.

    Either way the reference is the edited frame. At inference, and in the trainer's
    sync check, the reference is a frame of the character's reference pool, unmasked, and
    never the edited frame (evaluation/stage1.run_editor); the self-reconstruction
    samples also draw theirs from the pool.

    Args:
        reference: one of CROSS_REFERENCES (training.cross_reference).
        targets:   one of CROSS_TARGETS (training.cross_targets).

    Raises:
        ValueError: reference is not one of CROSS_REFERENCES, or targets not one of
            CROSS_TARGETS; shape targets with the visible reference. With B's mouth in the
            reference the editor can copy it: the shape targets take the loss's pulls
            toward B's mouth out of the mouth region, and are meant to be tried with this
            one gone too.
    """

    def __init__(self, reference: str = CROSS_REFERENCE_VISIBLE, targets: str = CROSS_TARGETS_APPEARANCE):
        super().__init__()
        check_cross_reference(reference)
        check_cross_targets(targets)
        if targets == CROSS_TARGETS_SHAPE and reference != CROSS_REFERENCE_BLANKED:
            raise ValueError(
                f"training.cross_targets={CROSS_TARGETS_SHAPE} needs "
                f"training.cross_reference={CROSS_REFERENCE_BLANKED}, got {reference!r}: with B's "
                "mouth in the reference the editor can copy it, and the shape targets are meant "
                "to be tried with B's mouth out of the reference."
            )
        self.reference = reference
        self.targets = targets
        self.color_jitter = create_color_jitter_transform()

    @property
    def needs_shape_judge(self) -> bool:
        return self.targets == CROSS_TARGETS_SHAPE

    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        gt_editor_mask: torch.Tensor,
        ref_editor_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
        z_cross_input: Optional[torch.Tensor] = None,
        augment: bool = True,
        shape_judge: Optional[torch.nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter if augment else None,
            VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY,
        )

        if blendshapes is None:
            raise ValueError(
                "blendshapes is None — the dataset must always provide a 'blendshapes' key. "
                "Check that blendshapes.npy exists and the DataLoader key is correct."
            )
        check_editor_masks(gt_editor_mask, ref_editor_mask)

        z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)

        with torch.no_grad():
            z_gt = vae_latents(visual_editor, gt_frame, z_gt)
            z_ref = vae_latents(visual_editor, ref_frame, z_ref)
            ref_frame_masked = ref_frame * (1.0 - ref_editor_mask)
            z_ref_masked = vae_latents(visual_editor, ref_frame_masked, z_cross_input)

        # The blanked reference is the editor's input, so its latent is the input's.
        # z_ref stays the latent of B unmasked: it is the non-mouth target below.
        if self.reference == CROSS_REFERENCE_BLANKED:
            reference, z_reference = ref_frame_masked, z_ref_masked
        else:
            reference, z_reference = ref_frame, z_ref

        out = visual_editor(
            ref_frame_masked,
            reference,
            z_lips,
            ref_mouth_mask=None,
            z_masked=z_ref_masked,
            z_ref=z_reference,
            return_latent=True,
        )
        pred, z_pred = out.image, out.z_out

        if self.targets == CROSS_TARGETS_SHAPE:
            return criterion.compute_cross_shape_losses(
                pred=pred,
                z_pred=z_pred,
                mouth_source=gt_frame,
                mouth_source_mask=gt_mask,
                identity_source=ref_frame,
                z_identity_source=z_ref,
                mouth_mask=ref_editor_mask,
                judge=shape_judge,
            )
        return criterion.compute_cross_recon_losses(
            pred=pred,
            z_pred=z_pred,
            mouth_source=gt_frame,
            z_mouth_source=z_gt,
            identity_source=ref_frame,
            z_identity_source=z_ref,
            mouth_mask=ref_editor_mask,
            lips_mask=lips_mask,
        )

    def get_description(self) -> str:
        return f"Cross-reconstruction (reference {self.reference}, targets {self.targets})"


class MixedStrategy(TrainingStrategy):
    """
    Self-reconstruction and cross-reconstruction batches in a fixed proportion.

    Each training batch is wholly one kind. With cross fraction p:
      - Epochs 0..warmup_epochs-1: self-reconstruction only.
      - From epoch warmup_epochs on, the batch at index k = batch_idx + epoch is
        cross-reconstruction when floor((k + 1) p) - floor(k p) == 1. The cross batches
        are spread evenly: any n consecutive batches of an epoch, the whole epoch
        included, hold floor(n p) or ceil(n p) of them (n p exactly when it is whole).
        p is taken exactly as given (fractions.Fraction), so floating-point rounding
        does not move a cross batch.
      - The epoch in k shifts the pattern by one batch per epoch, so that every batch
        position, and with an unshuffled loader every frame, gets both kinds over the
        epochs: at p = a/b in lowest terms, cross in a of every b consecutive epochs.

    p = 0 is self-reconstruction only, p = 1 cross-reconstruction only (after the warmup).
    p = 0.5 is strict 1:1 alternation, cross when batch_idx + epoch is odd: the strategy
    named "alternating" (ALTERNATING_CROSS_FRACTION).

    At p = 0 a training batch is exactly a "self_recon" batch with the same blur settings
    (the same calls and the same random draws); only the validation differs.

    A training batch's losses come with a copy of each under 'self_' or 'cross_' by its
    kind, which the trainer logs apart (train/self_*, train/cross_*); the unprefixed keys
    mix the two kinds.

    Validation does not depend on p, the epoch or the warmup: see compute_validation_losses.

    Args:
        cross_fraction:      p, the share of cross-reconstruction batches after the warmup,
                             in [0, 1].
        warmup_epochs:       epochs of self-reconstruction only before the mix starts (default 0)
        sigma_max:           reference-blur sigma_max of the self-reconstruction batches
        corrupt_probability: reference-blur probability of the self-reconstruction batches
        cross_reference:     the reference of the cross-reconstruction batches, in training
                             and in validation, one of CROSS_REFERENCES (CrossReconStrategy)
        cross_targets:       the loss targets of the cross-reconstruction batches, in training
                             and in validation, one of CROSS_TARGETS (CrossReconStrategy)

    Raises:
        ValueError: cross_fraction is not a number in [0, 1]; cross_reference is not one of
            CROSS_REFERENCES, or is blanked at p = 0. At p = 0 no training batch is
            cross-reconstruction, so a blanked reference would change only the validation's
            cross half, and with it which epoch is kept as *_best.pt, not the training.
            cross_targets is not one of CROSS_TARGETS, or is shape at p = 0 (for the same
            reason), at p = 1 (no self-reconstruction batch teaches the mouth region's
            appearance, which the shape targets leave out), or with the visible reference.
    """

    def __init__(
        self,
        cross_fraction: float,
        warmup_epochs: int = 0,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
        cross_reference: str = CROSS_REFERENCE_VISIBLE,
        cross_targets: str = CROSS_TARGETS_APPEARANCE,
    ):
        super().__init__()
        if (isinstance(cross_fraction, bool) or not isinstance(cross_fraction, numbers.Real)
                or not 0 <= cross_fraction <= 1):
            raise ValueError(
                f"cross_fraction (training.cross_fraction) is the share of cross-reconstruction "
                f"batches, a number in [0, 1]; got {cross_fraction!r}"
            )
        self.cross_fraction = cross_fraction
        self._exact_fraction = Fraction(cross_fraction)
        check_cross_reference(cross_reference)
        check_cross_targets(cross_targets)
        if cross_targets == CROSS_TARGETS_SHAPE and self._exact_fraction == 0:
            raise ValueError(
                f"training.cross_targets={CROSS_TARGETS_SHAPE} sets the targets of the "
                "cross-reconstruction batches, and at training.cross_fraction 0 no training batch "
                "is one: it would change only the validation's cross half, and with it which epoch "
                f"is kept as *_best.pt. Leave it {CROSS_TARGETS_APPEARANCE!r} at 0, or set a cross "
                "fraction above 0."
            )
        if cross_targets == CROSS_TARGETS_SHAPE and self._exact_fraction == 1:
            raise ValueError(
                f"training.cross_targets={CROSS_TARGETS_SHAPE} leaves the appearance of the mouth "
                "region to the self-reconstruction batches, and at training.cross_fraction 1 there "
                "are none after the warmup: nothing would teach it. Set a cross fraction below 1."
            )
        if cross_reference == CROSS_REFERENCE_BLANKED and self._exact_fraction == 0:
            raise ValueError(
                f"training.cross_reference={CROSS_REFERENCE_BLANKED} sets the reference of the "
                "cross-reconstruction batches, and at training.cross_fraction 0 no training batch "
                "is one: it would change only the validation's cross half, and with it which epoch "
                f"is kept as *_best.pt. Leave it {CROSS_REFERENCE_VISIBLE!r} at 0, or set a cross "
                "fraction above 0."
            )
        self.self_strategy = SelfReconStrategy(
            sigma_max=sigma_max, corrupt_probability=corrupt_probability,
        )
        self.cross_strategy = CrossReconStrategy(reference=cross_reference, targets=cross_targets)
        self.warmup_epochs = warmup_epochs

    @property
    def needs_shape_judge(self) -> bool:
        return self.cross_strategy.needs_shape_judge

    def is_cross_batch(self, batch_idx: int, epoch: int) -> bool:
        """Whether training batch batch_idx of the epoch is cross-reconstruction (class docstring)."""
        if epoch < self.warmup_epochs:
            return False
        k = batch_idx + epoch
        p = self._exact_fraction
        return math.floor((k + 1) * p) - math.floor(k * p) == 1

    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        gt_editor_mask: torch.Tensor,
        ref_editor_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
        z_cross_input: Optional[torch.Tensor] = None,
        augment: bool = True,
        shape_judge: Optional[torch.nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        kwargs = dict(
            batch_idx=batch_idx,
            epoch=epoch,
            lips_encoder=lips_encoder,
            visual_editor=visual_editor,
            criterion=criterion,
            gt_frame=gt_frame,
            gt_frame_masked=gt_frame_masked,
            ref_frame=ref_frame,
            gt_mask=gt_mask,
            ref_mask=ref_mask,
            gt_editor_mask=gt_editor_mask,
            ref_editor_mask=ref_editor_mask,
            device=device,
            lips_mask=lips_mask,
            blendshapes=blendshapes,
            z_gt=z_gt,
            z_gt_masked=z_gt_masked,
            z_ref=z_ref,
            z_cross_input=z_cross_input,
            augment=augment,
            shape_judge=shape_judge,
        )
        if self.is_cross_batch(batch_idx, epoch):
            kind, losses = "cross", self.cross_strategy.compute_losses(**kwargs)
        else:
            kind, losses = "self", self.self_strategy.compute_losses(**kwargs)
        return {**losses, **{f"{kind}_{key}": value for key, value in losses.items()}}

    def compute_validation_losses(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Both halves on every batch, without augmentation, whatever p, the epoch and the
        warmup: 'self_*' and 'cross_*', and unprefixed their 1:1 mean.

        The trainer keeps the epoch of the lowest unprefixed 'total' as *_best.pt. The mean
        is 1:1 rather than weighted by p so that every value of p picks its best checkpoint
        by the same quantity, and runs at different p can be compared on it. A mean
        weighted by p would follow each run's training mix, but would pick each run's
        checkpoint by a different criterion, and at p = 0 or 1 would ignore one half
        altogether. 1:1 is also the alternating strategy's own mix (p = 0.5).
        """
        self_losses = self.self_strategy.compute_validation_losses(**kwargs)
        cross_losses = self.cross_strategy.compute_validation_losses(**kwargs)
        losses = {key: (self_losses[key] + cross_losses[key]) / 2 for key in self_losses}
        losses.update({f"self_{key}": value for key, value in self_losses.items()})
        losses.update({f"cross_{key}": value for key, value in cross_losses.items()})
        return losses

    def get_description(self) -> str:
        return (
            f"Mixed self/cross, cross fraction {self.cross_fraction} "
            f"(warmup_epochs={self.warmup_epochs}; self batches: {self.self_strategy.get_description()}; "
            f"cross batches: {self.cross_strategy.get_description()})"
        )


# The strategy named "alternating": the mixed strategy at this cross fraction, strict 1:1
ALTERNATING_CROSS_FRACTION = 0.5

STRATEGY_NAMES = ("self_recon", "mixed", "alternating")


def create_strategy(strategy_name: str = "self_recon", **kwargs) -> TrainingStrategy:
    """
    Create a training strategy by name.

    Args:
        strategy_name: One of STRATEGY_NAMES:
            "self_recon"   SelfReconStrategy (the paper's §3.1.1)
            "mixed"        MixedStrategy at cross_fraction
            "alternating"  MixedStrategy at ALTERNATING_CROSS_FRACTION (strict 1:1)
        **kwargs:
            sigma_max (float):          Max blur sigma for reference corruption, in
                                        "self_recon" and in the self-recon batches of the
                                        others. 0 = disabled (pure paper self-recon).
            corrupt_probability (float): Probability of applying corruption each batch
                                        (every strategy). 0 = disabled.
            warmup_epochs (int):        Epochs of pure self-recon before the mix starts.
                                        "mixed" and "alternating" only (default 0).
            cross_fraction (float or None): The share of cross-reconstruction batches
                                        (training.cross_fraction): required by "mixed",
                                        None for the others.
            cross_reference (str):      The reference of the cross-reconstruction batches
                                        (training.cross_reference), one of CROSS_REFERENCES;
                                        default CROSS_REFERENCE_VISIBLE, the only one
                                        "self_recon" takes.
            cross_targets (str):        The loss targets of the cross-reconstruction batches
                                        (training.cross_targets), one of CROSS_TARGETS;
                                        default CROSS_TARGETS_APPEARANCE, the only one
                                        "self_recon" takes.

    Returns:
        Configured TrainingStrategy instance.

    Raises:
        ValueError: an unknown name; "mixed" without cross_fraction; cross_fraction given
            to another strategy, or outside [0, 1]; an unknown cross_reference, or a
            blanked one where no training batch is cross-reconstruction ("self_recon",
            "mixed" at 0); unknown cross_targets, or shape ones with "self_recon", with
            "mixed" at 0 or 1, or with the visible cross reference (MixedStrategy).
    """
    if strategy_name not in STRATEGY_NAMES:
        raise ValueError(
            f"Unknown strategy: {strategy_name!r}. Choose from {STRATEGY_NAMES}"
        )

    cross_fraction = kwargs.get("cross_fraction")
    if strategy_name == "mixed" and cross_fraction is None:
        raise ValueError(
            "The mixed strategy needs its cross fraction: set training.cross_fraction "
            "(the share of cross-reconstruction batches, in [0, 1])."
        )
    if strategy_name != "mixed" and cross_fraction is not None:
        raise ValueError(
            f"training.cross_fraction is {cross_fraction!r}, but the {strategy_name!r} strategy has "
            f"no cross fraction to set ('alternating' is {ALTERNATING_CROSS_FRACTION}). Use "
            "training.strategy=mixed with it, or leave it null. For self-reconstruction "
            "batches only, validated as the mixed strategy validates, use mixed with 0."
        )
    cross_reference = kwargs.get("cross_reference", CROSS_REFERENCE_VISIBLE)
    check_cross_reference(cross_reference)
    if strategy_name == "self_recon" and cross_reference != CROSS_REFERENCE_VISIBLE:
        raise ValueError(
            f"training.cross_reference is {cross_reference!r}, but the 'self_recon' strategy has "
            "no cross-reconstruction batches for it to apply to. Use training.strategy=mixed "
            "(with a cross fraction above 0) or alternating with it, or leave it "
            f"{CROSS_REFERENCE_VISIBLE!r}."
        )
    cross_targets = kwargs.get("cross_targets", CROSS_TARGETS_APPEARANCE)
    check_cross_targets(cross_targets)
    if strategy_name == "self_recon" and cross_targets != CROSS_TARGETS_APPEARANCE:
        raise ValueError(
            f"training.cross_targets is {cross_targets!r}, but the 'self_recon' strategy has "
            "no cross-reconstruction batches for them to apply to. Use training.strategy=mixed "
            "(with a cross fraction between 0 and 1) or alternating with them, or leave them "
            f"{CROSS_TARGETS_APPEARANCE!r}."
        )

    corruption = dict(
        sigma_max=kwargs.get("sigma_max", VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX),
        corrupt_probability=kwargs.get(
            "corrupt_probability", VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY
        ),
    )
    if strategy_name == "self_recon":
        strategy: TrainingStrategy = SelfReconStrategy(**corruption)
    else:
        if strategy_name == "alternating":
            cross_fraction = ALTERNATING_CROSS_FRACTION
        strategy = MixedStrategy(
            cross_fraction=cross_fraction,
            warmup_epochs=kwargs.get("warmup_epochs", 0),
            cross_reference=cross_reference,
            cross_targets=cross_targets,
            **corruption,
        )
    logger.info(f"Training strategy: {strategy.get_description()}")
    return strategy
