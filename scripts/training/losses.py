"""
Loss functions for Visual Editor training.

Implements the loss functions from FlashLips paper:
- L1 losses (latent, pixel, masked regions)
- VGG perceptual loss
- VGGFace identity loss

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from ..models.config import VISUAL_EDITOR_CONFIG

logger = logging.getLogger(__name__)


class VGGPerceptualLoss(nn.Module):
    """
    VGG-19 perceptual loss.
    
    Computes feature-space loss using intermediate layers of a pretrained
    VGG-19 network. Helps preserve high-level structure and style.
    
    Uses layers: relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
    
    Args:
        feature_layers: List of layer indices to use (default: [1, 6, 11, 20, 29])
        weights: Loss weight for each layer (default: equal weights)
    
    Example:
        >>> loss_fn = VGGPerceptualLoss()
        >>> pred = torch.randn(2, 3, 256, 256)
        >>> target = torch.randn(2, 3, 256, 256)
        >>> loss = loss_fn(pred, target)
    """
    
    def __init__(
        self,
        feature_layers: Optional[list] = None,
        weights: Optional[list] = None,
    ):
        super().__init__()
        
        # Default feature layers (relu1_1, relu2_1, relu3_1, relu4_1, relu5_1)
        if feature_layers is None:
            feature_layers = [1, 6, 11, 20, 29]
        
        self.feature_layers = feature_layers
        
        # Default equal weights
        if weights is None:
            weights = [1.0] * len(feature_layers)
        
        self.weights = weights
        
        # Load pretrained VGG-19
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        
        # Extract feature layers
        self.slices = nn.ModuleList()
        prev_layer = 0
        for layer_idx in feature_layers:
            self.slices.append(vgg[prev_layer:layer_idx+1])
            prev_layer = layer_idx + 1
        
        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False
        
        # VGG expects ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        
        logger.info(
            f"VGGPerceptualLoss initialized with layers {feature_layers}"
        )
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute VGG perceptual loss.
        
        Args:
            pred: Predicted images (B, 3, H, W) in [0, 1] range
            target: Target images (B, 3, H, W) in [0, 1] range
        
        Returns:
            loss: Scalar perceptual loss
        """
        # Normalize for VGG
        pred_norm = (pred - self.mean) / self.std
        target_norm = (target - self.mean) / self.std
        
        # Extract features and compute loss
        loss = 0.0
        x_pred = pred_norm
        x_target = target_norm
        
        for slice_net, weight in zip(self.slices, self.weights):
            x_pred = slice_net(x_pred)
            x_target = slice_net(x_target)
            loss += weight * F.l1_loss(x_pred, x_target)
        
        return loss


class VGGFaceIdentityLoss(nn.Module):
    """
    Face identity preservation loss using FaceNet (InceptionResnetV1).
    
    Uses a face recognition model pretrained on VGGFace2 to compute layer-wise
    feature MAE loss, matching the FlashLips paper formulation:
    
        L_vggface = Σ_l MAE(ψ_l(x̂), ψ_l(x))
    
    where ψ_l extracts features at layer l. This is more expressive than
    comparing only final embeddings.
    
    Uses facenet-pytorch InceptionResnetV1 pretrained on VGGFace2 dataset.
    Extracts features after repeat_1 (low), repeat_2 (mid), repeat_3 (high).
    
    Example:
        >>> loss_fn = VGGFaceIdentityLoss()
        >>> pred = torch.randn(2, 3, 256, 256)
        >>> target = torch.randn(2, 3, 256, 256)
        >>> loss = loss_fn(pred, target)
    """
    
    def __init__(self, layer_weights: Optional[list] = None):
        super().__init__()
        
        # Default equal weights for 3 feature layers
        if layer_weights is None:
            layer_weights = [1.0, 1.0, 1.0]
        self.layer_weights = layer_weights
        
        # Use InceptionResnetV1 pretrained on VGGFace2 for face recognition
        try:
            from facenet_pytorch import InceptionResnetV1
            
            # Load pretrained model on VGGFace2
            model = InceptionResnetV1(pretrained='vggface2')
            model.eval()
            
            # FaceNet trained on 160x160 images
            self.facenet_input_size = 160
            
            # Extract feature extraction layers (before classification head)
            # InceptionResnetV1 architecture:
            # conv2d_1a -> conv2d_2a -> conv2d_2b -> maxpool_3a -> conv2d_3b -> 
            # conv2d_4a -> conv2d_4b -> repeat_1 -> mixed_6a -> repeat_2 -> 
            # mixed_7a -> repeat_3 -> block8 -> avgpool_1a
            
            # Build sequential segments for feature extraction at different depths
            self.stem = nn.Sequential(
                model.conv2d_1a, model.conv2d_2a, model.conv2d_2b, model.maxpool_3a,
                model.conv2d_3b, model.conv2d_4a, model.conv2d_4b
            )
            self.repeat_1 = model.repeat_1   # After Inception-ResNet-A
            self.mixed_6a = model.mixed_6a
            self.repeat_2 = model.repeat_2   # After Inception-ResNet-B
            self.mixed_7a = model.mixed_7a
            self.repeat_3 = model.repeat_3   # After Inception-ResNet-C
            
            # Freeze all parameters
            for module in [self.stem, self.repeat_1, self.mixed_6a, 
                          self.repeat_2, self.mixed_7a, self.repeat_3]:
                for param in module.parameters():
                    param.requires_grad = False
            
            logger.info(
                f"VGGFaceIdentityLoss initialized with layer-wise MAE "
                f"(weights: {layer_weights})"
            )
            
        except ImportError:
            logger.error(
                "facenet-pytorch not installed. Install with: pip install facenet-pytorch"
            )
            raise
    
    def _extract_features(self, x: torch.Tensor) -> list:
        """Extract features at multiple layers."""
        features = []
        
        # Stem
        x = self.stem(x)
        
        # After repeat_1 (Inception-ResNet-A) - low level
        x = self.repeat_1(x)
        features.append(x)
        
        # After repeat_2 (Inception-ResNet-B) - mid level
        x = self.mixed_6a(x)
        x = self.repeat_2(x)
        features.append(x)
        
        # After repeat_3 (Inception-ResNet-C) - high level
        x = self.mixed_7a(x)
        x = self.repeat_3(x)
        features.append(x)
        
        return features
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute layer-wise identity preservation loss.
        
        Args:
            pred: Predicted images (B, 3, H, W) in [0, 1] range
            target: Target images (B, 3, H, W) in [0, 1] range
        
        Returns:
            loss: Scalar identity loss (sum of layer-wise MAE)
        """
        # Resize to 160x160 (FaceNet input size)
        pred_resized = F.interpolate(
            pred, 
            size=(self.facenet_input_size, self.facenet_input_size), 
            mode='bilinear', 
            align_corners=False
        )
        target_resized = F.interpolate(
            target, 
            size=(self.facenet_input_size, self.facenet_input_size), 
            mode='bilinear', 
            align_corners=False
        )
        
        # Per-image prewhitening (FaceNet preprocessing)
        def prewhiten(images: torch.Tensor) -> torch.Tensor:
            """Apply per-image prewhitening as expected by InceptionResnetV1."""
            mean = images.mean(dim=(1, 2, 3), keepdim=True)
            std = images.std(dim=(1, 2, 3), keepdim=True)
            std = torch.clamp(std, min=1e-4)
            return (images - mean) / std
        
        pred_norm = prewhiten(pred_resized)
        target_norm = prewhiten(target_resized)
        
        # Extract features at multiple layers
        feat_pred = self._extract_features(pred_norm)
        with torch.no_grad():
            feat_target = self._extract_features(target_norm)
        
        # Compute layer-wise MAE loss
        loss = 0.0
        for f_pred, f_target, weight in zip(feat_pred, feat_target, self.layer_weights):
            loss += weight * F.l1_loss(f_pred, f_target)
        
        return loss


class VisualEditorLoss(nn.Module):
    """
    Combined loss for Visual Editor training.
    
    Implements the loss from FlashLips paper (Appendix, Section A.2):
    
    L_total = 0.1 * L1_latent
            + 0.1 * L1_masked_latent
            + 10  * L1_pixel_masked
            + 100 * L1_pixel_lips
            + 50  * L_VGG
            + 5   * L_VGGFace
    
    The masked terms, in latent and in pixel space, are per-element means over the
    mask's support (positions times channels), so each enters at its stated weight. The
    lips term is applied per sample (Eq. 6): to the samples whose lips area is at least τ_lips
    (VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD), averaged over those samples.
    
    Args:
        use_vgg: Whether to include VGG perceptual loss (default: True)
        use_vggface: Whether to include VGGFace identity loss (default: True)
    
    Example:
        >>> criterion = VisualEditorLoss()
        >>> pred = torch.randn(2, 3, 256, 256)
        >>> target = torch.randn(2, 3, 256, 256)
        >>> z_pred = torch.randn(2, 4, 32, 32)
        >>> z_target = torch.randn(2, 4, 32, 32)
        >>> mouth_mask = torch.ones(2, 1, 256, 256)
        >>> losses = criterion(pred, target, z_pred, z_target, mouth_mask)
        >>> losses['total'].backward()
    """
    
    def __init__(
        self,
        use_vgg: bool = True,
        use_vggface: bool = True,
    ):
        super().__init__()
        
        self.use_vgg = use_vgg
        self.use_vggface = use_vggface
        
        # Perceptual losses (only create if needed)
        if use_vgg:
            self.vgg = VGGPerceptualLoss()
        
        if use_vggface:
            self.vggface = VGGFaceIdentityLoss()
        
        logger.info(
            f"VisualEditorLoss initialized: VGG={use_vgg}, VGGFace={use_vggface}"
        )

    @staticmethod
    def _l1_masked(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """MAE_w over the batch: |pred - target| inside the (B, 1, H, W) mask, divided by
        the number of masked elements (positions times channels)."""
        support = (mask.sum() * pred.shape[1]).clamp(min=1)
        return ((pred - target).abs() * mask).sum() / support

    @staticmethod
    def _l1_pixel_lips(
        pred: torch.Tensor, target: torch.Tensor, lips_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Eq. 6 per sample: the MAE_w of each sample whose lips area is at least
        τ_lips, averaged over those samples; 0 when there is no lips mask or no sample
        qualifies."""
        if lips_mask is None:
            return torch.tensor(0.0, device=pred.device)
        area = lips_mask.flatten(1).sum(1)                                     # (B,)
        applies = (area >= VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD).float()  # (B,)
        error = ((pred - target).abs() * lips_mask).flatten(1).sum(1)
        per_sample = error / (area * pred.shape[1]).clamp(min=1)
        return (per_sample * applies).sum() / applies.sum().clamp(min=1)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        mouth_mask: torch.Tensor,
        lips_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            pred: Predicted image (B, 3, H, W) in [0, 1] range
            target: Ground truth image (B, 3, H, W) in [0, 1] range
            z_pred: Predicted latent (B, 4, h, w)
            z_target: Target latent (B, 4, h, w)
            mouth_mask: Binary mouth mask (B, 1, H, W), 1=mouth region
            lips_mask: Optional tighter lips mask (B, 1, H, W). If None, uses mouth_mask.
        
        Returns:
            Dictionary of losses:
                - 'l1_latent': L1 on full latent
                - 'l1_latent_masked': L1 on masked region latent
                - 'l1_pixel_masked': L1 on masked pixel region
                - 'l1_pixel_lips': L1 on lips region pixels
                - 'vgg': VGG perceptual loss (if enabled)
                - 'vggface': VGGFace identity loss (if enabled)
                - 'total': Sum of all weighted losses
        """
        losses = {}
        
        # L1 on full latent
        losses['l1_latent'] = (
            F.l1_loss(z_pred, z_target) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_LATENT
        )
        
        # L1 on masked region latent
        # Downsample mask to latent resolution
        mask_small = F.interpolate(
            mouth_mask.float(),
            size=z_pred.shape[-2:],
            mode='nearest'
        )
        losses['l1_latent_masked'] = (
            self._l1_masked(z_pred, z_target, mask_small)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_LATENT_MASKED
        )
        
        # L1 on masked pixel region
        losses['l1_pixel_masked'] = (
            self._l1_masked(pred, target, mouth_mask)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_PIXEL_MASKED
        )
        
        # L1 on lips region (FlashLips Equation 6), per sample
        losses['l1_pixel_lips'] = (
            self._l1_pixel_lips(pred, target, lips_mask)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_PIXEL_LIPS
        )
        
        # VGG perceptual loss
        if self.use_vgg:
            losses['vgg'] = self.vgg(pred, target) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGG
        else:
            losses['vgg'] = torch.tensor(0.0, device=pred.device)
        
        # VGGFace identity loss
        if self.use_vggface:
            losses['vggface'] = self.vggface(pred, target) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGGFACE
        else:
            losses['vggface'] = torch.tensor(0.0, device=pred.device)
        
        # Total loss
        losses['total'] = sum(losses.values())
        
        return losses

    def compute_cross_recon_losses(
        self,
        pred: torch.Tensor,
        z_pred: torch.Tensor,
        mouth_source: torch.Tensor,
        z_mouth_source: torch.Tensor,
        identity_source: torch.Tensor,
        z_identity_source: torch.Tensor,
        mouth_mask: torch.Tensor,
        lips_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Region-specific loss for cross-reconstruction training.

        In cross-recon a frame B is reconstructed with z_lips taken from frame A.
        The output must satisfy two targets simultaneously:
          - mouth region  → match mouth_source (frame A, where z_lips came from)
          - non-mouth     → match identity_source (frame B, whose identity to preserve)

        Args:
            pred:              Visual Editor output image (B, 3, H, W) in [0, 1]
            z_pred:            Output latent (B, 4, h, w)
            mouth_source:      Frame A — z_lips source; mouth target (B, 3, H, W)
            z_mouth_source:    VAE latent of mouth_source (B, 4, h, w)
            identity_source:   Frame B — identity target (B, 3, H, W)
            z_identity_source: VAE latent of identity_source (B, 4, h, w)
            mouth_mask:        Binary mask (B, 1, H, W), 1 = mouth region of frame B
            lips_mask:         Optional tight lips mask (B, 1, H, W)

        Returns:
            Dictionary of losses (same keys as forward(), includes 'total').
        """
        losses = {}

        mask_small = F.interpolate(
            mouth_mask.float(),
            size=z_pred.shape[-2:],
            mode='nearest',
        )
        inv_mask_small = 1.0 - mask_small

        # Latent L1 — non-mouth region → identity_source
        losses['l1_latent'] = (
            self._l1_masked(z_pred, z_identity_source, inv_mask_small)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_LATENT
        )

        # Latent L1 — mouth region → mouth_source
        losses['l1_latent_masked'] = (
            self._l1_masked(z_pred, z_mouth_source, mask_small)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_LATENT_MASKED
        )

        # Pixel L1 — mouth region → mouth_source
        losses['l1_pixel_masked'] = (
            self._l1_masked(pred, mouth_source, mouth_mask)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_PIXEL_MASKED
        )

        # Pixel L1 — tight lips region → mouth_source, per sample
        losses['l1_pixel_lips'] = (
            self._l1_pixel_lips(pred, mouth_source, lips_mask)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_PIXEL_LIPS
        )

        # Perceptual losses — full image vs identity_source.
        if self.use_vgg:
            losses['vgg'] = self.vgg(pred, identity_source) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGG
        else:
            losses['vgg'] = torch.tensor(0.0, device=pred.device)

        if self.use_vggface:
            losses['vggface'] = (
                self.vggface(pred, identity_source) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGGFACE
            )
        else:
            losses['vggface'] = torch.tensor(0.0, device=pred.device)

        losses['total'] = sum(losses.values())

        return losses

    def compute_cross_shape_losses(
        self,
        pred: torch.Tensor,
        z_pred: torch.Tensor,
        mouth_source: torch.Tensor,
        mouth_source_mask: torch.Tensor,
        identity_source: torch.Tensor,
        z_identity_source: torch.Tensor,
        mouth_mask: torch.Tensor,
        judge: nn.Module,
    ) -> Dict[str, torch.Tensor]:
        """
        Cross-reconstruction loss that judges the hole by its mouth's shape alone.

        Frame B is reconstructed with z_lips taken from frame A. No term asks the hole for
        the appearance of A or of B; the self-reconstruction samples teach it.
          - outside the hole → latent L1 against identity_source (B)
          - VGG and VGGFace  → against B, on the prediction with B's pixels in the hole,
                               pred·(1 − m) + B·m: no gradient reaches the hole, the image
                               stays a whole face for the networks, and the pixels around
                               the hole are judged next to B's own
          - inside the hole  → 'lips_shape': L1 between the judge's reading of the
                               prediction's mouth and of A's, times
                               VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_LIPS_SHAPE

        The judge reads the mouth with the lips encoder's mouth-crop branch
        (FlashLipsEncoder.mouth_features) in A's crop box. Both of its inputs have B's
        pixels outside the hole: the prediction, pred·m + B·(1 − m), and the target,
        A·m + B·(1 − m), the image the hole's L1 terms ask for in compute_cross_recon_losses.
        They differ in the hole alone, so the term reaches the editor's output there only.
        The target's reading takes no gradient. The blendshape branch is left out: the
        blendshapes of the output cannot be computed, and A's on both sides would cancel.

        The terms of compute_cross_recon_losses that judge the hole by appearance
        ('l1_latent_masked', 'l1_pixel_masked', 'l1_pixel_lips') are 0, so that both entry
        points give the same keys.

        Args:
            pred:              Visual Editor output image (B, 3, H, W) in [0, 1]
            z_pred:            Output latent (B, 4, h, w)
            mouth_source:      Frame A, where z_lips came from (B, 3, H, W)
            mouth_source_mask: A's landmark mouth mask (B, 1, H, W), whose box the judge crops
            identity_source:   Frame B, the edited frame (B, 3, H, W)
            z_identity_source: VAE latent of identity_source (B, 4, h, w)
            mouth_mask:        Binary mask (B, 1, H, W), 1 = the hole the editor fills in B
            judge:             A frozen lips encoder (FlashLipsEncoder) in eval mode: no
                               parameter requires a gradient

        Returns:
            Dictionary of losses: the keys of compute_cross_recon_losses and 'lips_shape'.

        Raises:
            ValueError: no judge, a judge in training mode (its BatchNorm statistics would
                follow the batch), or one with a parameter that requires a gradient.
        """
        _check_judge(judge)
        losses = {}
        zero = pred.new_zeros(())

        mask_small = F.interpolate(
            mouth_mask.float(),
            size=z_pred.shape[-2:],
            mode='nearest',
        )

        # Latent L1 — outside the hole → identity_source
        losses['l1_latent'] = (
            self._l1_masked(z_pred, z_identity_source, 1.0 - mask_small)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_L1_LATENT
        )
        losses['l1_latent_masked'] = zero
        losses['l1_pixel_masked'] = zero
        losses['l1_pixel_lips'] = zero

        # Perceptual losses — outside the hole: B's own pixels fill it
        outside = pred * (1.0 - mouth_mask) + identity_source * mouth_mask
        if self.use_vgg:
            losses['vgg'] = self.vgg(outside, identity_source) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGG
        else:
            losses['vgg'] = zero

        if self.use_vggface:
            losses['vggface'] = (
                self.vggface(outside, identity_source) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_VGGFACE
            )
        else:
            losses['vggface'] = zero

        # Mouth shape — inside the hole, read by the judge against A's
        inside = pred * mouth_mask + identity_source * (1.0 - mouth_mask)
        with torch.no_grad():
            target_features = judge.mouth_features(
                mouth_source * mouth_mask + identity_source * (1.0 - mouth_mask), mouth_source_mask,
            )
        losses['lips_shape'] = (
            F.l1_loss(judge.mouth_features(inside, mouth_source_mask), target_features)
            * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_LIPS_SHAPE
        )

        losses['total'] = sum(losses.values())

        return losses


def _check_judge(judge: Optional[nn.Module]) -> None:
    """Raises ValueError unless judge is a lips encoder in eval mode whose parameters
    require no gradient (VisualEditorLoss.compute_cross_shape_losses)."""
    if judge is None:
        raise ValueError(
            "The shape term needs its judge, a frozen lips encoder: the trainer passes its EMA "
            "lips encoder as shape_judge when training.cross_targets is 'shape'."
        )
    if judge.training:
        raise ValueError(
            "The shape judge is in training mode: its BatchNorm statistics would follow each "
            "batch. Put it in eval mode."
        )
    trainable = [name for name, param in judge.named_parameters() if param.requires_grad]
    if trainable:
        raise ValueError(
            f"The shape judge must be frozen, but {trainable[:3]} require a gradient: the shape "
            "term would train the judge to agree with the output."
        )
