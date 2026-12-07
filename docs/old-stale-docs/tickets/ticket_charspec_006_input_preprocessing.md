## Ticket: Input Preprocessing Helper for LipsEncoder

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned  
**Priority:** Low — Enhancement for usability, not required for functionality  
**Depends On:** C1-2 (Lips Encoder)  
**Blocks:** None

### Objective

Add an optional input preprocessing helper to `LipsEncoder` to standardize image normalization and reduce potential for subtle bugs when users forget to normalize inputs.

### Background

The `LipsEncoder.forward()` docstring states:
> Expected to be RGB images normalized to [0, 1] or [-1, 1].

However, the model accepts any input values without validation or normalization. While this provides flexibility (and ResNet handles arbitrary ranges), it can lead to:
1. Subtle training bugs if normalization is inconsistent
2. Confusion about expected input format
3. Different performance characteristics if inputs aren't normalized

The pretrained ImageNet weights expect specific normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).

### Proposed Solution

Add optional preprocessing utilities:

```python
# Option 1: Class method for preprocessing
class LipsEncoder(nn.Module):
    
    # ImageNet normalization constants
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    
    def preprocess(
        self, 
        images: torch.Tensor,
        normalize: bool = True,
        input_range: str = "0_1"  # "0_1" or "0_255"
    ) -> torch.Tensor:
        """
        Preprocess input images for the encoder.
        
        Args:
            images: Input tensor (B, C, H, W)
            normalize: Whether to apply ImageNet normalization
            input_range: Input value range ("0_1" or "0_255")
        
        Returns:
            Preprocessed tensor ready for forward()
        """
        if input_range == "0_255":
            images = images / 255.0
        
        if normalize:
            mean = torch.tensor(self.IMAGENET_MEAN, device=images.device)
            std = torch.tensor(self.IMAGENET_STD, device=images.device)
            images = (images - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        
        return images


# Option 2: Standalone function
def preprocess_face_crops(
    images: torch.Tensor,
    input_range: str = "0_1",
    normalize: bool = True,
) -> torch.Tensor:
    """Preprocess face crops for LipsEncoder."""
    ...
```

### Alternative: torchvision.transforms Integration

Document recommended transform pipeline instead of adding methods:

```python
from torchvision import transforms

# Recommended preprocessing for LipsEncoder
lips_encoder_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),  # Converts to [0, 1]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
```

### Deliverables

- [ ] Decide on approach (class method vs standalone vs documentation-only)
- [ ] Implement chosen approach
- [ ] Add tests for preprocessing
- [ ] Update `LipsEncoder` docstring with usage examples
- [ ] Update training scripts to use consistent preprocessing

### Acceptance Criteria

- [ ] Clear guidance on expected input format
- [ ] Optional normalization helper available
- [ ] Works with both PIL images and tensors
- [ ] No breaking changes to existing API
- [ ] Tests verify preprocessing produces expected output

### Out of Scope

- Input size validation (ResNet handles variable sizes via adaptive pooling)
- Data augmentation (handled by training pipeline)
- GPU/CPU transfer (user responsibility)

### Technical Notes

**Why ImageNet normalization matters:**
- Pretrained ResNet-18 weights were trained with ImageNet normalization
- Using different normalization changes the effective input distribution
- The model can still learn with different normalization, but convergence may differ

**When to apply:**
- Always when using `pretrained=True`
- Optional when training from scratch (model will adapt)

### References

- Parent ticket: `ticket_charspec_002_lips_encoder.md`
- torchvision transforms: https://pytorch.org/vision/stable/transforms.html
- ImageNet normalization values: Standard across PyTorch pretrained models
