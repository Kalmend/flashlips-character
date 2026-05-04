"""
Mask generation utilities for training data augmentation.

Generates mouth region masks from facial landmarks or fallback ellipses.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md) - Code quality improvements
"""

import logging
from typing import Optional

import cv2
import numpy as np
import torch

from ..data.config import CONFIG as PIPELINE_CONFIG

logger = logging.getLogger(__name__)


class MaskGenerator:
    """
    Generates mouth region masks for training.
    
    Supports two modes:
    1. Landmark-based: Uses facial landmarks to create precise mouth masks
    2. Ellipse-based: Uses a fallback ellipse for when landmarks are unavailable
    
    Args:
        image_size: Size of the output mask (height, width)
        landmarks: Optional array of facial landmarks (N, 106, 2) in InsightFace format
    
    Example:
        >>> generator = MaskGenerator(image_size=(256, 256), landmarks=landmarks_106)
        >>> mask = generator.create_mouth_mask(frame_idx=0)
        >>> mask.shape
        torch.Size([1, 256, 256])
    """
    
    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        landmarks: Optional[np.ndarray] = None,
    ):
        self.image_size = image_size
        self.landmarks = landmarks
        self.height, self.width = image_size
    
    def create_mouth_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create mouth region mask for a specific frame.y
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W) where 1=mouth region
        """
        if self.landmarks is not None and frame_idx < len(self.landmarks):
            return self._create_landmark_mask(frame_idx)
        else:
            return self._create_ellipse_mask()
    
    def _create_landmark_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create mask from facial landmarks.
        
        Uses mouth landmarks from InsightFace 106-point format (indices 52-71)
        to create a precise mask with dilation for coverage.
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W)
        """
        landmarks = self.landmarks[frame_idx]  # (106, 2)
        
        # Extract mouth landmarks
        mouth_landmarks = landmarks[
            PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END
        ]
        
        # Optionally include chin and right face landmarks for larger mouth region coverage
        if PIPELINE_CONFIG.INCLUDE_CHIN_IN_MOUTH_MASK:
            # Bottom center chin point (index 0)
            bottom_chin = landmarks[PIPELINE_CONFIG.BOTTOM_CHIN_INDEX:PIPELINE_CONFIG.BOTTOM_CHIN_INDEX+1]
            # Left side chin (indices 4-8)
            chin_landmarks = landmarks[
                PIPELINE_CONFIG.CHIN_LANDMARKS_START:PIPELINE_CONFIG.CHIN_LANDMARKS_END
            ]
            # Right side face (indices 20-24)
            right_face_landmarks = landmarks[
                PIPELINE_CONFIG.RIGHT_FACE_START:PIPELINE_CONFIG.RIGHT_FACE_END
            ]
            # Combine mouth, bottom chin, left chin, and right face landmarks
            mouth_landmarks = np.vstack([mouth_landmarks, bottom_chin, chin_landmarks, right_face_landmarks])
        
        # Create mask
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        # Draw filled convex hull
        hull = cv2.convexHull(mouth_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)
        
        # Dilate to ensure coverage
        kernel_size = PIPELINE_CONFIG.MASK_DILATION_KERNEL_SIZE
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=PIPELINE_CONFIG.MASK_DILATION_ITERATIONS)
        
        # Apply vertical offset if configured (shift down for conservative landmarks)
        vertical_offset = PIPELINE_CONFIG.MASK_VERTICAL_OFFSET
        if vertical_offset > 0:
            # Shift mask down by translating
            M = np.float32([[1, 0, 0], [0, 1, vertical_offset]])
            mask = cv2.warpAffine(mask, M, (self.width, self.height), borderValue=0)
        elif vertical_offset < 0:
            # Shift mask up
            M = np.float32([[1, 0, 0], [0, 1, vertical_offset]])
            mask = cv2.warpAffine(mask, M, (self.width, self.height), borderValue=0)
        
        return torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)
    
    def _create_ellipse_mask(self) -> torch.Tensor:
        """
        Create fallback ellipse mask.
        
        Uses configuration-defined ellipse parameters for typical
        aligned 256x256 faces.
        
        Returns:
            mask: Binary mask (1, H, W)
        """
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        center = (
            PIPELINE_CONFIG.ELLIPSE_MASK_CENTER_X,
            PIPELINE_CONFIG.ELLIPSE_MASK_CENTER_Y
        )
        axes = (
            PIPELINE_CONFIG.ELLIPSE_MASK_WIDTH_RADIUS,
            PIPELINE_CONFIG.ELLIPSE_MASK_HEIGHT_RADIUS
        )
        
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        
        return torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)
    
    def create_lips_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create tight lips mask for L_lips loss (FlashLips paper).
        
        Uses same mouth landmarks but with minimal dilation for precise
        lip coverage. Returns zero mask if landmarks unavailable or mask too small
        (τ_lips threshold), which signals the loss function to skip lips loss.
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W) where 1=lips region (zeros if invalid)
        """
        # Return zero mask if no landmarks available
        if self.landmarks is None or frame_idx >= len(self.landmarks):
            return torch.zeros((1, self.height, self.width), dtype=torch.float32)
        
        landmarks = self.landmarks[frame_idx]  # (106, 2)
        
        # Extract mouth landmarks (same as mouth mask)
        mouth_landmarks = landmarks[
            PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END
        ]
        
        # Create mask
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        # Draw filled convex hull
        hull = cv2.convexHull(mouth_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)
        
        # Minimal dilation (tighter than mouth mask)
        kernel_size = PIPELINE_CONFIG.LIPS_MASK_DILATION_KERNEL_SIZE
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=PIPELINE_CONFIG.LIPS_MASK_DILATION_ITERATIONS)
        
        # Check minimum area threshold (τ_lips from FlashLips)
        # Return zeros if below threshold - loss function handles this
        mask_area = mask.sum()
        if mask_area < PIPELINE_CONFIG.MIN_LIPS_MASK_AREA:
            return torch.zeros((1, self.height, self.width), dtype=torch.float32)
        
        return torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)
