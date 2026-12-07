"""
Manual test script to visualize mouth and lips masks.

Shows random training samples with mask overlays to verify:
1. Mouth mask coverage (dilation, offset)
2. Lips mask tightness (minimal dilation)
3. Landmark accuracy

Controls:
  n/SPACE - Next random sample
  p/BACKSPACE - Previous sample (cycles through history)
  s - Save current visualization
  q/ESC - Quit
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).parents[2]  # flash_lips/

# Import directly to avoid heavy diffusers dependency chain
from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG


def create_mask_generator(image_size, landmarks):
    """Create MaskGenerator with lazy import to avoid heavy dependencies."""
    # Import here to avoid pulling in torch/diffusers at module level
    from flash_lips.scripts.training.mask_generator import MaskGenerator
    return MaskGenerator(image_size=image_size, landmarks=landmarks)


def load_character_data(character_name: str):
    """Load frames and landmarks for a character."""
    character_path = _ROOT / "data/characters" / character_name
    
    # Load landmarks
    landmarks_path = character_path / "landmarks" / "landmarks.npy"
    if not landmarks_path.exists():
        raise FileNotFoundError(f"Landmarks not found: {landmarks_path}")
    
    landmarks = np.load(landmarks_path)
    print(f"Loaded landmarks: {landmarks.shape}")  # (N, 106, 2)
    
    # Get frame paths
    frames_dir = character_path / "frames"
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    
    frame_paths = sorted(frames_dir.glob("*.png"))
    print(f"Found {len(frame_paths)} frames")
    
    return landmarks, frame_paths, character_path


def create_mask_overlay(frame: np.ndarray, mask: np.ndarray, color: tuple, alpha: float = 0.4) -> np.ndarray:
    """Create a visualization with mask overlaid on frame."""
    result = frame.copy()
    
    # Create colored overlay
    overlay = np.zeros_like(frame)
    overlay[:] = color
    
    # Apply mask
    mask_3ch = np.stack([mask] * 3, axis=-1)
    result = np.where(mask_3ch > 0.5, 
                      (overlay * alpha + result * (1 - alpha)).astype(np.uint8),
                      result)
    
    # Draw mask contour
    mask_uint8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 2)
    
    return result


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray, color: tuple = (0, 255, 255), show_indices: bool = True) -> np.ndarray:
    """Draw landmarks on frame with optional index labels."""
    result = frame.copy()
    
    # Draw mouth landmarks (indices 52-71)
    mouth_start = PIPELINE_CONFIG.MOUTH_ALL_START
    mouth_end = PIPELINE_CONFIG.MOUTH_ALL_END
    
    # Font settings for index labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6  # Increased for better readability
    thickness = 2
    
    for i, (x, y) in enumerate(landmarks):
        if mouth_start <= i < mouth_end:
            # Mouth landmarks in bright color
            cv2.circle(result, (int(x), int(y)), 3, color, -1)
            if show_indices:
                # Draw index label above the point
                label = str(i)
                cv2.putText(result, label, (int(x) - 8, int(y) - 8), 
                           font, font_scale, color, thickness)
        else:
            # Other landmarks in dim color
            cv2.circle(result, (int(x), int(y)), 2, (100, 100, 100), -1)
            if show_indices:
                # Draw index label for non-mouth landmarks (smaller, dimmer)
                label = str(i)
                cv2.putText(result, label, (int(x) - 6, int(y) - 6), 
                           font, font_scale * 0.75, (80, 80, 80), thickness)
    
    return result


def create_comparison_view(
    frame: np.ndarray,
    landmarks: np.ndarray,
    mask_generator,  # MaskGenerator instance
    frame_idx: int,
) -> np.ndarray:
    """Create side-by-side comparison of original, mouth mask, and lips mask."""
    h, w = frame.shape[:2]
    
    # Get masks
    mouth_mask = mask_generator.create_mouth_mask(frame_idx).numpy()[0]  # (H, W)
    lips_mask = mask_generator.create_lips_mask(frame_idx).numpy()[0]    # (H, W)
    
    # Calculate mask areas
    mouth_area = mouth_mask.sum()
    lips_area = lips_mask.sum()
    
    # Create visualizations
    # 1. Original with landmarks
    view_landmarks = draw_landmarks(frame, landmarks)
    
    # 2. Mouth mask overlay (red)
    view_mouth = create_mask_overlay(frame, mouth_mask, (0, 0, 255), alpha=0.4)
    
    # 3. Lips mask overlay (blue)
    view_lips = create_mask_overlay(frame, lips_mask, (255, 100, 0), alpha=0.4)
    
    # 4. Both masks overlaid
    view_both = create_mask_overlay(frame, mouth_mask, (0, 0, 255), alpha=0.3)
    view_both = create_mask_overlay(view_both, lips_mask, (255, 100, 0), alpha=0.4)
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    cv2.putText(view_landmarks, f"Frame {frame_idx}", (5, 20), font, font_scale, (0, 255, 0), thickness)
    cv2.putText(view_landmarks, "Landmarks with indices", (5, h - 10), font, font_scale, (0, 255, 255), thickness)
    
    cv2.putText(view_mouth, "Mouth Mask", (5, 20), font, font_scale, (0, 255, 0), thickness)
    cv2.putText(view_mouth, f"Area: {mouth_area:.0f}px", (5, h - 10), font, font_scale, (0, 0, 255), thickness)
    
    cv2.putText(view_lips, "Lips Mask", (5, 20), font, font_scale, (0, 255, 0), thickness)
    lips_valid = "valid" if lips_area >= VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD else "INVALID (too small)"
    cv2.putText(view_lips, f"Area: {lips_area:.0f}px ({lips_valid})", (5, h - 10), font, font_scale, (255, 100, 0), thickness)
    
    cv2.putText(view_both, "Both Masks", (5, 20), font, font_scale, (0, 255, 0), thickness)
    cv2.putText(view_both, "Red=mouth, Blue=lips", (5, h - 10), font, font_scale, (255, 255, 255), thickness)
    
    # Arrange in 2x2 grid
    top_row = cv2.hconcat([view_landmarks, view_mouth])
    bottom_row = cv2.hconcat([view_lips, view_both])
    result = cv2.vconcat([top_row, bottom_row])
    
    return result


class MaskViewer:
    """Interactive viewer for mask visualizations."""
    
    def __init__(self, character_name: str):
        self.character_name = character_name
        self.landmarks, self.frame_paths, self.character_path = load_character_data(character_name)
        self.output_path = _ROOT / "output/tests/manual_test_masks" / character_name
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Create mask generator (lazy import)
        self.mask_generator = create_mask_generator(
            image_size=(256, 256),
            landmarks=self.landmarks
        )
        
        # History of viewed indices
        self.history = []
        self.history_idx = -1
        
        # Valid frame indices (where we have both frame and landmarks)
        self.valid_indices = list(range(min(len(self.frame_paths), len(self.landmarks))))
        
        print(f"\nMask Viewer initialized for '{character_name}'")
        print(f"Valid frames: {len(self.valid_indices)}")
        print(f"\nConfig:")
        print(f"  Mouth dilation: kernel={PIPELINE_CONFIG.MASK_DILATION_KERNEL_SIZE}, iterations={PIPELINE_CONFIG.MASK_DILATION_ITERATIONS}")
        print(f"  Lips dilation: kernel={PIPELINE_CONFIG.LIPS_MASK_DILATION_KERNEL_SIZE}, iterations={PIPELINE_CONFIG.LIPS_MASK_DILATION_ITERATIONS}")
        print(f"  Min lips area (τ_lips): {VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD}px")
        print(f"\nControls:")
        print("  n/SPACE - Next random sample")
        print("  p/BACKSPACE - Previous sample")
        print("  s - Save current image")
        print("  q/ESC - Quit")
    
    def get_random_frame(self) -> int:
        """Get a random valid frame index."""
        return random.choice(self.valid_indices)
    
    def load_frame(self, frame_idx: int) -> np.ndarray:
        """Load a frame by index."""
        frame_path = self.frame_paths[frame_idx]
        frame = cv2.imread(str(frame_path))
        return frame
    
    def show_sample(self, frame_idx: int):
        """Show visualization for a frame."""
        frame = self.load_frame(frame_idx)
        landmarks = self.landmarks[frame_idx]
        
        view = create_comparison_view(frame, landmarks, self.mask_generator, frame_idx)
        
        cv2.imshow("Mask Viewer", view)
        
        return view
    
    def run(self):
        """Run the interactive viewer."""
        cv2.namedWindow("Mask Viewer", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Mask Viewer", 1024, 1024)
        
        # Start with a random sample
        frame_idx = self.get_random_frame()
        self.history.append(frame_idx)
        self.history_idx = 0
        
        current_view = None
        
        while True:
            current_view = self.show_sample(frame_idx)
            
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('n') or key == ord(' '):  # Next random
                frame_idx = self.get_random_frame()
                # Add to history (truncate forward history if navigating back)
                self.history = self.history[:self.history_idx + 1]
                self.history.append(frame_idx)
                self.history_idx = len(self.history) - 1
            elif key == ord('p') or key == 8:  # Previous
                if self.history_idx > 0:
                    self.history_idx -= 1
                    frame_idx = self.history[self.history_idx]
            elif key == ord('s'):  # Save
                save_path = self.output_path / f"mask_visualization_{frame_idx:06d}.png"
                cv2.imwrite(str(save_path), current_view)
                print(f"Saved: {save_path}")
        
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Visualize mouth and lips masks")
    parser.add_argument(
        "--character",
        default="test_character",
        help="Character name to visualize"
    )
    
    args = parser.parse_args()
    
    try:
        viewer = MaskViewer(args.character)
        viewer.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
