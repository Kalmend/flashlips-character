"""
Visual verification for mouth masks, lips masks, and z_lips encoder.

Produces a multi-panel PNG showing real frames with mask overlays,
the masked UNet input, and (if blendshapes are available) a bar chart
of blendshape coefficients.

Usage:
    python -m flash_lips.scripts.tests.visualize_masks [--character test_character]

Output:
    output/tests/visualize_masks/<character>/mask_visualization_<frame>.png
    output/tests/visualize_masks/<character>/mask_visualization_grid.png

The output/ directory is gitignored. Never write into data/.
No display window is required — all output is saved to disk.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_ROOT = Path(__file__).parents[2]      # flash_lips/
_REPO = Path(__file__).parents[3]      # ai-streamer/
sys.path.insert(0, str(_REPO))

CHARACTER_DEFAULT = "test_character"
DATA_ROOT = _ROOT / "data/characters"
_OUTPUT_ROOT = _ROOT / "output/tests/visualize_masks"
N_FRAMES_DEFAULT = 6       # how many frames to include in the grid
PANEL_W, PANEL_H = 256, 256


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _load_frame(path: Path) -> np.ndarray:
    """Load frame as H×W×3 RGB uint8."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot load {path}")
    return cv2.cvtColor(cv2.resize(bgr, (PANEL_W, PANEL_H)), cv2.COLOR_BGR2RGB)


def _overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,  # H×W float32 in [0,1]
    color: tuple,      # (R, G, B)
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend mask colour over frame."""
    out = frame.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32)
    m = mask[:, :, None]  # H×W×1
    out = out * (1 - alpha * m) + c * alpha * m
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out mask region (simulate UNet input)."""
    out = frame.astype(np.float32).copy()
    out[mask > 0.5] = 0.0
    return out.astype(np.uint8)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Stamp text onto top of image."""
    out = img.copy()
    cv2.putText(
        out, text, (4, 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.putText(
        out, text, (4, 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
    )
    return out


def _draw_border(img: np.ndarray, colour: tuple, thickness: int = 2) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), colour, thickness)
    return out


def _blendshape_bar(
    blendshapes: np.ndarray,  # (52,)
    width: int = PANEL_W * 2,
    height: int = PANEL_H,
    highlight_top: int = 10,
) -> np.ndarray:
    """Horizontal bar chart of blendshape coefficients."""
    n = len(blendshapes)
    bar_h = max(3, height // (n + 1))
    img = np.ones((height, width, 3), dtype=np.uint8) * 30

    top_indices = np.argsort(np.abs(blendshapes))[-highlight_top:]

    for i, val in enumerate(blendshapes):
        y = i * (height // n)
        bw = int(abs(val) * (width - 60))
        color = (80, 180, 80) if i in top_indices else (60, 100, 60)
        cv2.rectangle(img, (50, y), (50 + bw, y + bar_h - 1), color, -1)
        cv2.putText(
            img, f"{i:02d}:{val:.2f}", (0, y + bar_h - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 200, 200), 1, cv2.LINE_AA
        )

    cv2.putText(
        img, "Blendshapes (52 ARKit coefficients)", (2, height - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 200, 255), 1, cv2.LINE_AA
    )
    return img


# ---------------------------------------------------------------------------
# Single-frame visualisation
# ---------------------------------------------------------------------------

def visualise_frame(
    frame_idx: int,
    character_dir: Path,
    landmarks: np.ndarray,
    blendshapes: Optional[np.ndarray],
) -> np.ndarray:
    """Return H×W grid image for one frame (no file I/O)."""
    from flash_lips.scripts.training.mask_generator import MaskGenerator

    frame_path = character_dir / "frames" / f"{frame_idx:06d}.png"
    frame_rgb = _load_frame(frame_path)

    gen = MaskGenerator(image_size=(PANEL_H, PANEL_W), landmarks=landmarks)

    mouth_mask_t = gen.create_mouth_mask(frame_idx)      # (1, H, W)
    lips_mask_t  = gen.create_lips_mask(frame_idx)       # (1, H, W)
    mouth_np = mouth_mask_t[0].numpy()                   # (H, W)
    lips_np  = lips_mask_t[0].numpy()                    # (H, W)

    # ---- panel column A: mouth mask overlay (pink) ----
    col_a_mouth = _label(
        _draw_border(
            _overlay_mask(frame_rgb, mouth_np, (255, 100, 180)),
            (255, 100, 180)
        ),
        f"mouth_mask  cover={mouth_np.mean()*100:.1f}%"
    )

    # ---- panel column B: lips mask overlay (red) ----
    col_b_lips = _label(
        _draw_border(
            _overlay_mask(frame_rgb, lips_np, (255, 60, 60)),
            (255, 60, 60)
        ),
        f"lips_mask  cover={lips_np.mean()*100:.1f}%"
    )

    # ---- panel column C: masked input (what UNet sees) ----
    col_c_masked = _label(
        _draw_border(_apply_mask(frame_rgb, mouth_np), (120, 120, 255)),
        "target_masked (UNet input)"
    )

    # ---- panel column D: both masks combined ----
    combined = np.clip(mouth_np + lips_np, 0, 1)
    col_d_combined = _label(
        _draw_border(
            _overlay_mask(frame_rgb, combined, (255, 180, 0)),
            (255, 180, 0)
        ),
        "mouth+lips combined"
    )

    top_row = np.concatenate([col_a_mouth, col_b_lips, col_c_masked, col_d_combined], axis=1)

    # ---- bottom row: raw mask maps as greyscale ----
    def _grey(arr: np.ndarray, title: str) -> np.ndarray:
        g = (arr * 255).astype(np.uint8)
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        rgb = cv2.resize(rgb, (PANEL_W, PANEL_H))
        return _label(rgb, title)

    mouth_grey = _grey(mouth_np, "mouth_mask raw")
    lips_grey  = _grey(lips_np,  "lips_mask raw")

    # ---- flip consistency check ----
    flipped_frame = np.flip(frame_rgb, axis=1)
    flipped_mouth = np.flip(mouth_np, axis=1)
    flip_overlay  = _label(
        _draw_border(
            _overlay_mask(flipped_frame, flipped_mouth, (100, 255, 100)),
            (100, 255, 100)
        ),
        "H-flip (mask must mirror)"
    )

    # ---- original for comparison ----
    original = _label(
        _draw_border(frame_rgb, (180, 180, 180)),
        f"original  frame {frame_idx:05d}"
    )

    if blendshapes is not None and frame_idx < len(blendshapes):
        bs = blendshapes[frame_idx]  # (52,)
        bs_bar = _blendshape_bar(bs, width=PANEL_W * 2, height=PANEL_H)
        bottom_row = np.concatenate([original, mouth_grey, lips_grey, flip_overlay], axis=1)
        # add blendshape bar as a third row spanning all 4 panels
        bs_bar_full = cv2.resize(bs_bar, (PANEL_W * 4, PANEL_H))
        return np.concatenate([top_row, bottom_row, bs_bar_full], axis=0)
    else:
        bottom_row = np.concatenate([original, mouth_grey, lips_grey, flip_overlay], axis=1)
        return np.concatenate([top_row, bottom_row], axis=0)


# ---------------------------------------------------------------------------
# Grid over N frames
# ---------------------------------------------------------------------------

def visualise_grid(
    character_dir: Path,
    n_frames: int = N_FRAMES_DEFAULT,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate a grid image showing masks for N evenly-spaced frames."""
    landmarks_path = character_dir / "landmarks" / "landmarks.npy"
    blendshapes_path = character_dir / "landmarks" / "blendshapes.npy"

    if not landmarks_path.exists():
        raise FileNotFoundError(f"Landmarks not found: {landmarks_path}")

    landmarks = np.load(landmarks_path)
    blendshapes = np.load(blendshapes_path) if blendshapes_path.exists() else None

    n_total = landmarks.shape[0]
    indices = np.linspace(0, n_total - 1, n_frames, dtype=int).tolist()

    # Verify frame files exist for selected indices
    available = []
    for idx in indices:
        p = character_dir / "frames" / f"{idx:06d}.png"
        if p.exists():
            available.append(idx)
    if not available:
        raise FileNotFoundError(f"No frames found under {character_dir}/frames/")

    rows = []
    for idx in available:
        panel = visualise_frame(idx, character_dir, landmarks, blendshapes)
        rows.append(panel)

    grid = np.concatenate(rows, axis=0)

    if output_path is None:
        output_path = _OUTPUT_ROOT / character_dir.name / "mask_visualization_grid.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return output_path


# ---------------------------------------------------------------------------
# Per-frame saving
# ---------------------------------------------------------------------------

def save_frame_visualisation(
    frame_idx: int,
    character_dir: Path,
    landmarks: np.ndarray,
    blendshapes: Optional[np.ndarray] = None,
) -> Path:
    """Save single-frame visualisation."""
    panel = visualise_frame(frame_idx, character_dir, landmarks, blendshapes)
    out = _OUTPUT_ROOT / character_dir.name / f"mask_visualization_{frame_idx:06d}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise mouth/lips masks on real character frames"
    )
    parser.add_argument("--character", default=CHARACTER_DEFAULT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--frames", type=int, default=N_FRAMES_DEFAULT,
        help="Number of evenly-spaced frames to include in the grid"
    )
    parser.add_argument(
        "--frame", type=int, default=None,
        help="Single specific frame index to visualise"
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    char_dir = Path(args.data_root) / args.character
    if not char_dir.exists():
        print(f"ERROR: character directory not found: {char_dir}")
        sys.exit(1)

    landmarks_path = char_dir / "landmarks" / "landmarks.npy"
    if not landmarks_path.exists():
        print(f"ERROR: landmarks not found: {landmarks_path}")
        sys.exit(1)

    landmarks = np.load(landmarks_path)
    blendshapes_path = char_dir / "landmarks" / "blendshapes.npy"
    blendshapes = np.load(blendshapes_path) if blendshapes_path.exists() else None

    if blendshapes is not None:
        print(f"blendshapes.npy found: {blendshapes.shape}")
    else:
        print("blendshapes.npy not found — bar chart will be omitted")

    if args.frame is not None:
        out = save_frame_visualisation(args.frame, char_dir, landmarks, blendshapes)
        print(f"Saved: {out}")
    else:
        out = visualise_grid(
            char_dir, n_frames=args.frames, output_path=args.output
        )
        print(f"Saved grid ({args.frames} frames): {out}")

    print("\nWhat to verify:")
    print("  Pink overlay (mouth_mask)  — should cover lower face incl. chin")
    print("  Red overlay  (lips_mask)   — tighter, just the lips proper")
    print("  Black region (target_masked) — what the UNet sees as input")
    print("  Green overlay (H-flip)     — mask must mirror the frame exactly")
    print("  Bar chart                  — 52 blendshape values, non-zero = expressive frame")


if __name__ == "__main__":
    main()
