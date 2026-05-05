#!/usr/bin/env python3
"""
General-purpose frame viewer.

Displays a sequence of face-crop frames from disk and lets you scroll through
them with the keyboard or a slider.  Optionally loads a subset of frame indices
(e.g. from {character}_failed_frames.npy) so you only see the frames you care about.

Usage:
    # Browse all frames for a character
    python -m flash_lips.scripts.tools.frame_viewer \\
        --frames data/characters/long_character/frames

    # Browse only the blendshape-detection failures
    python -m flash_lips.scripts.tools.frame_viewer \\
        --frames data/characters/long_character/frames \\
        --indices output/debug/extract_blendshapes/long_character_failed_frames.npy

    # Browse an arbitrary comma-separated list of frame indices
    python -m flash_lips.scripts.tools.frame_viewer \\
        --frames data/characters/long_character/frames \\
        --index-list 100,101,102,500

Keyboard controls:
    Left / A      previous frame
    Right / D     next frame
    Home          first frame
    End           last frame
    Q / Escape    quit

The title bar shows:  position/total  |  frame index  |  filename
"""

import argparse
import sys
import tkinter as tk
from pathlib import Path
from typing import List, Optional

import numpy as np


def _load_indices(frames_dir: Path, indices_file: Optional[Path],
                  index_list: Optional[str]) -> List[Path]:
    """
    Return an ordered list of frame paths to display.

    Priority:
        1. --index-list (comma-separated integers)
        2. --indices    (path to .npy file of frame integers)
        3. all frames in --frames, sorted numerically
    """
    all_paths = sorted(frames_dir.glob("*.png"), key=lambda p: int(p.stem))
    idx_to_path = {int(p.stem): p for p in all_paths}

    if index_list is not None:
        indices = [int(x.strip()) for x in index_list.split(",") if x.strip()]
        result = []
        missing = []
        for i in indices:
            p = idx_to_path.get(i)
            if p is not None:
                result.append(p)
            else:
                missing.append(i)
        if missing:
            print(f"Warning: {len(missing)} requested indices not found in frames dir.")
        return result

    if indices_file is not None:
        raw = np.load(indices_file)
        result = []
        for i in raw:
            p = idx_to_path.get(int(i))
            if p is not None:
                result.append(p)
        print(f"Loaded {len(result)} frame paths from {indices_file}")
        return result

    return all_paths


class FrameViewer:
    """Tkinter-based scrollable frame viewer."""

    # Display size — frames are scaled to fit inside this box while preserving aspect ratio.
    MAX_W = 512
    MAX_H = 512

    def __init__(self, root: tk.Tk, paths: List[Path]):
        if not paths:
            raise ValueError("No frames to display.")

        self.root = root
        self.paths = paths
        self.pos = 0  # index into self.paths

        root.title("Frame Viewer")
        root.resizable(False, False)

        # Image label
        self.img_label = tk.Label(root, bg="black")
        self.img_label.pack()

        # Info bar: position / filename
        self.info_var = tk.StringVar()
        tk.Label(root, textvariable=self.info_var, anchor="w",
                 font=("Courier", 10)).pack(fill="x", padx=4)

        # Slider
        self.slider_var = tk.IntVar(value=0)
        self.slider = tk.Scale(
            root, from_=0, to=len(paths) - 1,
            orient="horizontal", variable=self.slider_var,
            command=self._on_slider,
            showvalue=False,
        )
        self.slider.pack(fill="x", padx=4, pady=(0, 4))

        # Key bindings
        root.bind("<Left>",  lambda _: self._step(-1))
        root.bind("<Right>", lambda _: self._step(1))
        root.bind("a",       lambda _: self._step(-1))
        root.bind("d",       lambda _: self._step(1))
        root.bind("<Home>",  lambda _: self._go(0))
        root.bind("<End>",   lambda _: self._go(len(paths) - 1))
        root.bind("q",       lambda _: root.destroy())
        root.bind("<Escape>", lambda _: root.destroy())

        self._show()

    # ------------------------------------------------------------------
    # Navigation helpers
    # ------------------------------------------------------------------

    def _go(self, pos: int):
        self.pos = max(0, min(len(self.paths) - 1, pos))
        self.slider_var.set(self.pos)
        self._show()

    def _step(self, delta: int):
        self._go(self.pos + delta)

    def _on_slider(self, value):
        new_pos = int(value)
        if new_pos != self.pos:
            self.pos = new_pos
            self._show()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _show(self):
        from PIL import Image, ImageTk  # lazy — tkinter must already be alive

        path = self.paths[self.pos]
        img = Image.open(path).convert("RGB")

        # Scale to fit MAX_W × MAX_H
        w, h = img.size
        scale = min(self.MAX_W / w, self.MAX_H / h, 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        tk_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=tk_img)
        self.img_label.image = tk_img  # keep reference

        frame_idx = int(path.stem)
        total = len(self.paths)
        self.info_var.set(
            f"{self.pos + 1}/{total}  |  frame {frame_idx}  |  {path.name}"
        )
        self.root.title(
            f"Frame Viewer  [{self.pos + 1}/{total}]  frame {frame_idx}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Scroll through face-crop frames, optionally filtered by index list."
    )
    parser.add_argument(
        "--frames", required=True, type=Path,
        help="Directory containing frame PNGs (named <index>.png).",
    )
    parser.add_argument(
        "--indices", type=Path, default=None,
        help="Path to a .npy file of integer frame indices to show (e.g. long_character_failed_frames.npy).",
    )
    parser.add_argument(
        "--index-list", type=str, default=None,
        help="Comma-separated list of frame indices to show, e.g. '100,101,500'.",
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="Start at this position in the filtered list (0-based, default 0).",
    )
    args = parser.parse_args()

    if not args.frames.is_dir():
        print(f"Error: frames directory not found: {args.frames}", file=sys.stderr)
        sys.exit(1)

    paths = _load_indices(args.frames, args.indices, args.index_list)
    if not paths:
        print("No frames found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(paths)} frames. Use ← → (or A D) to navigate, Q to quit.")

    root = tk.Tk()
    viewer = FrameViewer(root, paths)
    if args.start:
        viewer._go(args.start)
    root.mainloop()


if __name__ == "__main__":
    main()
