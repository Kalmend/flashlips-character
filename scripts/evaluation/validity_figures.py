"""
The figures of EX-21 and EX-23, drawn from a validity run's matrix.json and arrays.npz:

- calibration.png: each metric against the level of each change, with the ideal line where
  the value is known, the pass tolerance as a band, and the noise floor around the
  unchanged clip's reading; calibration_mouth.png the same for the mouth's metrics beyond
  its opening (mouth_metrics.py);
- cross_sensitivity.png: the largest movement of each metric under each change, over its
  noise floor; cross_sensitivity_<family>.png the same for the mouth's shape, motion and
  appearance metrics;
- contact_<change>.png: what each level of a change looks like on three frames (closed,
  half open, wide open), with FAN's and MediaPipe's inner-lip points on the warp;
- noise_floor.png: each metric's no-change intervals on the full clip and on the trainer's
  validation frames.

Colours follow the reference palette of the dataviz method: categorical blue, orange and
aqua in that order, a single-hue blue ramp for magnitude, grey ink for text and chrome.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import MEDIAPIPE_MOUTH_CONFIG, MOUTH_CONFIG, SYNC_CONFIG, VALIDITY_CONFIG
from .validity import CHANGE_BY_KEY, CHANGES, FAMILY, JUDGED, LABELS, WITHIN_SEARCH

SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BAND = "#efefef"
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SURFACE = "#ffffff"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 8,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 8.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
        "legend.fontsize": 7, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "lines.linewidth": 2,
        "lines.markersize": 4.5,
    })
    return plt


def _cells(report, change: str) -> List[Dict]:
    return [c for c in report["cells"] if c["change"] == change]


def _floor(report, metric: str) -> float:
    return report["noise_floor"]["full"]["metrics"][metric]["half_width"]


def _clean(report, metric: str) -> float:
    return report["noise_floor"]["full"]["metrics"][metric]["value"]


def _judged(report, family: Optional[str] = None) -> List[str]:
    """The judged metrics the run read (of *family*, if given): a run from before a metric
    was added has no floor for it."""
    return [m for m in JUDGED if m in report["noise_floor"]["full"]["metrics"]
            and (family is None or FAMILY[m] == family)]


def _changes(report) -> List:
    """The changes the run made."""
    return [c for c in CHANGES if c.key in report["cross_sensitivity"]]


# --------------------------------------------------------------------------- calibration

# (change, [metrics drawn as series], role shown in the title, ideal)
_PANELS = [
    [("warp", ["opening_ratio", "mp_opening_ratio"], "move", "mediapipe"),
     ("warp", ["opening_std_ratio", "mp_opening_std_ratio"], "move", None),
     ("warp", ["lmd"], "move", None),
     ("warp", ["de_inside", "de_outside"], "flat", None)],
    [("colour", ["de_inside"], "move", "identity"),
     ("colour", ["de_outside"], "flat", None),
     ("colour", ["opening_ratio", "mp_opening_ratio"], "flat", None),
     ("colour", ["sync_c"], "flat", None)],
    [("delay", ["offset"], "move", "minus_k"),
     ("delay", ["sync_c"], "flat within ±15", None),
     ("delay", ["sync_d"], "flat within ±15", None),
     None],
    [("replace", ["sync_c"], "move", None),
     ("replace", ["sync_d"], "move", None),
     None, None],
    [("blur", ["psnr", "psnr_mouth"], "move", None),
     ("blur", ["ssim", "ssim_mouth"], "move", None),
     ("blur", ["opening_ratio", "mp_opening_ratio"], "flat", None),
     ("blur", ["sync_c"], "flat", None)],
    [("jpeg", ["psnr", "psnr_mouth"], "move", None),
     ("jpeg", ["ssim", "ssim_mouth"], "move", None),
     ("jpeg", ["opening_ratio", "mp_opening_ratio"], "flat", None),
     ("jpeg", ["sync_c"], "flat", None)],
    [("freeze", ["opening_corr", "mp_opening_corr"], "move", None),
     ("freeze", ["opening_std_ratio", "mp_opening_std_ratio"], "move", None),
     ("freeze", ["sync_c"], "move", None),
     ("freeze", ["de_inside", "de_outside"], "flat", None)],
]
# The mouth's metrics beyond its opening (EX-23), drawn the same way
_MOUTH_PANELS = [
    [("warp", ["area_ratio", "mp_area_ratio"], "move", None),
     ("warp", ["contour", "mp_contour"], "move", None),
     ("warp", ["bs_std_ratio"], "move", None),
     ("warp", ["width_corr", "mp_width_corr"], "flat", None)],
    [("colour", ["lip_de"], "move", "identity"),
     ("colour", ["ssim_mask"], "move", None),
     ("colour", ["aspect_corr", "mp_aspect_corr"], "flat", None),
     ("colour", ["sync_visual"], "flat", None)],
    [("blur", ["flicker_ratio"], "move", None),
     ("blur", ["teeth_ratio", "cavity_ratio"], "move", None),
     ("blur", ["ssim_mask"], "move", None),
     ("blur", ["area_ratio", "mp_area_ratio"], "flat", None)],
    [("freeze", ["width_corr", "mp_width_corr"], "move", None),
     ("freeze", ["closure_recall", "mp_closure_recall"], "move", None),
     ("freeze", ["teeth_corr", "cavity_corr"], "move", None),
     ("freeze", ["lip_de"], "flat", None)],
    [("lag", ["lag", "mp_lag"], "move", "k"),
     ("lag", ["contour", "mp_contour"], "move", None),
     ("lag", ["sync_visual"], "move", None),
     ("lag", ["area_ratio", "mp_area_ratio"], "flat", None)],
]
_MARKERS = ("o", "s", "^")


def _x(change: str, levels: Sequence[float]) -> np.ndarray:
    """JPEG levels are drawn as quality falling left to right, at even spacing."""
    return np.arange(len(levels)) if change == "jpeg" else np.asarray(levels, dtype=float)


def draw_calibration(report, path: Path, panels=None, title: str = "EX-21 calibration") -> Path:
    """Each panel of *panels* (default _PANELS) whose change and metrics the run has."""
    plt = _style()
    made, judged = {c.key for c in _changes(report)}, set(_judged(report))
    panels = [[p if p is not None and p[0] in made and set(p[1]) <= judged else None for p in row]
              for row in (_PANELS if panels is None else panels)]
    panels = [row for row in panels if any(p is not None for p in row)]
    rows, cols = len(panels), max(len(r) for r in panels)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.35 * rows), squeeze=False)
    tol = report["settings"]["tolerances"]
    for r, row in enumerate(panels):
        for c in range(cols):
            ax = axes[r, c]
            panel = row[c] if c < len(row) else None
            if panel is None:
                ax.axis("off")
                continue
            change, metrics, role, ideal = panel
            cells = _cells(report, change)
            levels = [cell["level"] for cell in cells]
            x = _x(change, levels)
            main = metrics[0]
            h, base = _floor(report, main), _clean(report, main)
            if np.isfinite(h) and np.isfinite(base):
                ax.axhspan(base - h, base + h, color=BAND, zorder=0, lw=0)
            if ideal == "mediapipe":
                mp = np.array([cell["values"]["mp_opening_ratio"] for cell in cells])
                ax.fill_between(x, mp - tol["opening"], mp + tol["opening"], color=SERIES[1], alpha=0.15, lw=0)
                geometric = [cell["realised"]["geometric_opening_ratio"] for cell in cells]
                ax.plot(x, geometric, color=INK_2, lw=1, ls="--", zorder=1, label="landmarks moved with the pixels")
            elif ideal == "identity":
                band = np.maximum(tol["seam_relative"] * x, tol["seam_absolute"])
                ax.fill_between(x, x - band, x + band, color=SERIES[0], alpha=0.15, lw=0)
                ax.plot(x, x, color=AXIS, lw=1, zorder=1, label="injected shift")
            elif ideal == "minus_k":
                within = np.array([l for l in levels if l in WITHIN_SEARCH])
                ax.fill_between(within, -within - tol["offset_frames"], -within + tol["offset_frames"],
                                color=SERIES[0], alpha=0.15, lw=0)
                ax.plot(within, -within, color=AXIS, lw=1, zorder=1, label="-k")
            elif ideal == "k":
                ax.fill_between(x, x - tol["lag_frames"], x + tol["lag_frames"], color=SERIES[0], alpha=0.15, lw=0)
                ax.plot(x, x, color=AXIS, lw=1, zorder=1, label="k")
            if change == "delay":
                ax.axvspan(SYNC_CONFIG.VSHIFT, max(levels) + 1, color=BAND, lw=0, zorder=0)
                ax.text(SYNC_CONFIG.VSHIFT + 0.5, 0.97, f"beyond ±{SYNC_CONFIG.VSHIFT}", va="top", fontsize=6.5,
                        color=INK_2, transform=ax.get_xaxis_transform())
            for i, metric in enumerate(metrics):
                values = np.array([cell["values"][metric] for cell in cells], dtype=float)
                shown = np.where(np.isfinite(values), values, np.nan)
                ax.plot(x, shown, marker=_MARKERS[i], color=SERIES[i], label=LABELS[metric],
                        markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
            if change == "jpeg":
                ax.set_xticks(x, [f"{l:g}" for l in levels])
            ax.set_xlabel(f"{CHANGE_BY_KEY[change].unit}", fontsize=7)
            wording = {"move": "should move", "flat": "should stay flat"}.get(role, f"should stay {role}")
            ax.set_title(f"{CHANGE_BY_KEY[change].label}: {LABELS[main]} ({wording})", loc="left", fontsize=7.5)
            ax.legend(loc="best")
    fig.suptitle(f"{title}: each metric against each change's level. Grey band: the noise floor "
                 "around the unchanged clip; tinted band: the pass tolerance.", x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- heatmap

_BOUNDS = (1.0, 3.0, 10.0, 30.0, 100.0, 1000.0)


def _heat_colour(ratio: float) -> str:
    if not np.isfinite(ratio):
        return RAMP[-1]
    if ratio <= _BOUNDS[0]:
        return SURFACE
    for i, bound in enumerate(_BOUNDS[1:]):
        if ratio <= bound:
            return RAMP[i + 1]
    return RAMP[-1]


def _ratio_text(ratio: float) -> str:
    if not np.isfinite(ratio):
        return "inf"
    if ratio == 0:
        return "0"
    if ratio < 10:
        return f"{ratio:.1f}"
    return f"{ratio:.0f}"


def draw_cross_sensitivity(report, path: Path, metrics: Sequence[str], title: str) -> Path:
    plt = _style()
    from matplotlib.patches import Patch, Rectangle

    changes = _changes(report)
    fig, ax = plt.subplots(figsize=(0.62 * len(metrics) + 2.2, 0.5 * len(changes) + 1.9))
    ax.grid(False)
    for r, change in enumerate(changes):
        row = report["cross_sensitivity"][change.key]
        for c, metric in enumerate(metrics):
            cell = row[metric]
            ratio, role = cell["ratio"], cell["role"]
            if role == "flat":
                face, hatch, colour = _heat_colour(ratio), None, INK
                if ratio > 30 or not np.isfinite(ratio):
                    colour = SURFACE
            elif role == "move":
                face, hatch, colour = BAND, "////", INK_2
            else:
                face, hatch, colour = SURFACE, None, AXIS
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, edgecolor=SURFACE, lw=2, hatch=hatch))
            text = _ratio_text(ratio) if role != "free" else f"({_ratio_text(ratio)})"
            ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=6.5, color=colour)
    ax.set_xlim(0, len(metrics))
    ax.set_ylim(len(changes), 0)
    ax.set_xticks(np.arange(len(metrics)) + 0.5, [LABELS[m] for m in metrics], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(changes)) + 0.5, [c.label for c in changes])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    handles = [Patch(facecolor=SURFACE, edgecolor=AXIS, label="should stay flat, at or under the floor")]
    labels = ["1-3", "3-10", "10-30", "30-100", "100-1000", ">1000"]
    handles += [Patch(facecolor=RAMP[i + 1], label=f"should stay flat, {labels[i]} x the floor") for i in range(len(labels))]
    handles += [Patch(facecolor=BAND, hatch="////", edgecolor=INK_2, label="should move"),
                Patch(facecolor=SURFACE, edgecolor=AXIS, label="no expectation: (grey number in brackets)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.5)
    ax.set_title(f"{title}: largest movement over the levels / the metric's noise floor "
                 "(1 = at the floor)", loc="left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- contact sheets

_COLUMN_NAMES = ("closed", "half open", "wide open")
_FAN_INNER = tuple(range(60, MOUTH_CONFIG.MOUTH_END))
_MP_INNER = tuple(range(len(MEDIAPIPE_MOUTH_CONFIG.INNER_UPPER) + len(MEDIAPIPE_MOUTH_CONFIG.INNER_LOWER)))


def draw_contact_sheet(report, arrays: Dict[str, np.ndarray], change_key: str, path: Path) -> Path:
    plt = _style()
    change = CHANGE_BY_KEY[change_key]
    cells = _cells(report, change_key)
    (r0, _), (c0, _) = VALIDITY_CONFIG.CONTACT_ROWS, VALIDITY_CONFIG.CONTACT_COLUMNS
    height, width = arrays["contact/clean"].shape[1:3]
    fig, axes = plt.subplots(len(cells), 3, figsize=(3 * width / 72 + 0.9, len(cells) * height / 72 + 0.5))
    for r, cell in enumerate(cells):
        name = "clean" if cell["level"] == change.identity else cell["name"]
        crops = arrays[f"contact/{name}"]
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(crops[c], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(_COLUMN_NAMES[c], fontsize=7.5)
            if c == 0:
                ax.set_ylabel(f"{change.unit} {cell['level']:g}", fontsize=7.5, color=INK)
            if change_key == "warp" and c == 2:
                fan = arrays[f"contact/{name}/fan"][c][list(_FAN_INNER)]
                mp = arrays[f"contact/{name}/mp"][c][list(_MP_INNER)]
                ax.scatter(fan[:, 0] - c0, fan[:, 1] - r0, s=14, color=SERIES[0], edgecolors=SURFACE,
                           linewidths=0.8, label="FAN", zorder=3)
                ax.scatter(mp[:, 0] - c0, mp[:, 1] - r0, s=14, marker="s", color=SERIES[1], edgecolors=SURFACE,
                           linewidths=0.8, label="MediaPipe", zorder=3)
                if r == 0:
                    ax.legend(loc="lower right", fontsize=6, frameon=True, framealpha=0.8)
    fig.suptitle(f"EX-21: {change.label}", x=0.01, y=0.995, ha="left", va="top", fontsize=8.5)
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.2, rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=72)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- noise floor

# The offset is left out: it reads 0 in every resample
_ABSOLUTE = ("sync_c", "sync_d", "opening_mean", "mp_opening_mean")


def draw_noise_floor(report, arrays: Dict[str, np.ndarray], path: Path) -> Path:
    plt = _style()
    keys = list(arrays["keys"])
    full_n = report["noise_floor"]["full"]["frames"]
    head_n = report["noise_floor"]["head"]["frames"]
    absolute = list(_ABSOLUTE)
    paired = _judged(report)
    cols = 5
    rows = 1 + int(np.ceil(len(paired) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.0 * rows))
    for i, metric in enumerate(absolute):
        ax = axes[0, i]
        j = keys.index(metric)
        for s, (part, n) in enumerate((("full", full_n), ("head", head_n))):
            values = arrays[f"noise/{part}/clean"][:, j]
            ax.hist(values, bins=30, color=SERIES[s], histtype="step", linewidth=1.8, label=f"{n} frames", density=True)
        ax.set_title(f"{LABELS[metric]}: the clip's own reading", loc="left", fontsize=7.5)
        ax.set_yticks([])
        ax.legend()
    for i in range(len(absolute), cols):
        axes[0, i].axis("off")
    for i, metric in enumerate(paired):
        ax = axes[1 + i // cols, i % cols]
        for s, (part, n) in enumerate((("full", full_n), ("head", head_n))):
            floor = report["noise_floor"][part]["metrics"][metric]
            lo, hi = floor["delta_lo"], floor["delta_hi"]
            y = 1 - s
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y, y], color=SERIES[s], lw=2, solid_capstyle="round")
            if np.isfinite(floor["second_delta"]):
                ax.plot(floor["second_delta"], y, "o", color=SERIES[s], markeredgecolor=SURFACE, markeredgewidth=1)
            h = floor["half_width"]
            label = f"{n} frames: floor {h:.3g}" if np.isfinite(h) else f"{n} frames: floor inf"
            ax.text(0.02, 0.92 - 0.14 * s, label, transform=ax.transAxes, fontsize=6.5, color=INK_2, va="top")
        if not np.isfinite(report["noise_floor"]["full"]["metrics"][metric]["half_width"]):
            ax.text(0.5, 0.35, "infinite on the unchanged clip:\nno paired floor (only audio changes\nleave it exactly unchanged)",
                    transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_ylim(-1, 2.6)
        ax.set_yticks([])
        ax.set_title(f"{LABELS[metric]}: second capture - clip", loc="left", fontsize=7.5)
    for k in range(len(paired), (rows - 1) * cols):
        axes[1 + k // cols, k % cols].axis("off")
    fig.suptitle(f"{report['ticket']} noise floor. Top: bootstrap distributions of the unchanged clip's absolute readings. "
                 "Below: 95% paired interval of (second capture - clip) and its difference (dot), "
                 f"blue the full clip ({full_n} frames), orange the first {head_n}.",
                 x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def draw_all(report, arrays: Dict[str, np.ndarray], out_dir: Path) -> List[Path]:
    """Every figure, into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        draw_calibration(report, out_dir / "calibration.png"),
        draw_cross_sensitivity(report, out_dir / "cross_sensitivity.png", _judged(report, ""), "EX-21 cross-sensitivity"),
        draw_noise_floor(report, arrays, out_dir / "noise_floor.png"),
    ]
    if _judged(report, "shape"):
        written.append(draw_calibration(report, out_dir / "calibration_mouth.png", _MOUTH_PANELS,
                                        "EX-23 calibration of the mouth beyond its opening"))
    for family in ("shape", "motion", "appearance"):
        metrics = _judged(report, family)
        if metrics:
            written.append(draw_cross_sensitivity(report, out_dir / f"cross_sensitivity_{family}.png", metrics,
                                                  f"EX-23 cross-sensitivity, mouth {family}"))
    for change in _changes(report):
        if change.on_frames:
            written.append(draw_contact_sheet(report, arrays, change.key, out_dir / f"contact_{change.key}.png"))
    return written
