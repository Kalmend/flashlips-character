"""
Merge prepared characters into one: the character that one preparation of all their videos,
in the given order, makes (CharacterDataPipeline.process_video, one video after another). The
videos of a large character can so be prepared in parallel, a run of them per GPU, each run
as its own character, and merged.

What is merged:
- frames/: renumbered, each input's frames after those of the inputs before it; moved
  (--move: renamed within the filesystem, which leaves the inputs without frames) or copied.
- every per-frame array of landmarks/ and audio/ (landmarks, confidences, transforms,
  keypoints, source indices, blendshapes, mel spectrograms, waveform, audio flags):
  concatenated. The source indices of each input are moved past the inputs before it, as
  the pipeline moves a new video's: an input's first video starts VIDEO_SOURCE_INDEX_GAP + 1
  after the previous input's largest index.
- blendshapes.npy: extraction (extract_blendshapes) gives a frame without a detected face the
  row of the last detected frame before it, and failed frames at the start of the character
  the row of the first detected one after them. An input's first frames, when they failed,
  were so filled from after them; in one extraction they would have the previous input's last
  row, and they take it. Its first frame failed only if its first two rows are equal; then its
  first frames are detected again (extract_blendshapes.first_detected) to tell which failed.
- metadata.json: each video's record, with its first_frame and source_index_offset
  rewritten; the character's frame count, its videos and their duration over all inputs;
  created_at the earliest input's.

What is not merged, because it is made over the whole character and is made again on the
merged one: the Stage 1 splits and the reference pool (stage1/), the Stage 2 sequences and
splits (stage2/), the latents and the editor-mask files (latents/). For the addresses:
    python -m flash_lips.scripts.tools.address_splits split --name <name> ...
    python -m flash_lips.scripts.preprocessing.prepare_character --name <name> --stage2-splits-only

Every setting the inputs' metadata.json records (target_fps, the crop, the face alignment,
the mel bins, any key not about the character's own frames, videos and splits) must be
equal across them, their per-frame arrays of the same files, dtypes and shapes, and no video
(by path or by file name) in two of them. prepare_character takes its videos in sorted order:
inputs that are runs of that order, given in it, make the character one prepare_character
run over all the videos makes.

The merge is written to <name>.merging/ beside the target, its plan (merge.json) first and
metadata.json last, and renamed to <name> when complete: a character named <name> is whole.
A merge that stops (an error, a killed process) resumes when run again with the same
arguments: the arrays written and the frames moved or copied stay.

Usage:
    python -m flash_lips.scripts.preprocessing.merge_characters --name obama_addr306_stable_a \\
        --inputs obama_addr306_stable_a_q1 obama_addr306_stable_a_q2 obama_addr306_stable_a_q3 \\
        obama_addr306_stable_a_q4 --move
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.character_metadata import character_frame_rate, source_videos
from ..data.config import CONFIG, FILES

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

# The keys of metadata.json about the character's own frames, videos and splits: merged or
# rewritten. Every other key is a setting, equal in every input
CHARACTER_KEYS = (
    "character_name", "created_at", "updated_at", "n_frames", "n_reference_frames", "video_sources",
    "total_duration_seconds", "processing_stats", "train_frames", "val_frames", "test_frames",
)
# The directories of per-frame data: every .npy in them holds one row per frame
FRAME_DATA_DIRS = (FILES.LANDMARKS_DIR, FILES.AUDIO_DIR)
# Made over the whole character: made again on the merged one
NOT_MERGED = (FILES.STAGE1_DIR, FILES.STAGE2_DIR, FILES.LATENTS_DIR)
STAGING_SUFFIX = ".merging"
PLAN_VERSION = 1
# The rows of an array copied at a time
_CHUNK_BYTES = 64 * 1024 ** 2
_PROGRESS_FRAMES = 100_000
_SOURCE_INDICES = f"{FILES.LANDMARKS_DIR}/{FILES.SOURCE_INDICES_FILE}"
_BLENDSHAPES = f"{FILES.LANDMARKS_DIR}/{FILES.BLENDSHAPES_FILE}"
_BLENDSHAPE_NAMES = f"{FILES.LANDMARKS_DIR}/{FILES.BLENDSHAPE_NAMES_FILE}"


def staging_dir(output: Path) -> Path:
    """Where the merge into output is written until it is complete."""
    output = Path(output)
    return output.with_name(output.name + STAGING_SUFFIX)


def _read_metadata(character_dir: Path) -> dict:
    path = Path(character_dir) / FILES.METADATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: {character_dir} is not a prepared character")
    return json.loads(path.read_text(encoding="utf-8"))


def _file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_header(path: Path) -> Tuple[Tuple[int, ...], np.dtype]:
    """(shape, dtype) of an .npy file, read from its header."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran_order, dtype = read(f)
    if fortran_order:
        raise ValueError(f"{path} holds an array in Fortran order: not one row per frame")
    return tuple(shape), dtype


def _frame_names(frames_dir: Path) -> List[str]:
    return [name for name in os.listdir(frames_dir) if name.endswith(".png")] if frames_dir.exists() else []


def per_frame_files(character_dir: Path) -> List[str]:
    """The per-frame arrays of a prepared character, as paths relative to it ("landmarks/
    landmarks.npy", ...): every .npy of landmarks/ and audio/.

    Raises:
        ValueError: those directories hold a file the merge does not know how to merge.
    """
    character_dir = Path(character_dir)
    arrays = []
    for directory in FRAME_DATA_DIRS:
        path = character_dir / directory
        if not path.exists():
            continue
        for entry in sorted(path.iterdir()):
            relative = f"{directory}/{entry.name}"
            if entry.suffix == ".npy" and entry.is_file():
                arrays.append(relative)
            elif relative != _BLENDSHAPE_NAMES:
                raise ValueError(
                    f"{entry} is not a per-frame array (.npy): the merge does not know how to merge it. "
                    "Move it out of the character first"
                )
    return arrays


def merged_metadata(
    metadatas: Sequence[dict], name: str, first_frames: Sequence[int], shifts: Sequence[int], now: str,
) -> dict:
    """The metadata.json of the merged character: the first input's, with the character's
    name, its videos (each input's records in order, first_frame moved by the input's first
    frame and source_index_offset by its shift), its frame count and duration over all of
    them, created_at the earliest input's, updated_at now, and no splits or reference pool
    (made again on the merged character)."""
    stats = {}
    for metadata, first_frame, shift in zip(metadatas, first_frames, shifts):
        for path, record in metadata["processing_stats"].items():
            stats[path] = {
                **record,
                "first_frame": int(record.get("first_frame", 0)) + int(first_frame),
                "source_index_offset": int(record.get("source_index_offset", 0)) + int(shift),
            }
    merged = dict(metadatas[0])
    created = [m["created_at"] for m in metadatas if m.get("created_at")]
    merged.update(
        character_name=name,
        created_at=min(created) if created else now,
        updated_at=now,
        n_frames=sum(int(m["n_frames"]) for m in metadatas),
        video_sources=list(dict.fromkeys(path for m in metadatas for path in m.get("video_sources", []))),
        processing_stats=stats,
        # Summed as CharacterDataPipeline.save_metadata sums them, in the videos' order
        total_duration_seconds=sum(s.get("video_duration_seconds", 0.0) for s in stats.values()),
    )
    for key in ("n_reference_frames", "train_frames", "val_frames", "test_frames"):
        if key in merged:
            merged[key] = 0
    return merged


def _settings_differences(inputs: Sequence[Path], metadatas: Sequence[dict]) -> List[str]:
    missing = object()
    keys = sorted(set().union(*(m.keys() for m in metadatas)) - set(CHARACTER_KEYS))
    differences = []
    for key in keys:
        values = [m.get(key, missing) for m in metadatas]
        if any(v != values[0] for v in values[1:]):
            shown = ", ".join(f"{d.name}: {'(none)' if v is missing else json.dumps(v)}" for d, v in zip(inputs, values))
            differences.append(f"{key} ({shown})")
    return differences


def plan_merge(inputs: Sequence[Path], output: Path, move: bool) -> dict:
    """Check that the inputs can be merged into output, and return the merge's plan: each
    input's frame count, first frame and source-index shift, and the per-frame arrays.

    Raises:
        ValueError: fewer than two inputs, or one given twice or the output; settings that
            differ; a video in two inputs; an input without frames, or whose frames, arrays,
            source indices and metadata.json disagree, or that is not a fresh preparation
            (its first video's source_index_offset is not 0); per-frame arrays of other
            files, dtypes or shapes; --move across filesystems.
        FileNotFoundError: an input or its metadata.json is missing.
    """
    inputs = [Path(p).resolve() for p in inputs]
    output = Path(output).resolve()
    if len(inputs) < 2:
        raise ValueError(f"Merge at least two characters, got {len(inputs)}")
    if len(set(inputs)) < len(inputs):
        raise ValueError(f"An input is given twice: {[d.name for d in inputs]}")
    if output in inputs:
        raise ValueError(f"The merged character {output} is one of the inputs")
    for directory in inputs:
        if not directory.is_dir():
            raise FileNotFoundError(f"{directory} is not a prepared character")
    metadatas = [_read_metadata(d) for d in inputs]

    differences = _settings_differences(inputs, metadatas)
    if differences:
        raise ValueError(
            "The inputs were not prepared alike, so their frames cannot be one character's: "
            + "; ".join(differences)
        )
    for directory in inputs:
        character_frame_rate(directory)  # every video kept at the character's rate

    seen_paths: Dict[str, str] = {}
    seen_names: Dict[str, str] = {}
    counts = []
    for directory, metadata in zip(inputs, metadatas):
        videos = source_videos(directory)
        for video in videos:
            for seen, key in ((seen_paths, video.path), (seen_names, video.name)):
                if key in seen:
                    raise ValueError(f"The video {key} is in both {seen[key]} and {directory.name}: a video is prepared once")
                seen[key] = directory.name
        n_frames = sum(v.n_frames for v in videos)
        if n_frames == 0:
            raise ValueError(f"{directory.name} has no frames")
        if int(metadata.get("n_frames", -1)) != n_frames:
            raise ValueError(f"{directory / FILES.METADATA_FILE} records n_frames {metadata.get('n_frames')}, "
                             f"its videos {n_frames}")
        if videos[0].source_index_offset != 0:
            raise ValueError(
                f"{directory.name}'s first video has source_index_offset {videos[0].source_index_offset}, not 0: "
                "it is not a character prepared from empty, and its source indices cannot be moved as the pipeline's"
            )
        counts.append(n_frames)

    arrays = per_frame_files(inputs[0])
    if _SOURCE_INDICES not in arrays:
        raise ValueError(f"{inputs[0].name} has no {_SOURCE_INDICES}")
    layout = {}
    for directory, n_frames in zip(inputs, counts):
        theirs = per_frame_files(directory)
        if theirs != arrays:
            raise ValueError(
                f"{directory.name} has the per-frame arrays {theirs}, {inputs[0].name} {arrays}: "
                "prepare them alike (extract_blendshapes on every input, or on none)"
            )
        for relative in arrays:
            shape, dtype = _array_header(directory / relative)
            if shape[0] != n_frames:
                raise ValueError(f"{directory / relative} has {shape[0]} rows, the character {n_frames} frames")
            expected = layout.setdefault(relative, (shape[1:], dtype))
            if (shape[1:], dtype) != expected:
                raise ValueError(
                    f"{directory / relative} holds {dtype} rows of shape {shape[1:]}, {inputs[0].name}'s "
                    f"{expected[1]} rows of shape {expected[0]}"
                )
    if _BLENDSHAPES in arrays:
        names = [(d / _BLENDSHAPE_NAMES).read_text() if (d / _BLENDSHAPE_NAMES).exists() else None for d in inputs]
        if names[0] is None or any(n is None or json.loads(n) != json.loads(names[0]) for n in names):
            raise ValueError(f"The inputs' {_BLENDSHAPE_NAMES} are missing or differ: their blendshapes' columns differ")

    shifts, first_frames = [], []
    first, largest = 0, None
    for directory, metadata, n_frames in zip(inputs, metadatas, counts):
        indices = np.load(directory / _SOURCE_INDICES, mmap_mode="r")
        for video in source_videos(directory):
            own = np.asarray(indices[video.first_frame:video.first_frame + video.n_frames])
            if len(own) and (own.min() < video.source_index_offset):
                raise ValueError(f"{directory.name}: the source indices of {video.name} start below its source_index_offset")
        # The pipeline's offset of a video: the largest index so far + 1 + the gap, 0 for the first
        shift = 0 if largest is None else largest + 1 + CONFIG.VIDEO_SOURCE_INDEX_GAP
        largest = int(np.max(indices)) + shift
        shifts.append(shift)
        first_frames.append(first)
        first += n_frames
        names = set(_frame_names(directory / FILES.FRAMES_DIR))
        expected = {FILES.FRAME_PATTERN.format(i) for i in range(n_frames)}
        if names != expected:
            raise ValueError(
                f"{directory / FILES.FRAMES_DIR} holds {len(names)} frame files, not exactly "
                f"{FILES.FRAME_PATTERN.format(0)}..{FILES.FRAME_PATTERN.format(n_frames - 1)}"
            )
    if move:
        target_device = os.stat(output.parent).st_dev
        for directory in inputs:
            if os.stat(directory / FILES.FRAMES_DIR).st_dev != target_device:
                raise ValueError(
                    f"{directory.name}'s frames are on another filesystem than {output.parent}: --move renames "
                    "them, which needs one filesystem. Merge without --move (copies them) or move the inputs first"
                )

    return {
        "version": PLAN_VERSION,
        "name": output.name,
        "move": bool(move),
        "inputs": [
            {
                "path": str(directory),
                "metadata_sha256": _file_digest(directory / FILES.METADATA_FILE),
                "n_frames": n_frames,
                "first_frame": first_frame,
                "source_index_shift": shift,
            }
            for directory, n_frames, first_frame, shift in zip(inputs, counts, first_frames, shifts)
        ],
        "arrays": {relative: {"dtype": str(dtype), "row_shape": list(tail)} for relative, (tail, dtype) in layout.items()},
        "started_at": datetime.now().isoformat(),
        "completed_at": None,
    }


def _write_json(path: Path, value: dict) -> None:
    """Write a JSON file whole or not at all."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _leading_run(rows: np.ndarray) -> int:
    """How many rows from the first are equal to the first."""
    first, run = np.asarray(rows[0]), 1
    while run < len(rows):
        block = np.asarray(rows[run:run + 1024])
        same = np.all(block.reshape(len(block), -1) == first.reshape(1, -1), axis=1)
        if not same.all():
            return run + int(np.argmin(same))
        run += len(block)
    return run


def _join_blendshape_fills(
    rows: np.ndarray, first_frames: Sequence[int], counts: Sequence[int], frame_path: Callable[[int, int], Path],
) -> List[str]:
    """Give the failed frames at the start of each input after the first the previous
    input's last row, as one extraction over the merged character fills them (the module's
    docstring); returns what was changed.

    Raises:
        RuntimeError: MediaPipe finds no face in an input's leading frames whose rows are
            equal, though extraction filled them from a detected frame.
    """
    from .extract_blendshapes import first_detected

    changes = []
    for k in range(1, len(counts)):
        start, n = first_frames[k], counts[k]
        part = rows[start:start + n]
        run = _leading_run(part)
        if run == 1 and n > 1:
            continue  # the first frame was detected: a filled one equals the row after it
        detected = first_detected([frame_path(k, i) for i in range(run)])
        if detected is None:
            raise RuntimeError(
                f"MediaPipe finds no face in the first {run} frames of input {k}, whose blendshapes are equal: "
                "extraction filled them from a detected frame. Were the inputs' blendshapes extracted with "
                "another model? Extract them again (extract_blendshapes --overwrite) on every input"
            )
        if detected:
            rows[start:start + detected] = rows[start - 1]
            changes.append(f"input {k}: its first {detected} frame(s) had no face; they take the previous input's last row")
    return changes


def _write_array(
    relative: str, inputs: Sequence[Path], plan: dict, staging: Path, frame_path: Callable[[int, int], Path],
) -> List[str]:
    """Write one merged per-frame array to staging, unless it is there already; returns the
    blendshape changes (_join_blendshape_fills)."""
    final = staging / relative
    if final.exists():
        return []
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.stem + ".partial.npy")
    spec = plan["arrays"][relative]
    dtype, tail = np.dtype(spec["dtype"]), tuple(spec["row_shape"])
    total = sum(entry["n_frames"] for entry in plan["inputs"])
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=(total, *tail))
    row_bytes = max(1, int(np.prod(tail, dtype=np.int64)) * dtype.itemsize)
    step = max(1, _CHUNK_BYTES // row_bytes)
    # A merge that stops leaves the .partial file, which is never read as the array: the
    # next run writes it again from the start
    changes = []
    for directory, entry in zip(inputs, plan["inputs"]):
        part = np.load(directory / relative, mmap_mode="r")
        for a in range(0, len(part), step):
            block = np.asarray(part[a:a + step])
            if relative == _SOURCE_INDICES:
                shifted = block.astype(np.int64) + entry["source_index_shift"]
                if len(shifted) and shifted.max() > np.iinfo(dtype).max:
                    raise ValueError(f"The merged source indices exceed {dtype}")
                block = shifted.astype(dtype)
            out[entry["first_frame"] + a:entry["first_frame"] + a + len(block)] = block
        del part
    if relative == _BLENDSHAPES:
        changes = _join_blendshape_fills(
            out, [e["first_frame"] for e in plan["inputs"]], [e["n_frames"] for e in plan["inputs"]], frame_path)
    out.flush()
    del out
    os.replace(partial, final)
    return changes


def _transfer_frames(inputs: Sequence[Path], plan: dict, staging: Path, log: Callable[[str], None]) -> None:
    """Move or copy each input's frames into staging under their merged numbers; the frames
    already there stay. A copy is written to <frame>.partial and renamed, so a frame file
    under its merged name is whole.

    Raises:
        FileNotFoundError: a frame is neither in its input nor in staging.
        RuntimeError: a frame is in both (a move: an input changed since the merge started).
    """
    frames_dir = staging / FILES.FRAMES_DIR
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stray in frames_dir.glob("*.partial"):
        stray.unlink()
    present = set(_frame_names(frames_dir))
    move = plan["move"]
    for directory, entry in zip(inputs, plan["inputs"]):
        source = directory / FILES.FRAMES_DIR
        remaining = set(_frame_names(source))
        start, n = entry["first_frame"], entry["n_frames"]
        done = 0
        for i in range(n):
            name, merged_name = FILES.FRAME_PATTERN.format(i), FILES.FRAME_PATTERN.format(start + i)
            there, here = merged_name in present, name in remaining
            if move and there and here:
                raise RuntimeError(
                    f"Frame {name} of {directory.name} is both in it and merged as {merged_name}: "
                    "has the input changed since the merge started?"
                )
            if there:
                continue
            if not here:
                raise FileNotFoundError(f"Frame {name} of {directory.name} is neither in {source} nor in {frames_dir}")
            if move:
                os.replace(source / name, frames_dir / merged_name)
            else:
                partial = frames_dir / (merged_name + ".partial")
                shutil.copyfile(source / name, partial)
                os.replace(partial, frames_dir / merged_name)
            done += 1
            if done % _PROGRESS_FRAMES == 0:
                log(f"  {directory.name}: {done} frames {'moved' if move else 'copied'}")
        log(f"{directory.name}: {n} frames as {FILES.FRAME_PATTERN.format(start)}..{FILES.FRAME_PATTERN.format(start + n - 1)} "
            f"({done} {'moved' if move else 'copied'} now)")


def _rename_directory(source: Path, target: Path, attempts: int = 60, wait_seconds: float = 0.5) -> None:
    """Rename a directory. Windows refuses while another process (a virus scanner reading
    the new frames) holds a file in it open: the rename is tried again for up to
    attempts * wait_seconds."""
    for attempt in range(attempts):
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(wait_seconds)


def _resume_plan(staging: Path, inputs: Sequence[Path], move: bool) -> Optional[dict]:
    """The plan of a merge into staging that stopped, checked against the arguments and the
    inputs; None when staging holds no merge.

    Raises:
        ValueError: staging holds files but no plan, or a plan of other inputs, of the other
            mode, or of inputs whose metadata.json changed since.
    """
    plan_file = staging / FILES.MERGE_RECORD_FILE
    if not staging.exists():
        return None
    if not plan_file.exists():
        leftovers = [p.name for p in staging.iterdir() if p.name != plan_file.name + ".tmp"]
        if leftovers:
            raise ValueError(f"{staging} holds files but no {plan_file.name}: delete it and merge again")
        return None
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    given = [str(Path(p).resolve()) for p in inputs]
    planned = [entry["path"] for entry in plan["inputs"]]
    if given != planned or plan["move"] != bool(move):
        raise ValueError(
            f"{staging} holds a merge of {planned} ({'--move' if plan['move'] else 'copied'}); this one is of {given} "
            f"({'--move' if move else 'copied'}). Run that merge again to finish it, or delete {staging}"
            + (" (its inputs' frames are partly moved into it)" if plan["move"] else "")
        )
    for directory, entry in zip(inputs, plan["inputs"]):
        if _file_digest(Path(directory) / FILES.METADATA_FILE) != entry["metadata_sha256"]:
            raise ValueError(f"{directory}'s {FILES.METADATA_FILE} changed since the merge into {staging} started")
    return plan


def merge_characters(
    inputs: Sequence[Path], output: Path, move: bool = False, log: Callable[[str], None] = logger.info,
) -> Path:
    """Merge the prepared characters `inputs`, in their order, into the character `output`
    (the module's docstring), resuming a merge into it that stopped.

    Returns:
        output.

    Raises:
        FileExistsError: output exists.
        ValueError, FileNotFoundError: as plan_merge; a stopped merge of other arguments
            (_resume_plan).
        RuntimeError: as _join_blendshape_fills and _transfer_frames.
    """
    output = Path(output).resolve()
    inputs = [Path(p).resolve() for p in inputs]
    if output.exists():
        raise FileExistsError(f"{output} exists: merge into another name, or delete it first")
    staging = staging_dir(output)
    plan = _resume_plan(staging, inputs, move)
    if plan is None:
        plan = plan_merge(inputs, output, move)
        staging.mkdir(exist_ok=True)
        _write_json(staging / FILES.MERGE_RECORD_FILE, plan)
        log(f"Merging {len(inputs)} characters ({sum(e['n_frames'] for e in plan['inputs'])} frames) into {staging}")
    else:
        log(f"Resuming the merge in {staging}")

    sources = [Path(e["path"]) for e in plan["inputs"]]
    metadatas = [_read_metadata(d) for d in sources]
    order = [Path(p.replace("\\", "/")) for m in metadatas for p in m["processing_stats"]]
    if order != sorted(order):
        log("Note: the videos are not in sorted order; prepare_character over all of them would take them sorted")

    def frame_path(k: int, i: int) -> Path:
        own = sources[k] / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(i)
        merged = staging / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(plan["inputs"][k]["first_frame"] + i)
        return own if own.exists() else merged

    for relative in plan["arrays"]:
        for change in _write_array(relative, sources, plan, staging, frame_path):
            log(f"{relative}: {change}")
    if (sources[0] / _BLENDSHAPE_NAMES).exists():
        shutil.copyfile(sources[0] / _BLENDSHAPE_NAMES, staging / _BLENDSHAPE_NAMES)
    _transfer_frames(sources, plan, staging, log)

    total = sum(e["n_frames"] for e in plan["inputs"])
    on_disk = len(_frame_names(staging / FILES.FRAMES_DIR))
    if on_disk != total:
        raise RuntimeError(f"{staging / FILES.FRAMES_DIR} holds {on_disk} frames, the merge {total}")
    metadata = merged_metadata(
        metadatas, output.name, [e["first_frame"] for e in plan["inputs"]],
        [e["source_index_shift"] for e in plan["inputs"]], datetime.now().isoformat(),
    )
    for directory in (FILES.STAGE1_DIR, f"{FILES.STAGE1_DIR}/{FILES.REFERENCE_DIR}", f"{FILES.STAGE1_DIR}/{FILES.SPLITS_DIR}"):
        (staging / directory).mkdir(parents=True, exist_ok=True)
    _write_json(staging / FILES.METADATA_FILE, metadata)
    if sum(v.n_frames for v in source_videos(staging)) != total:
        raise RuntimeError(f"{staging / FILES.METADATA_FILE} does not record the merge's {total} frames")
    plan["completed_at"] = datetime.now().isoformat()
    _write_json(staging / FILES.MERGE_RECORD_FILE, plan)
    if output.exists():
        raise FileExistsError(f"{output} appeared during the merge: the merge stays in {staging}")
    _rename_directory(staging, output)

    log(f"Merged {len(sources)} characters into {output}: {total} frames of {len(metadata['processing_stats'])} videos")
    not_merged = sorted({entry.name for d in sources for entry in d.iterdir()} -
                        {FILES.FRAMES_DIR, *FRAME_DATA_DIRS, FILES.METADATA_FILE})
    if not_merged:
        log(f"Not merged (made over the whole character): {', '.join(not_merged)}")
    if move:
        log(f"The inputs' frames were moved: {', '.join(d.name for d in sources)} have none left; delete them")
    name = output.name
    root = output.parent
    log("Next, on the merged character: the Stage 1 splits and each video's reference pool "
        f"(python -m flash_lips.scripts.tools.address_splits split --name {name} --data-root {root} ...), "
        f"the Stage 2 splits (python -m flash_lips.scripts.preprocessing.prepare_character --name {name} "
        f"--output-dir {root} --stage2-splits-only), and the editor mask and latents "
        "(borrow_editor_mask, then precompute_latents or training.latent_cache)"
        + ("" if _BLENDSHAPES in plan["arrays"] else
           f"; first the blendshapes (python -m flash_lips.scripts.preprocessing.extract_blendshapes "
           f"--name {name} --data-root {root})"))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="The merged character (data/characters/<name>), which must not exist")
    parser.add_argument("--inputs", required=True, nargs="+",
                        help="The prepared characters to merge, in the order of their videos")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data/characters",
                        help="Root directory of the inputs and of the merged character")
    parser.add_argument("--move", action="store_true",
                        help="Move the frames (rename within the filesystem) instead of copying them: the inputs are "
                             "left without frames")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    merge_characters([args.data_root / name for name in args.inputs], args.data_root / args.name, args.move, log=print)


if __name__ == "__main__":
    main()
