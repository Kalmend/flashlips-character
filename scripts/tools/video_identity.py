"""
Checks whose face each clean stretch of a video's screen (video_screen.py) shows. The screen
counts faces, so a guest speaking alone in one shot passes it as a clean stretch.

For every clean sample of a screen record, the sample's frame is read again, numbered as the
screen numbers it (video_screen.open_video), and InsightFace's recognition model embeds its
faces. The face whose box overlaps the box the screen recorded most (IoU) is the sample's
face; the cosine similarity of its L2-normalised embedding with a reference embedding is the
sample's similarity. A stretch's median similarity says whose stretch it is.

The reference is the L2-normalised mean of the embeddings of the largest face in every Nth
frame of a video of the speaker alone: for Obama, the AD-NeRF benchmark clip's training part.

identify_video writes, per video, <name>.identity.json: the reference's description, each
clean sample's frame, similarity and box IoU, and each clean stretch's sample count, median
and lowest similarity. write_identity_table gathers the records into identity.csv and
identity.json. tools/address_splits.py rejects every clean stretch whose median is below
MIN_SIMILARITY.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from flash_lips.scripts.tools.video_screen import CLEAN, FPS, ScreenSettings, open_video, write_json

# The InsightFace models the identity pass loads: the detector and the recognition model
FACE_TASKS = ("detection", "recognition")

MIN_SIMILARITY = 0.35
"""The lowest median cosine similarity, between a clean stretch's faces and the reference, at
which the stretch counts as the reference speaker's; a stretch whose median is below it is
rejected whole. ArcFace-style recognition models (buffalo_l's w600k_r50) usually read the same
person above 0.4-0.5 and different people below 0.2-0.3. The value is to be checked against
the screen's known other speakers: the Vice President's addresses (20160709_, 20160730_,
20161029_ and 20161119_VPOTUS_Weekly_Address_HD) and 041313_WeeklyAddress's guest."""

# One reference frame a second, as the screen samples
REFERENCE_EVERY = ScreenSettings().sample_step

# A video's identity record is <name> + IDENTITY_SUFFIX; the reference beside the records
IDENTITY_SUFFIX = ".identity.json"
REFERENCE_FILE = "reference.json"


@dataclass(frozen=True)
class Face:
    """A face an embedder found: its box (x1, y1, x2, y2) in frame pixels and its embedding."""
    box: Tuple[float, float, float, float]
    embedding: np.ndarray


class Embedder(Protocol):
    """Finds the faces of a BGR frame and embeds each; `model` names its recognition model."""
    model: str

    def __call__(self, bgr: np.ndarray) -> List[Face]:
        ...


@dataclass
class Reference:
    """The speaker's reference embedding: the L2-normalised mean of the embeddings of the
    largest face in every `every`-th frame of `source` that has a face (`frames`)."""
    source: str
    model: str
    every: int
    frames: List[int]
    frames_without_face: List[int]
    embedding: np.ndarray

    def describe(self) -> Dict[str, object]:
        """What an identity record says of its reference: all but the frame numbers and the
        embedding, which the reference's own file keeps."""
        return {"source": self.source, "model": self.model, "every": self.every, "frames": len(self.frames),
                "frames_without_face": len(self.frames_without_face)}


# --------------------------------------------------------------------------- faces

def normalised(vector) -> np.ndarray:
    """*vector* as a float64 vector of unit L2 norm.

    Raises:
        ValueError: its norm is zero or not finite.
    """
    v = np.asarray(vector, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"An embedding of norm {norm} cannot be normalised")
    return v / norm


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes; 0 when they do not overlap."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def matching_face(faces: Sequence[Face], box: Sequence[float]) -> Tuple[Face, float]:
    """The face whose box overlaps *box* most, and their IoU.

    Raises:
        ValueError: no face overlaps the box.
    """
    ious = [box_iou(face.box, box) for face in faces]
    if not ious or max(ious) <= 0.0:
        raise ValueError(f"none of the {len(faces)} faces found overlaps the box {list(box)} the screen recorded")
    best = int(np.argmax(ious))
    return faces[best], ious[best]


def largest_face(faces: Sequence[Face]) -> Face:
    """The tallest face, as video_screen.describe_faces picks the largest."""
    return max(faces, key=lambda face: face.box[3] - face.box[1])


def similarity(face: Face, reference: Reference) -> float:
    """Cosine similarity of the face's embedding with the reference's."""
    return float(normalised(face.embedding) @ reference.embedding)


class InsightFaceEmbedder:
    """InsightFace's detector and recognition model on whole BGR frames, through
    preprocessing's FaceExtractor (its provider choice and CUDA checks) with only those two
    models loaded: every face's box and normed embedding. `model` names the model pack and
    its recognition model, e.g. buffalo_l/w600k_r50."""

    def __init__(self):
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor

        self._extractor = FaceExtractor(allowed_modules=FACE_TASKS)
        recognition = self._extractor.face_analyzer.models.get("recognition")
        if recognition is None:
            raise RuntimeError(f"InsightFace's {self._extractor.model_name} pack loaded no recognition model")
        self.model = f"{self._extractor.model_name}/{Path(recognition.model_file).stem}"

    def __call__(self, bgr: np.ndarray) -> List[Face]:
        faces = []
        for face in self._extractor.face_analyzer.get(bgr):
            if face.normed_embedding is None:
                raise RuntimeError(f"InsightFace gave the face at {face.bbox[:4].tolist()} no embedding")
            faces.append(Face(tuple(float(v) for v in face.bbox[:4]), np.asarray(face.normed_embedding)))
        return faces


# --------------------------------------------------------------------------- the reference

def reference_embedding(video: Path, embedder: Embedder, every: int = REFERENCE_EVERY) -> Reference:
    """The Reference of *video*: its largest face in every `every`-th frame from frame 0.
    A frame without a face is listed in frames_without_face.

    Raises:
        ValueError: every < 1, or no such frame has a face.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    frames, without, embeddings = [], [], []
    with open_video(video) as (container, stream):
        for index, frame in enumerate(container.decode(stream)):
            if index % every:
                continue
            faces = embedder(frame.to_ndarray(format="bgr24"))
            if not faces:
                without.append(index)
                continue
            embeddings.append(normalised(largest_face(faces).embedding))
            frames.append(index)
    if not embeddings:
        raise ValueError(f"No face in any {every}th frame of {video}: it cannot give a reference")
    return Reference(str(video), embedder.model, every, frames, without, normalised(np.mean(embeddings, axis=0)))


def write_reference(path: Path, reference: Reference) -> None:
    """The reference as JSON: its description, its frame numbers and its embedding."""
    write_json(Path(path), {**reference.describe(), "frames": reference.frames,
                            "frames_without_face": reference.frames_without_face,
                            "embedding": reference.embedding.tolist()})


def read_reference(path: Path) -> Reference:
    """The reference write_reference wrote.

    Raises:
        FileNotFoundError: no such file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Reference not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return Reference(data["source"], data["model"], data["every"], data["frames"], data["frames_without_face"],
                     normalised(data["embedding"]))


# --------------------------------------------------------------------------- the record

def sample_faces(video: Path, frames: Sequence[int], embedder: Embedder, n_frames: int) -> Dict[int, List[Face]]:
    """The embedder's faces on each of *frames* of *video*, numbered as the screen numbers
    them (open_video). Every frame is decoded, to count them.

    Raises:
        ValueError: the video has other than n_frames frames (its screen record's count): the
            screen read another copy.
    """
    wanted = set(frames)
    faces: Dict[int, List[Face]] = {}
    count = 0
    with open_video(video) as (container, stream):
        for count, frame in enumerate(container.decode(stream), 1):
            if count - 1 in wanted:
                faces[count - 1] = embedder(frame.to_ndarray(format="bgr24"))
    if count != n_frames:
        raise ValueError(f"{video} has {count} frames, its screen record {n_frames}: the screen read another copy. "
                         "Screen this copy again (obama_dataset screen --fresh).")
    return faces


def stretch_similarities(stretches: Sequence[Tuple[int, int]],
                         samples: Sequence[Dict[str, float]]) -> List[Dict[str, object]]:
    """Each [start, end) stretch with its number of samples (those whose frame lies in it)
    and their median and lowest similarity.

    Raises:
        ValueError: a stretch holds no sample.
    """
    out = []
    for start, end in stretches:
        values = [s["similarity"] for s in samples if start <= s["frame"] < end]
        if not values:
            raise ValueError(f"The clean stretch [{start}, {end}) holds no clean sample")
        out.append({"start": start, "end": end, "samples": len(values), "median": round(float(np.median(values)), 4),
                    "min": round(float(min(values)), 4)})
    return out


def identity_record(screen: Dict[str, object], video: Path, embedder: Embedder,
                    reference: Reference) -> Dict[str, object]:
    """The identity record of a screen record (video_screen.screen_video) of *video*: each
    clean sample's similarity and its face's IoU with the recorded box, and each clean
    stretch's similarities (stretch_similarities).

    Raises:
        ValueError: the embedder's model is not the reference's; the video's frame count is
            not the record's; no face overlaps a clean sample's recorded box.
    """
    if embedder.model != reference.model:
        raise ValueError(f"The reference was embedded by {reference.model}, the faces would be by {embedder.model}")
    stretches = [(int(s["start"]), int(s["end"])) for s in screen["stretches"]]
    samples = [s for s in screen["samples"]
               if s["verdict"] == CLEAN and any(start <= s["frame"] < end for start, end in stretches)]
    faces = sample_faces(video, [s["frame"] for s in samples], embedder, screen["frames"])
    scores = []
    for sample in samples:
        try:
            face, iou = matching_face(faces[sample["frame"]], sample["box"])
        except ValueError as exc:
            raise ValueError(f"{screen['name']}, frame {sample['frame']}: {exc}") from exc
        scores.append({"frame": sample["frame"], "similarity": round(similarity(face, reference), 4),
                       "iou": round(iou, 3)})
    return {
        **{key: screen[key] for key in ("address_id", "date", "title") if key in screen},
        "name": screen["name"],
        "video": str(video),
        "frames": screen["frames"],
        "reference": reference.describe(),
        "samples": scores,
        "stretches": stretch_similarities(stretches, scores),
    }


def identity_path(out_dir: Path, name: str) -> Path:
    """Where a video's identity record is written."""
    return Path(out_dir) / f"{name}{IDENTITY_SUFFIX}"


def identify_video(name: str, video: Path, screen_path: Path, embedder: Embedder, reference: Reference,
                   out_dir: Path) -> Dict[str, object]:
    """Read the screen record of video *name*, write its identity record (identity_record)
    to identity_path(out_dir, name) and return it.

    Raises:
        FileNotFoundError: the screen record or the video does not exist.
        ValueError: the screen record is another video's, or identity_record's.
    """
    screen_path = Path(screen_path)
    if not screen_path.exists():
        raise FileNotFoundError(f"No screen record for {name}: {screen_path}. "
                                f"Run: python -m flash_lips.scripts.tools.obama_dataset screen --ids {name} ...")
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    if screen["name"] != name:
        raise ValueError(f"{screen_path} is the screen record of {screen['name']}, not of {name}")
    record = {"screen": str(screen_path), **identity_record(screen, Path(video), embedder, reference)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_json(identity_path(out_dir, name), record)
    return record


def read_identity(identity_dir: Path, name: str) -> Dict[str, object]:
    """The identity record of video *name* in identity_dir.

    Raises:
        FileNotFoundError: there is none.
        ValueError: the record is another video's.
    """
    path = identity_path(identity_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"No identity record for {name}: {path}. "
                                f"Run: python -m flash_lips.scripts.tools.obama_dataset identity --ids {name} ...")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["name"] != name:
        raise ValueError(f"{path} is the identity record of {record['name']}, not of {name}")
    return record


def low_stretches(record: Dict[str, object], min_similarity: float = MIN_SIMILARITY) -> List[Dict[str, object]]:
    """The stretches of an identity record whose median similarity is below min_similarity."""
    return [s for s in record["stretches"] if s["median"] < min_similarity]


# --------------------------------------------------------------------------- worker processes

# The embedder of a worker process (or thread), built by init_worker
_worker_embedder: Optional[InsightFaceEmbedder] = None


def init_worker() -> None:
    """An executor's initializer: build the worker's own InsightFaceEmbedder."""
    global _worker_embedder
    _worker_embedder = InsightFaceEmbedder()


def _embedder() -> InsightFaceEmbedder:
    if _worker_embedder is None:
        raise RuntimeError("This worker has no embedder: start its executor with initializer=init_worker")
    return _worker_embedder


def worker_reference(video: str, every: int) -> Reference:
    """reference_embedding with the worker's embedder."""
    return reference_embedding(Path(video), _embedder(), every)


def worker_identify(name: str, video: str, screen_path: str, reference: Reference, out_dir: str) -> Dict[str, object]:
    """identify_video with the worker's embedder."""
    return identify_video(name, Path(video), Path(screen_path), _embedder(), reference, Path(out_dir))


# --------------------------------------------------------------------------- the table

IDENTITY_TABLE_FIELDS = (
    "name", "address_id", "date", "title", "stretches", "clean_seconds", "lowest_median", "lowest_min",
    "stretches_below", "seconds_below", "min_similarity",
)


def _seconds(stretches: Sequence[Dict[str, object]]) -> float:
    return round(sum(s["end"] - s["start"] for s in stretches) / FPS, 2)


def identity_table_row(record: Dict[str, object], min_similarity: float = MIN_SIMILARITY) -> Dict[str, object]:
    """One row of the identity table: the video's clean stretches, their lowest median and
    lowest sample similarity, and those whose median is below min_similarity."""
    stretches = record["stretches"]
    below = low_stretches(record, min_similarity)
    return {
        "name": record["name"],
        "address_id": record.get("address_id"),
        "date": record.get("date"),
        "title": record.get("title"),
        "stretches": len(stretches),
        "clean_seconds": _seconds(stretches),
        "lowest_median": min((s["median"] for s in stretches), default=None),
        "lowest_min": min((s["min"] for s in stretches), default=None),
        "stretches_below": len(below),
        "seconds_below": _seconds(below),
        "min_similarity": min_similarity,
    }


def write_identity_table(records: Sequence[Dict[str, object]], out_dir: Path,
                         min_similarity: float = MIN_SIMILARITY) -> Tuple[Path, Path]:
    """identity.csv and identity.json in out_dir: one identity_table_row per record, the
    lowest median first (a video without a clean stretch last). Returns their paths."""
    rows = sorted((identity_table_row(r, min_similarity) for r in records),
                  key=lambda r: (r["lowest_median"] is None, r["lowest_median"] or 0.0, r["name"]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / "identity.csv", out_dir / "identity.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=IDENTITY_TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(json_path, rows)
    return csv_path, json_path
