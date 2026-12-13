"""
Face extraction and alignment module for character-specific lip-sync.

Provides face detection, alignment, and landmark extraction using InsightFace.

Each crop is cut with a similarity transform (scale, rotation, translation) fitted on the
points the extractor's alignment names (data/config.py, FACE_ALIGNMENTS): InsightFace's
five detector points (the default), or the 106-point landmarks that do not move with the
mouth.

Usage:
    from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor

    extractor = FaceExtractor(target_size=256)
    face_crop, landmarks, transform = extractor.extract(frame)
    extractor = FaceExtractor(target_size=256, alignment="stable_points")
"""

import logging
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, List

import cv2
import numpy as np

from ..data.config import CONFIG, FACE_ALIGNMENT_STABLE_POINTS, FACE_ALIGNMENTS
from ..data.crop import CANONICAL_LANDMARKS_5_NORMALIZED, Crop, Placement
from ..utils.geometry import similarity_matrix

logger = logging.getLogger(__name__)

# The InsightFace task that gives the 106-point landmarks (FaceAnalysis's module name)
LANDMARK_106_MODULE = "landmark_2d_106"


@dataclass
class FaceExtractionResult:
    """Result of face extraction from a single frame."""
    face_crop: Optional[np.ndarray]  # Aligned face image (H, W, 3)
    landmarks: Optional[np.ndarray]  # 106-point landmarks in crop coords (106, 2)
    transform: Optional[np.ndarray]  # Affine transform matrix (2, 3)
    bbox: Optional[np.ndarray]  # Original bounding box [x1, y1, x2, y2]
    confidence: float  # Detection confidence
    success: bool  # Whether extraction succeeded
    keypoints: Optional[np.ndarray] = None  # The detector's 5 points the transform is fitted on, in frame pixels (5, 2)


CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"


def _cuda_provider_error(detail: str) -> RuntimeError:
    import onnxruntime as ort

    return RuntimeError(
        f"A CUDA GPU is visible, but {detail} (onnxruntime {ort.__version__}, providers "
        f"{ort.get_available_providers()}). InsightFace would run on the CPU, several times "
        "slower. onnxruntime-gpu must be the version requirements.txt pins (a build for "
        "torch's CUDA 12), and the CPU package onnxruntime, which insightface pulls in, must "
        "not overwrite its files. Fix the venv: pip uninstall -y onnxruntime, then pip install "
        "--force-reinstall --no-deps onnxruntime-gpu==<the pinned version> (uv: uv pip "
        "uninstall onnxruntime; uv pip install --reinstall --no-deps onnxruntime-gpu==<version>). "
        "To run on the CPU on purpose, hide the GPU: CUDA_VISIBLE_DEVICES=\"\"."
    )


def onnx_providers() -> List[str]:
    """ONNX Runtime providers for InsightFace: CUDA when this process sees a CUDA GPU.

    torch is imported first: it loads the CUDA 12 runtime, cuBLAS and cuDNN from its own
    wheels, and onnxruntime-gpu's CUDA provider uses those already loaded libraries.

    Raises:
        RuntimeError: a CUDA GPU is visible but onnxruntime has no CUDA provider.
    """
    import torch
    import onnxruntime as ort

    if not torch.cuda.is_available():
        return [CPU_PROVIDER]
    if CUDA_PROVIDER not in ort.get_available_providers():
        raise _cuda_provider_error("this onnxruntime has no CUDA provider")
    return [CUDA_PROVIDER, CPU_PROVIDER]


class FaceExtractor:
    """Face detection and alignment using InsightFace.
    
    Extracts aligned face crops suitable for lip-sync training.
    Uses InsightFace's buffalo_l model for best accuracy/speed tradeoff.
    """
    
    def __init__(
        self,
        target_size: int = CONFIG.DEFAULT_FACE_SIZE,
        det_size: Tuple[int, int] = CONFIG.DEFAULT_DET_SIZE,
        model_name: str = CONFIG.DEFAULT_FACE_MODEL,
        providers: Optional[List[str]] = None,
        allowed_modules: Optional[Sequence[str]] = None,
        alignment: str = CONFIG.DEFAULT_FACE_ALIGNMENT,
        placement: Placement = Placement(),
    ):
        """
        Initialize face extractor.

        Args:
            target_size: Output face crop size (square)
            det_size: Detection input size for InsightFace
            model_name: InsightFace model name (buffalo_l recommended)
            providers: ONNX runtime providers; None picks them with onnx_providers()
                (CUDA when a CUDA GPU is visible). The analyzer loads on first use and
                raises RuntimeError when CUDA is requested but a model gets only the CPU.
            allowed_modules: the InsightFace tasks to load (FaceAnalysis's
                allowed_modules), None for all of the model's. extract needs "detection"
                and "landmark_2d_106"; "landmark_3d_68" gives each face its head pose.
            alignment: what each crop's transform is fitted on, one of FACE_ALIGNMENTS
                (fit_transform).
            placement: the scale and offset applied to the alignment's template
                (data/crop.py); the default leaves it as it is. The crop it makes is
                self.crop.

        Raises:
            ValueError: an unknown alignment, or the stable_points alignment without the
                106-point landmarks among allowed_modules.
        """
        if alignment not in FACE_ALIGNMENTS:
            raise ValueError(f"Unknown face alignment {alignment!r}: one of {', '.join(FACE_ALIGNMENTS)}")
        if (alignment == FACE_ALIGNMENT_STABLE_POINTS and allowed_modules is not None
                and LANDMARK_106_MODULE not in allowed_modules):
            raise ValueError(
                f"The {alignment} alignment is fitted on the 106-point landmarks: allowed_modules "
                f"{list(allowed_modules)} must include {LANDMARK_106_MODULE!r}"
            )
        self.target_size = target_size
        self.det_size = det_size
        self.model_name = model_name
        self.alignment = alignment

        self.crop = Crop.placed(alignment, target_size, placement)

        # The placed templates in the crop's pixels
        self.canonical_landmarks = placement.apply(CANONICAL_LANDMARKS_5_NORMALIZED) * target_size
        self.stable_landmarks = placement.apply(
            np.asarray(CONFIG.STABLE_LANDMARKS_NORMALIZED, dtype=np.float64)) * target_size

        # Initialize face analyzer (lazy load to avoid import overhead)
        self._face_analyzer = None
        self._providers = providers
        self._allowed_modules = None if allowed_modules is None else list(allowed_modules)
        
        logger.info(f"FaceExtractor initialized: target_size={target_size}, model={model_name}, "
                    f"alignment={alignment}, placement {placement.describe()}")
    
    def _init_face_analyzer(self):
        """Lazy initialization of InsightFace analyzer."""
        if self._face_analyzer is not None:
            return

        providers = self._providers if self._providers is not None else onnx_providers()
        from insightface.app import FaceAnalysis

        analyzer = FaceAnalysis(name=self.model_name, providers=providers, allowed_modules=self._allowed_modules)
        analyzer.prepare(ctx_id=0, det_size=self.det_size)

        # onnxruntime falls back to the CPU, with only a log line, when the CUDA provider
        # cannot load its libraries; each session reports what it really got.
        if CUDA_PROVIDER in providers:
            on_cpu = sorted(
                name for name, model in analyzer.models.items()
                if CUDA_PROVIDER not in model.session.get_providers()
            )
            if on_cpu:
                raise _cuda_provider_error(
                    f"InsightFace's models {on_cpu} could not load the CUDA provider"
                )

        self._face_analyzer = analyzer
        logger.info(f"InsightFace analyzer loaded with providers: {providers}")
    
    @property
    def face_analyzer(self):
        """Get face analyzer (lazy load)."""
        self._init_face_analyzer()
        return self._face_analyzer
    
    def extract(
        self,
        frame: np.ndarray,
        select_largest: bool = True,
        min_confidence: float = CONFIG.MIN_FACE_CONFIDENCE,
    ) -> FaceExtractionResult:
        """
        Extract and align face from a frame.
        
        Args:
            frame: Input image (H, W, 3) in BGR format
            select_largest: If multiple faces, select the largest
            min_confidence: Minimum detection confidence to accept (default from config)
            
        Returns:
            FaceExtractionResult with face crop, landmarks, and transform
        """
        if frame is None or frame.size == 0:
            return FaceExtractionResult(
                face_crop=None, landmarks=None, transform=None,
                bbox=None, confidence=0.0, success=False
            )

        # Loaded outside the per-frame error handling: a model that cannot load stops the run
        analyzer = self.face_analyzer
        try:
            # Detect faces
            faces = analyzer.get(frame)
            
            if not faces:
                return FaceExtractionResult(
                    face_crop=None, landmarks=None, transform=None,
                    bbox=None, confidence=0.0, success=False
                )
            
            # Select face (largest or most confident)
            if select_largest and len(faces) > 1:
                # Select by bounding box area
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            else:
                # Select by confidence
                face = max(faces, key=lambda f: f.det_score)
            
            # Reject low-confidence detections
            if face.det_score < min_confidence:
                return FaceExtractionResult(
                    face_crop=None, landmarks=None, transform=None,
                    bbox=face.bbox, confidence=face.det_score, success=False
                )
            
            landmarks_5 = face.kps  # Shape: (5, 2)
            landmarks_106 = getattr(face, LANDMARK_106_MODULE, None)
            transform = self.fit_transform(landmarks_5, landmarks_106)

            if transform is None:
                logger.warning("Failed to compute alignment transform")
                return FaceExtractionResult(
                    face_crop=None, landmarks=None, transform=None,
                    bbox=face.bbox, confidence=face.det_score, success=False
                )
            
            # Warp face to canonical pose
            face_crop = cv2.warpAffine(
                frame,
                transform,
                (self.target_size, self.target_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )
            
            # Get 106-point landmarks (native InsightFace format)
            landmarks = None
            if hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
                # Use 106-point format directly (no conversion)
                landmarks = face.landmark_2d_106
            
            # Transform landmarks to aligned coordinates
            if landmarks is not None:
                landmarks = self._apply_transform(landmarks, transform)
            else:
                logger.warning(
                    f"No 106-point landmarks available for face. "
                    f"Available attributes: {[a for a in dir(face) if 'landmark' in a.lower()]}"
                )
            
            return FaceExtractionResult(
                face_crop=face_crop,
                landmarks=landmarks,
                transform=transform,
                bbox=face.bbox,
                confidence=face.det_score,
                success=True,
                keypoints=np.asarray(landmarks_5, dtype=np.float32),
            )
            
        except Exception as e:
            logger.error(f"Face extraction failed: {e}")
            return FaceExtractionResult(
                face_crop=None, landmarks=None, transform=None,
                bbox=None, confidence=0.0, success=False
            )

    def fit_transform(
        self,
        keypoints: np.ndarray,
        landmarks_106: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """The similarity transform of the extractor's alignment, source-frame pixels to crop
        pixels.

        five_points: the detector's five points onto CANONICAL_LANDMARKS_5_NORMALIZED,
        least-median (cv2.LMEDS: each candidate is scored by the third-smallest of the five
        residuals). stable_points: the 106-point landmarks STABLE_LANDMARK_IDX onto
        STABLE_LANDMARKS_NORMALIZED, least squares (utils/geometry.similarity_matrix), so
        every one of them counts in every frame. Either template is placed by the
        extractor's placement (self.crop).

        Args:
            keypoints: (5, 2) the detector's five points in the source frame.
            landmarks_106: (106, 2) the 106-point landmarks in the source frame, None when
                InsightFace gave none.

        Returns:
            (2, 3) the transform, or None when it cannot be fitted (no 106-point landmarks
            for stable_points; cv2 finds none for five_points).
        """
        if self.alignment == FACE_ALIGNMENT_STABLE_POINTS:
            if landmarks_106 is None:
                logger.warning("No 106-point landmarks for the face: the stable_points alignment cannot be fitted")
                return None
            stable = np.asarray(landmarks_106, dtype=np.float64)[list(CONFIG.STABLE_LANDMARK_IDX)]
            return similarity_matrix(stable[None], self.stable_landmarks[None])[0]
        transform, _ = cv2.estimateAffinePartial2D(
            np.asarray(keypoints).astype(np.float32),
            self.canonical_landmarks,
            method=cv2.LMEDS
        )
        return transform

    def _apply_transform(
        self,
        landmarks: np.ndarray,
        transform: np.ndarray
    ) -> np.ndarray:
        """Apply affine transform to landmarks.
        
        Args:
            landmarks: Shape (N, 2) landmark coordinates
            transform: Shape (2, 3) affine transform matrix
            
        Returns:
            Transformed landmarks (N, 2)
        """
        # Add homogeneous coordinate
        ones = np.ones((landmarks.shape[0], 1))
        landmarks_h = np.hstack([landmarks, ones])  # (N, 3)
        
        # Apply transform
        transformed = landmarks_h @ transform.T  # (N, 2)
        
        return transformed
    
    
    def get_inverse_transform(self, transform: np.ndarray) -> np.ndarray:
        """Compute inverse of affine transform for compositing back.
        
        Args:
            transform: Shape (2, 3) affine transform matrix
            
        Returns:
            Inverse transform matrix (2, 3)
        """
        # Convert to 3x3 matrix
        transform_3x3 = np.vstack([transform, [0, 0, 1]])
        
        # Invert
        inverse_3x3 = np.linalg.inv(transform_3x3)
        
        # Return 2x3 matrix
        return inverse_3x3[:2, :]


def extract_aligned_face(
    frame: np.ndarray,
    extractor: Optional[FaceExtractor] = None,
    target_size: int = CONFIG.DEFAULT_FACE_SIZE
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Convenience function to extract and align face from frame.
    
    Args:
        frame: Input image (H, W, 3) in BGR format
        extractor: Optional pre-initialized FaceExtractor (avoids re-initialization)
        target_size: Output face crop size (only used if extractor is None)
        
    Returns:
        Tuple of (face_crop, landmarks, transform) or (None, None, None) if failed
    """
    if extractor is None:
        extractor = FaceExtractor(target_size=target_size)
    
    result = extractor.extract(frame)
    
    return result.face_crop, result.landmarks, result.transform


if __name__ == "__main__":
    # Quick test
    import sys
    from pathlib import Path
    
    if len(sys.argv) < 2:
        print("Usage: python face_extraction.py <image_path>")
        sys.exit(1)
    
    logging.basicConfig(level=logging.INFO)
    
    image_path = sys.argv[1]
    frame = cv2.imread(image_path)
    
    if frame is None:
        print(f"Could not load image: {image_path}")
        sys.exit(1)
    
    extractor = FaceExtractor()
    result = extractor.extract(frame)
    
    if result.success:
        print("Face extracted successfully!")
        print(f"  Crop shape: {result.face_crop.shape}")
        print(f"  Landmarks: {result.landmarks.shape if result.landmarks is not None else 'None'}")
        print(f"  Confidence: {result.confidence:.3f}")
        
        # Save result
        output_path = Path(image_path).stem + "_face.png"
        cv2.imwrite(output_path, result.face_crop)
        print(f"  Saved to: {output_path}")
    else:
        print("Face extraction failed!")
