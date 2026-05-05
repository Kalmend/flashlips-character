"""
Reference selection module for character-specific lip-sync.

Provides algorithms to select diverse reference frames for Stage 1 conditioning.
Uses landmark-based clustering to ensure pose/expression variety.

Usage:
    from flash_lips.scripts.data.reference_selection import select_diverse_references
    
    indices = select_diverse_references(landmarks, n_references=200)
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..data.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ReferenceSelectionResult:
    """Result of reference frame selection."""
    indices: List[int]  # Selected frame indices
    n_selected: int
    method: str
    cluster_labels: Optional[np.ndarray] = None  # Cluster assignment for each frame
    diversity_score: Optional[float] = None  # Measure of selection diversity


def select_diverse_references(
    landmarks: np.ndarray,
    n_references: int = CONFIG.DEFAULT_N_REFERENCES,
    method: str = CONFIG.DEFAULT_REFERENCE_METHOD,
    random_state: int = CONFIG.DEFAULT_RANDOM_SEED,
) -> List[int]:
    """
    Select diverse reference frames based on pose/expression variation.
    
    Args:
        landmarks: Shape (N_frames, N_landmarks, 2) - facial landmarks for all frames
        n_references: Number of reference frames to select
        method: Selection method ("kmeans", "furthest_point", "stratified")
        random_state: Random seed for reproducibility
        
    Returns:
        List of frame indices for reference pool
    """
    selector = ReferenceSelector(random_state=random_state)
    result = selector.select(landmarks, n_references, method)
    return result.indices


class ReferenceSelector:
    """Selects diverse reference frames for lip-sync training.
    
    Uses facial landmarks to identify frames with diverse poses and expressions.
    """
    
    def __init__(self, random_state: int = CONFIG.DEFAULT_RANDOM_SEED):
        """
        Initialize reference selector.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        # Create a local random generator to avoid affecting global state
        self._rng = np.random.default_rng(random_state)
    
    def select(
        self,
        landmarks: np.ndarray,
        n_references: int,
        method: str = CONFIG.DEFAULT_REFERENCE_METHOD,
    ) -> ReferenceSelectionResult:
        """
        Select diverse reference frames.
        
        Args:
            landmarks: Shape (N_frames, 68, 2) or (N_frames, N_landmarks, 2)
            n_references: Number of references to select
            method: Selection method
            
        Returns:
            ReferenceSelectionResult with selected indices
        """
        if landmarks is None or len(landmarks) == 0:
            logger.warning("No landmarks provided for reference selection")
            return ReferenceSelectionResult(
                indices=[],
                n_selected=0,
                method=method
            )
        
        # Ensure we don't try to select more than available
        n_references = min(n_references, len(landmarks))
        
        if n_references <= 0:
            return ReferenceSelectionResult(
                indices=[],
                n_selected=0,
                method=method
            )
        
        # Flatten landmarks for clustering
        landmarks_flat = self._prepare_landmarks(landmarks)
        
        # Select based on method
        if method == "kmeans":
            return self._select_kmeans(landmarks_flat, n_references)
        elif method == "furthest_point":
            return self._select_furthest_point(landmarks_flat, n_references)
        elif method == "stratified":
            return self._select_stratified(landmarks_flat, n_references)
        elif method == "random":
            return self._select_random(landmarks_flat, n_references)
        else:
            raise ValueError(f"Unknown selection method: {method}")
    
    def _prepare_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Prepare landmarks for clustering.
        
        Normalizes landmarks relative to face center and scales.
        
        Args:
            landmarks: Shape (N_frames, N_landmarks, 2)
            
        Returns:
            Flattened and normalized landmarks (N_frames, N_landmarks*2)
        """
        # Handle different input shapes
        if landmarks.ndim == 2:
            # Already flattened
            return landmarks
        
        # Normalize each frame's landmarks
        normalized = []
        
        for frame_landmarks in landmarks:
            # Center landmarks
            center = frame_landmarks.mean(axis=0)
            centered = frame_landmarks - center
            
            # Scale by face size (use distance between eye corners if available)
            if len(frame_landmarks) >= CONFIG.N_LANDMARKS:
                eye_dist = np.linalg.norm(
                    frame_landmarks[CONFIG.RIGHT_EYE_OUTER_IDX] - 
                    frame_landmarks[CONFIG.LEFT_EYE_OUTER_IDX]
                )
                if eye_dist > 0:
                    centered = centered / eye_dist
            else:
                # Fallback: scale by overall spread
                scale = np.std(frame_landmarks)
                if scale > 0:
                    centered = centered / scale
            
            normalized.append(centered.flatten())
        
        return np.array(normalized)
    
    def _select_kmeans(
        self,
        landmarks_flat: np.ndarray,
        n_references: int,
    ) -> ReferenceSelectionResult:
        """
        Select references using K-means clustering.
        
        Selects the frame closest to each cluster center.
        """
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            logger.warning("sklearn not available, falling back to random selection")
            return self._select_random(landmarks_flat, n_references)
        
        # K-means clustering
        kmeans = KMeans(
            n_clusters=n_references,
            random_state=self.random_state,
            n_init=10,
        )
        cluster_labels = kmeans.fit_predict(landmarks_flat)
        
        # Find frame closest to each cluster center
        reference_indices = []
        for i, center in enumerate(kmeans.cluster_centers_):
            # Find frames in this cluster
            cluster_mask = cluster_labels == i
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # Find closest to center
            cluster_landmarks = landmarks_flat[cluster_mask]
            distances = np.linalg.norm(cluster_landmarks - center, axis=1)
            closest_in_cluster = np.argmin(distances)
            reference_indices.append(cluster_indices[closest_in_cluster])
        
        # Compute diversity score (average distance between selected frames)
        diversity_score = self._compute_diversity_score(
            landmarks_flat[reference_indices]
        )
        
        logger.info(f"K-means selected {len(reference_indices)} references "
                    f"(diversity score: {diversity_score:.4f})")
        
        return ReferenceSelectionResult(
            indices=reference_indices,
            n_selected=len(reference_indices),
            method="kmeans",
            cluster_labels=cluster_labels,
            diversity_score=diversity_score
        )
    
    def _select_furthest_point(
        self,
        landmarks_flat: np.ndarray,
        n_references: int,
    ) -> ReferenceSelectionResult:
        """
        Select references using furthest point sampling.
        
        Iteratively selects the point furthest from all previously selected points.
        Maximizes diversity.
        """
        n_frames = len(landmarks_flat)
        
        # Start with a random point
        selected = [int(self._rng.integers(n_frames))]
        
        for _ in range(n_references - 1):
            # Compute distance from each point to nearest selected point
            min_distances = np.full(n_frames, np.inf)
            
            for idx in selected:
                distances = np.linalg.norm(
                    landmarks_flat - landmarks_flat[idx], 
                    axis=1
                )
                min_distances = np.minimum(min_distances, distances)
            
            # Set distance to 0 for already selected
            min_distances[selected] = 0
            
            # Select furthest point
            furthest_idx = int(np.argmax(min_distances))
            selected.append(furthest_idx)
        
        diversity_score = self._compute_diversity_score(
            landmarks_flat[selected]
        )
        
        logger.info(f"Furthest point selected {len(selected)} references "
                    f"(diversity score: {diversity_score:.4f})")
        
        return ReferenceSelectionResult(
            indices=selected,
            n_selected=len(selected),
            method="furthest_point",
            diversity_score=diversity_score
        )
    
    def _select_stratified(
        self,
        landmarks_flat: np.ndarray,
        n_references: int,
    ) -> ReferenceSelectionResult:
        """
        Select references using stratified sampling.
        
        Divides the feature space into bins and samples from each.
        """
        # Try to use sklearn, fall back to furthest point if not available
        try:
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import KBinsDiscretizer
        except ImportError:
            logger.warning("sklearn not available, falling back to furthest point")
            return self._select_furthest_point(landmarks_flat, n_references)
        
        # Use PCA to reduce dimensionality
        n_components = min(10, landmarks_flat.shape[1], len(landmarks_flat))
        pca = PCA(n_components=n_components)
        reduced = pca.fit_transform(landmarks_flat)
        
        # Bin each dimension
        n_bins = max(2, int(np.ceil(n_references ** (1/min(3, reduced.shape[1])))))
        
        discretizer = KBinsDiscretizer(
            n_bins=n_bins,
            encode='ordinal',
            strategy='quantile'
        )
        binned = discretizer.fit_transform(reduced[:, :3])  # Use first 3 components
        
        # Create bin keys
        bin_keys = [tuple(row) for row in binned.astype(int)]
        
        # Group frames by bin
        bins = defaultdict(list)
        for idx, key in enumerate(bin_keys):
            bins[key].append(idx)
        
        # Sample from each bin
        selected = []
        samples_per_bin = max(1, n_references // len(bins))
        
        for bin_key, indices in bins.items():
            n_sample = min(samples_per_bin, len(indices))
            sampled = self._rng.choice(indices, size=n_sample, replace=False)
            selected.extend(sampled.tolist())
        
        # If we need more, sample from remaining
        remaining = set(range(len(landmarks_flat))) - set(selected)
        if len(selected) < n_references and remaining:
            additional = self._rng.choice(
                list(remaining),
                size=min(n_references - len(selected), len(remaining)),
                replace=False
            )
            selected.extend(additional.tolist())
        
        # Trim if over
        selected = selected[:n_references]
        
        diversity_score = self._compute_diversity_score(
            landmarks_flat[selected]
        )
        
        logger.info(f"Stratified selected {len(selected)} references "
                    f"(diversity score: {diversity_score:.4f})")
        
        return ReferenceSelectionResult(
            indices=selected,
            n_selected=len(selected),
            method="stratified",
            diversity_score=diversity_score
        )
    
    def _select_random(
        self,
        landmarks_flat: np.ndarray,
        n_references: int,
    ) -> ReferenceSelectionResult:
        """
        Select references randomly (baseline).
        """
        n_frames = len(landmarks_flat)
        selected = self._rng.choice(
            n_frames, 
            size=min(n_references, n_frames), 
            replace=False
        ).tolist()
        
        diversity_score = self._compute_diversity_score(
            landmarks_flat[selected]
        )
        
        logger.info(f"Random selected {len(selected)} references "
                    f"(diversity score: {diversity_score:.4f})")
        
        return ReferenceSelectionResult(
            indices=selected,
            n_selected=len(selected),
            method="random",
            diversity_score=diversity_score
        )
    
    def _compute_diversity_score(
        self,
        selected_landmarks: np.ndarray,
    ) -> float:
        """
        Compute diversity score for selected frames.
        
        Higher score = more diverse selection.
        """
        if len(selected_landmarks) < 2:
            return 0.0
        
        # Compute pairwise distances using scipy if available
        try:
            from scipy.spatial.distance import pdist
            distances = pdist(selected_landmarks)
            # Return mean distance (normalized by number of pairs)
            return float(np.mean(distances))
        except ImportError:
            # scipy not available, use simple variance measure
            logger.debug("scipy not available, using variance as diversity score")
            return float(np.var(selected_landmarks))


def filter_by_quality(
    landmarks: np.ndarray,
    confidences: np.ndarray,
    min_confidence: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Filter frames by detection confidence before reference selection.
    
    Args:
        landmarks: Shape (N_frames, N_landmarks, 2)
        confidences: Shape (N_frames,) - detection confidence per frame
        min_confidence: Minimum confidence threshold
        
    Returns:
        Tuple of (filtered_landmarks, filtered_confidences, valid_indices)
    """
    valid_mask = confidences >= min_confidence
    valid_indices = np.where(valid_mask)[0]
    
    return (
        landmarks[valid_mask],
        confidences[valid_mask],
        valid_indices
    )


def analyze_reference_diversity(
    landmarks: np.ndarray,
    selected_indices: List[int],
) -> dict:
    """
    Analyze the diversity of selected reference frames.
    
    Args:
        landmarks: All landmarks shape (N_frames, N_landmarks, 2)
        selected_indices: Indices of selected frames
        
    Returns:
        Dictionary with diversity metrics
    """
    selected = landmarks[selected_indices]
    
    # Compute pose variation (using nose and eye landmarks)
    if len(selected) < 2 or selected.shape[1] < CONFIG.N_LANDMARKS:
        return {"error": "Insufficient data for analysis"}
    
    # Head pose proxy: nose-to-eyes angle
    noses = selected[:, CONFIG.NOSE_TIP_IDX, :]
    left_eyes = selected[:, CONFIG.LEFT_EYE_OUTER_IDX, :]
    right_eyes = selected[:, CONFIG.RIGHT_EYE_OUTER_IDX, :]
    
    # Yaw approximation: horizontal position of nose relative to eyes
    eye_centers = (left_eyes + right_eyes) / 2
    yaw_proxy = noses[:, 0] - eye_centers[:, 0]
    
    # Pitch approximation: vertical position of nose relative to eyes
    pitch_proxy = noses[:, 1] - eye_centers[:, 1]
    
    # Mouth openness (lip landmarks)
    upper_lip = selected[:, CONFIG.UPPER_LIP_CENTER_IDX, :]
    lower_lip = selected[:, CONFIG.LOWER_LIP_CENTER_IDX, :]
    mouth_openness = np.linalg.norm(upper_lip - lower_lip, axis=1)
    
    return {
        "n_selected": len(selected_indices),
        "yaw_range": float(np.ptp(yaw_proxy)),  # Peak-to-peak
        "yaw_std": float(np.std(yaw_proxy)),
        "pitch_range": float(np.ptp(pitch_proxy)),
        "pitch_std": float(np.std(pitch_proxy)),
        "mouth_openness_range": float(np.ptp(mouth_openness)),
        "mouth_openness_std": float(np.std(mouth_openness)),
    }


if __name__ == "__main__":
    # Quick test with random data
    logging.basicConfig(level=logging.INFO)
    
    # Generate test landmarks using local RNG for reproducibility
    n_frames = 1000
    n_landmarks = CONFIG.N_LANDMARKS
    
    print(f"Testing reference selection with {n_frames} frames...")
    
    # Create synthetic landmarks with some structure using local RNG
    rng = np.random.default_rng(CONFIG.DEFAULT_RANDOM_SEED)
    landmarks = rng.standard_normal((n_frames, n_landmarks, 2)) * 10
    
    # Add some pose variation
    for i in range(n_frames):
        rotation = rng.uniform(-0.3, 0.3)
        landmarks[i, :, 0] += rotation * 20  # Simulate yaw
    
    # Test each method
    for method in ["kmeans", "furthest_point", "stratified", "random"]:
        print(f"\nMethod: {method}")
        indices = select_diverse_references(
            landmarks, 
            n_references=50, 
            method=method
        )
        print(f"  Selected {len(indices)} frames")
        print(f"  Indices range: {min(indices)} - {max(indices)}")
        print(f"  All unique: {len(set(indices)) == len(indices)}")
        
        # Analyze diversity
        analysis = analyze_reference_diversity(landmarks, indices)
        for key, value in analysis.items():
            print(f"  {key}: {value}")
