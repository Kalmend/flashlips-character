"""
Utilities for creating continuous temporal chunks from frame sequences.

Used by Stage 2 training to ensure audio-video chunks don't have gaps.
"""

from typing import List, Tuple, Optional
import numpy as np


def find_continuous_sequences(
    frame_indices: List[int],
    min_length: int = 1,
    source_indices: Optional[np.ndarray] = None
) -> List[List[int]]:
    """
    Find all continuous sequences in a list of frame indices.
    
    A continuous sequence has no gaps (each index is exactly 1 more than previous).
    
    Args:
        frame_indices: List of frame indices (must be sorted)
        min_length: Minimum length for a sequence to be included
        source_indices: Optional array mapping saved image indices to original video frames.
                       If provided, checks for temporal gaps in original video instead of
                       just consecutive saved image numbers. This allows merging sequences
                       that are temporally continuous even if split artificially (e.g., by audio).
        
    Returns:
        List of continuous sequences, where each sequence is a list of consecutive indices
        
    Example (without source_indices - checks saved image continuity):
        >>> find_continuous_sequences([0, 1, 2, 5, 6, 7, 8, 10])
        [[0, 1, 2], [5, 6, 7, 8], [10]]
    
    Example (with source_indices - checks temporal continuity):
        >>> # Saved images [0,1,2,3] map to original frames [268,269,270,271] - continuous!
        >>> source_indices = np.array([268, 269, 270, 271, ...])
        >>> find_continuous_sequences([0, 1, 2, 3], source_indices=source_indices)
        [[0, 1, 2, 3]]  # One sequence - temporally continuous
        
        >>> # Saved images [0,1,2,3] map to original frames [268,269,270,280] - gap!
        >>> source_indices = np.array([268, 269, 270, 280, ...])
        >>> find_continuous_sequences([0, 1, 2, 3], source_indices=source_indices)
        [[0, 1, 2], [3]]  # Split at temporal gap (270→280)
    """
    if len(frame_indices) == 0:
        return []
    
    # Ensure sorted (required for gap detection)
    if frame_indices != sorted(frame_indices):
        raise ValueError("frame_indices must be sorted")
    
    sequences = []
    current_seq = [frame_indices[0]]
    
    for i in range(1, len(frame_indices)):
        curr_idx = frame_indices[i]
        prev_idx = frame_indices[i-1]
        
        # Determine if there's a gap
        if source_indices is not None:
            # Check temporal continuity in original video
            curr_original = source_indices[curr_idx]
            prev_original = source_indices[prev_idx]
            is_continuous = (curr_original == prev_original + 1)
        else:
            # Check saved image number continuity
            is_continuous = (curr_idx == prev_idx + 1)
        
        if is_continuous:
            # Continuous
            current_seq.append(curr_idx)
        else:
            # Gap detected
            if len(current_seq) >= min_length:
                sequences.append(current_seq)
            current_seq = [curr_idx]
    
    # Don't forget the last sequence
    if len(current_seq) >= min_length:
        sequences.append(current_seq)
    
    return sequences


def create_non_overlapping_chunks(
    sequence: List[int],
    chunk_size: int,
    stride: Optional[int] = None
) -> List[List[int]]:
    """
    Create chunks from a continuous sequence with configurable stride.
    
    Args:
        sequence: Continuous sequence of frame indices
        chunk_size: Size of each chunk
        stride: Step size between chunks (default: chunk_size for non-overlapping)
                stride < chunk_size creates overlapping chunks
                stride = chunk_size creates non-overlapping chunks
        
    Returns:
        List of chunks, where each chunk is a list of exactly chunk_size indices
        
    Example (non-overlapping):
        >>> create_non_overlapping_chunks([0, 1, 2, 3, 4, 5, 6, 7], chunk_size=3)
        [[0, 1, 2], [3, 4, 5]]
        
    Example (50% overlap):
        >>> create_non_overlapping_chunks([0, 1, 2, 3, 4, 5, 6, 7], chunk_size=4, stride=2)
        [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]]
    """
    if stride is None:
        stride = chunk_size
    
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    
    chunks = []
    for i in range(0, len(sequence) - chunk_size + 1, stride):
        chunk = sequence[i:i + chunk_size]
        if len(chunk) == chunk_size:  # Only include complete chunks
            chunks.append(chunk)
    return chunks


def create_continuous_chunks(
    frame_indices: List[int],
    chunk_size: int,
    stride: Optional[int] = None,
    min_sequence_length: Optional[int] = None,
    source_indices: Optional[np.ndarray] = None
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Create continuous chunks from a list of frame indices with configurable overlap.
    
    This is the main function used by Stage 2 training. It:
    1. Finds all continuous sequences (no gaps)
    2. Creates chunks from each sequence with configurable stride
    3. Only keeps chunks that are exactly chunk_size
    
    CRITICAL: Chunks never cross gaps. Each sequence is chunked independently.
    
    Args:
        frame_indices: List of frame indices (must be sorted)
        chunk_size: Size of each chunk (e.g., 50 frames)
        stride: Step size between chunks (default: chunk_size for non-overlapping)
                stride < chunk_size creates overlapping chunks
                Example: chunk_size=50, stride=25 → 50% overlap
        min_sequence_length: Minimum length for a sequence to be considered (default: chunk_size)
        source_indices: Optional array mapping saved image indices to original video frames.
                       When provided, gaps are detected based on temporal discontinuities in
                       the original video (face detection failures) rather than just consecutive
                       saved image numbers. This allows chunks to cross artificial boundaries
                       (e.g., audio silence) while respecting real temporal gaps.
        
    Returns:
        Tuple of (chunks, sequences):
            - chunks: List of frame index chunks (each is a list of chunk_size indices)
            - sequences: List of continuous sequences that were found
            
    Example (non-overlapping, without source_indices):
        >>> frame_indices = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17]
        >>> chunks, sequences = create_continuous_chunks(frame_indices, chunk_size=5)
        >>> chunks
        [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]
        
    Example (with source_indices - merges sequences that are temporally continuous):
        >>> # Two audio sequences [0,1,2] and [3,4,5] that are actually temporally continuous
        >>> frame_indices = [0, 1, 2, 3, 4, 5]
        >>> source_indices = np.array([268, 269, 270, 271, 272, 273])  # Continuous!
        >>> chunks, sequences = create_continuous_chunks(frame_indices, chunk_size=5, 
        ...                                             source_indices=source_indices)
        >>> chunks
        [[0, 1, 2, 3, 4]]  # Can create chunk crossing audio boundary
        
        >>> # But with temporal gap, chunks can't cross:
        >>> source_indices = np.array([268, 269, 270, 280, 281, 282])  # Gap at 270→280!
        >>> chunks, sequences = create_continuous_chunks(frame_indices, chunk_size=5,
        ...                                             source_indices=source_indices)
        >>> chunks
        []  # No chunks - can't cross temporal gap
    """
    if stride is None:
        stride = chunk_size
    
    if min_sequence_length is None:
        min_sequence_length = chunk_size
    
    # Find continuous sequences (temporal if source_indices provided)
    sequences = find_continuous_sequences(frame_indices, min_length=min_sequence_length,
                                         source_indices=source_indices)
    
    # Create chunks from each sequence
    all_chunks = []
    for seq in sequences:
        chunks = create_non_overlapping_chunks(seq, chunk_size, stride=stride)
        all_chunks.extend(chunks)
    
    return all_chunks, sequences


def verify_chunks_are_continuous(chunks: List[List[int]]) -> bool:
    """
    Verify that all chunks are continuous (no gaps within each chunk).
    
    Args:
        chunks: List of chunks to verify
        
    Returns:
        True if all chunks are continuous, False otherwise
        
    Example:
        >>> verify_chunks_are_continuous([[0, 1, 2], [5, 6, 7]])
        True
        >>> verify_chunks_are_continuous([[0, 1, 3], [5, 6, 7]])  # Gap in first chunk
        False
    """
    for chunk in chunks:
        if len(chunk) < 2:
            continue
        
        # Check all consecutive pairs
        for i in range(len(chunk) - 1):
            if chunk[i+1] != chunk[i] + 1:
                return False
    
    return True


def find_audio_aware_sequences(
    frame_indices: List[int],
    audio_presence: Optional[np.ndarray] = None,
    min_length: int = 1,
    max_silence_gap: int = 10
) -> List[List[int]]:
    """
    Find continuous sequences considering both frame continuity and audio presence.
    
    Extends find_continuous_sequences() to also break sequences at prolonged silence gaps.
    This ensures training chunks contain speech data, not just visual continuity.
    
    BACKWARD COMPATIBLE: If audio_presence=None, behaves exactly like find_continuous_sequences().
    
    Args:
        frame_indices: List of frame indices (must be sorted)
        audio_presence: Optional boolean array where True = speech, False = silence.
                       Shape: (N_frames,). If None, only visual continuity is checked.
        min_length: Minimum length for a sequence to be included
        max_silence_gap: Maximum consecutive silence frames to tolerate within a sequence.
                        Silence gaps longer than this will split the sequence.
                        At 25fps: 10 frames ≈ 0.4 seconds
    
    Returns:
        List of continuous sequences with good audio quality, where each sequence
        is a list of consecutive indices.
    
    Example (no audio data - same as find_continuous_sequences):
        >>> find_audio_aware_sequences([0, 1, 2, 5, 6, 7], min_length=2)
        [[0, 1, 2], [5, 6, 7]]
    
    Example (with audio - splits at prolonged silence):
        >>> frame_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        >>> audio = np.array([True, True, False, False, False, False, True, True, True])
        >>> find_audio_aware_sequences(frame_indices, audio, min_length=2, max_silence_gap=2)
        [[0, 1], [6, 7, 8]]  # Split at 4-frame silence gap (frames 2-5)
    """
    # If no audio data, fall back to visual-only continuity
    if audio_presence is None:
        return find_continuous_sequences(frame_indices, min_length=min_length)
    
    if len(frame_indices) == 0:
        return []
    
    # Ensure sorted (required for gap detection)
    if frame_indices != sorted(frame_indices):
        raise ValueError("frame_indices must be sorted")
    
    # Validate audio_presence covers all frame indices
    if len(frame_indices) > 0:
        max_frame_idx = max(frame_indices)
        if max_frame_idx >= len(audio_presence):
            raise ValueError(
                f"audio_presence length ({len(audio_presence)}) is insufficient for "
                f"frame_indices (max={max_frame_idx})"
            )
    
    sequences = []
    current_seq = []
    consecutive_silence = 0
    in_prolonged_silence = False
    
    for i, frame_idx in enumerate(frame_indices):
        # Check visual continuity (no frame gaps)
        if i > 0:
            prev_frame = frame_indices[i-1]
            visual_gap = (frame_idx != prev_frame + 1)
        else:
            visual_gap = False
        
        has_speech = audio_presence[frame_idx]
        
        # Handle frame
        if visual_gap:
            # Visual gap: end current sequence, start fresh
            if len(current_seq) >= min_length:
                sequences.append(current_seq)
            current_seq = []
            consecutive_silence = 0
            in_prolonged_silence = False
        
        if has_speech:
            # Speech frame
            if in_prolonged_silence:
                # Exiting prolonged silence: start new sequence
                if len(current_seq) >= min_length:
                    sequences.append(current_seq)
                current_seq = []
                in_prolonged_silence = False
            
            current_seq.append(frame_idx)
            consecutive_silence = 0
            
        else:
            # Silence frame
            consecutive_silence += 1
            
            if consecutive_silence > max_silence_gap:
                # Entering prolonged silence: backtrack and remove trailing silence
                if not in_prolonged_silence:
                    # Remove the silence frames we just added
                    trailing_silence_count = min(consecutive_silence - 1, len(current_seq))
                    if trailing_silence_count > 0:
                        current_seq = current_seq[:-trailing_silence_count]
                    
                    if len(current_seq) >= min_length:
                        sequences.append(current_seq)
                    current_seq = []
                    in_prolonged_silence = True
                # else: already in prolonged silence, keep skipping
            else:
                # Short silence gap: include in current sequence
                current_seq.append(frame_idx)
    
    # Don't forget the last sequence
    if len(current_seq) >= min_length and not in_prolonged_silence:
        sequences.append(current_seq)
    
    return sequences


def split_sequence_at_boundaries(
    sequence: List[int],
    audio_presence: Optional[np.ndarray] = None,
    target_chunk_frames: int = 150,
    max_silence_gap: int = 10,
    min_subsequence_length: int = 50
) -> List[List[int]]:
    """
    Split a long sequence at silence boundaries to create smaller sequences.
    
    Used when a continuous sequence is too long for efficient training. Finds
    prolonged silence gaps and splits the sequence there, avoiding splits mid-speech.
    
    BACKWARD COMPATIBLE: If audio_presence=None, splits evenly at target_chunk_frames.
    
    Args:
        sequence: Continuous sequence of frame indices (e.g., [10, 11, 12, ..., 500])
        audio_presence: Optional boolean array where True = speech, False = silence.
                       Shape: (N_frames,). If None, splits evenly without audio awareness.
        target_chunk_frames: Target length for subsequences (frames). Will try to split
                            sequences longer than this. At 25fps: 150 frames = 6 seconds.
        max_silence_gap: Minimum silence gap length to consider for splitting (frames).
                        Only splits at gaps >= this length. At 25fps: 10 frames ≈ 0.4 sec.
        min_subsequence_length: Minimum length for split subsequences (frames).
                               Subsequences shorter than this are merged with neighbors.
                               At 25fps: 50 frames = 2 seconds.
    
    Returns:
        List of subsequences, where each subsequence is a list of consecutive frame indices.
        If sequence is already short enough, returns [sequence].
        If no good split points found, returns [sequence].
    
    Example (no audio - even split):
        >>> seq = list(range(300))  # 300 frames
        >>> split_sequence_at_boundaries(seq, target_chunk_frames=150)
        [[0, 1, ..., 149], [150, 151, ..., 299]]
    
    Example (with audio - splits at silence):
        >>> seq = list(range(200))
        >>> audio = np.array([True]*80 + [False]*15 + [True]*105)  # Silence at frames 80-94
        >>> split_sequence_at_boundaries(seq, audio, target_chunk_frames=150, max_silence_gap=10)
        [[0, 1, ..., 79], [95, 96, ..., 199]]  # Split at silence gap
    """
    # If no audio data, handle non-audio-aware splitting
    if audio_presence is None:
        # If sequence is already short enough, no split needed
        if len(sequence) <= target_chunk_frames:
            return [sequence]
        
        # Split evenly
        subsequences = []
        for i in range(0, len(sequence), target_chunk_frames):
            subseq = sequence[i:i + target_chunk_frames]
            if len(subseq) >= min_subsequence_length:
                subsequences.append(subseq)
        return subsequences if subsequences else [sequence]
    
    # Audio-aware splitting: first remove prolonged silence, then split if needed
    from .audio_quality import detect_silence_gaps
    
    # Get silence gap boundaries for this sequence
    # Note: audio_presence indices correspond to sequence frame numbers, not array indices
    sequence_start = sequence[0]
    sequence_end = sequence[-1]
    
    # Extract audio presence for this sequence
    sequence_audio = audio_presence[sequence_start:sequence_end + 1]
    
    # First, use find_audio_aware_sequences to remove prolonged silence gaps
    # This filters out parts of the sequence that are mostly silence
    filtered_subsequences = find_audio_aware_sequences(
        sequence,
        audio_presence=audio_presence,
        min_length=min_subsequence_length,
        max_silence_gap=max_silence_gap
    )
    
    # If filtering split the sequence or removed parts, process each part
    if len(filtered_subsequences) != 1 or len(filtered_subsequences[0]) < len(sequence):
        # Sequence was split or trimmed by audio filtering
        # Now check if any part is still too long and needs further splitting
        final_subsequences = []
        for subseq in filtered_subsequences:
            if len(subseq) > target_chunk_frames:
                # Still too long, split further
                further_splits = split_sequence_at_boundaries(
                    subseq, audio_presence, target_chunk_frames,
                    max_silence_gap, min_subsequence_length
                )
                final_subsequences.extend(further_splits)
            else:
                final_subsequences.append(subseq)
        return final_subsequences if final_subsequences else [sequence]
    
    # Sequence passed audio filtering without splits and is short enough
    if len(sequence) <= target_chunk_frames:
        return [sequence]
    
    # Sequence is too long but has no prolonged silence - need to split anyway
    # Find silence gaps within this sequence
    gaps = detect_silence_gaps(sequence_audio, max_gap_frames=max_silence_gap)
    
    if not gaps:
        # No good split points found - return as is or split evenly
        if len(sequence) > target_chunk_frames * 2:
            # Very long sequence with no silence - split evenly as fallback
            subsequences = []
            for i in range(0, len(sequence), target_chunk_frames):
                subseq = sequence[i:i + target_chunk_frames]
                if len(subseq) >= min_subsequence_length:
                    subsequences.append(subseq)
            return subsequences if subsequences else [sequence]
        else:
            return [sequence]
    
    # Find the best gap to split at (closest to middle of sequence)
    sequence_midpoint = len(sequence) // 2
    best_gap = None
    best_gap_distance = float('inf')
    
    for gap_start, gap_end in gaps:
        # Convert gap indices (relative to sequence_audio) to sequence array indices
        gap_mid_idx = (gap_start + gap_end) // 2
        distance_to_midpoint = abs(gap_mid_idx - sequence_midpoint)
        
        if distance_to_midpoint < best_gap_distance:
            best_gap = (gap_start, gap_end)
            best_gap_distance = distance_to_midpoint
    
    if best_gap is None:
        return [sequence]
    
    # Split at the center of the best gap
    split_idx = (best_gap[0] + best_gap[1]) // 2
    
    left_subseq = sequence[:split_idx]
    right_subseq = sequence[split_idx:]
    
    # Filter by minimum length
    subsequences = []
    if len(left_subseq) >= min_subsequence_length:
        subsequences.append(left_subseq)
    if len(right_subseq) >= min_subsequence_length:
        subsequences.append(right_subseq)
    
    if not subsequences:
        # Both parts too short - keep original
        return [sequence]
    
    # Recursively split if subsequences are still too long
    final_subsequences = []
    for subseq in subsequences:
        if len(subseq) > target_chunk_frames:
            # Recursively split
            further_splits = split_sequence_at_boundaries(
                subseq, audio_presence, target_chunk_frames, 
                max_silence_gap, min_subsequence_length
            )
            final_subsequences.extend(further_splits)
        else:
            final_subsequences.append(subseq)
    
    return final_subsequences


