"""
Tests for continuous chunk creation utilities.

These tests ensure that Stage 2 training chunks are always continuous
(no gaps) which is critical for temporal consistency.
"""

import pytest
import numpy as np
from flash_lips.scripts.utils.chunking import (
    find_continuous_sequences,
    create_non_overlapping_chunks,
    create_continuous_chunks,
    verify_chunks_are_continuous,
)


class TestFindContinuousSequences:
    """Test continuous sequence detection."""
    
    def test_single_continuous_sequence(self):
        """Test with no gaps."""
        indices = [0, 1, 2, 3, 4, 5]
        sequences = find_continuous_sequences(indices)
        assert len(sequences) == 1
        assert sequences[0] == [0, 1, 2, 3, 4, 5]
    
    def test_multiple_sequences_with_gaps(self):
        """Test with gaps creating multiple sequences."""
        indices = [0, 1, 2, 5, 6, 7, 10, 11]
        sequences = find_continuous_sequences(indices)
        assert len(sequences) == 3
        assert sequences[0] == [0, 1, 2]
        assert sequences[1] == [5, 6, 7]
        assert sequences[2] == [10, 11]
    
    def test_single_frame_sequences(self):
        """Test with isolated frames."""
        indices = [0, 2, 4, 6]
        sequences = find_continuous_sequences(indices)
        assert len(sequences) == 4
        for seq in sequences:
            assert len(seq) == 1
    
    def test_min_length_filtering(self):
        """Test minimum length filtering."""
        indices = [0, 1, 2, 5, 6, 7, 8, 10]
        sequences = find_continuous_sequences(indices, min_length=3)
        assert len(sequences) == 2
        assert sequences[0] == [0, 1, 2]
        assert sequences[1] == [5, 6, 7, 8]
        # [10] is filtered out because len < 3
    
    def test_empty_input(self):
        """Test with empty list."""
        sequences = find_continuous_sequences([])
        assert sequences == []
    
    def test_unsorted_raises_error(self):
        """Test that unsorted indices raise an error."""
        with pytest.raises(ValueError, match="must be sorted"):
            find_continuous_sequences([5, 3, 1, 2])


class TestCreateNonOverlappingChunks:
    """Test non-overlapping chunk creation."""
    
    def test_exact_fit(self):
        """Test when sequence length is exact multiple of chunk_size."""
        sequence = [0, 1, 2, 3, 4, 5]
        chunks = create_non_overlapping_chunks(sequence, chunk_size=3)
        assert len(chunks) == 2
        assert chunks[0] == [0, 1, 2]
        assert chunks[1] == [3, 4, 5]
    
    def test_with_remainder(self):
        """Test when sequence has remainder (incomplete last chunk)."""
        sequence = [0, 1, 2, 3, 4, 5, 6, 7]
        chunks = create_non_overlapping_chunks(sequence, chunk_size=3)
        assert len(chunks) == 2
        assert chunks[0] == [0, 1, 2]
        assert chunks[1] == [3, 4, 5]
        # [6, 7] is discarded (incomplete)
    
    def test_sequence_too_short(self):
        """Test when sequence is shorter than chunk_size."""
        sequence = [0, 1]
        chunks = create_non_overlapping_chunks(sequence, chunk_size=5)
        assert len(chunks) == 0  # No complete chunks
    
    def test_single_chunk(self):
        """Test when sequence produces exactly one chunk."""
        sequence = [10, 11, 12, 13, 14]
        chunks = create_non_overlapping_chunks(sequence, chunk_size=5)
        assert len(chunks) == 1
        assert chunks[0] == [10, 11, 12, 13, 14]


class TestCreateContinuousChunks:
    """Test the main chunking function."""
    
    def test_perfect_case(self):
        """Test with continuous indices that fit perfectly into chunks."""
        indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        chunks, sequences = create_continuous_chunks(indices, chunk_size=5)
        
        assert len(chunks) == 2
        assert chunks[0] == [0, 1, 2, 3, 4]
        assert chunks[1] == [5, 6, 7, 8, 9]
        assert len(sequences) == 1  # One continuous sequence
    
    def test_with_gaps(self):
        """Test with gaps creating multiple sequences."""
        indices = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17]
        chunks, sequences = create_continuous_chunks(indices, chunk_size=5)
        
        # First sequence: [0-4] → 1 chunk
        # Second sequence: [10-17] → 1 chunk (remainder discarded)
        assert len(chunks) == 2
        assert chunks[0] == [0, 1, 2, 3, 4]
        assert chunks[1] == [10, 11, 12, 13, 14]
        
        assert len(sequences) == 2
        assert sequences[0] == [0, 1, 2, 3, 4]
        assert sequences[1] == [10, 11, 12, 13, 14, 15, 16, 17]
    
    def test_real_world_scenario(self):
        """
        Test realistic scenario: 715 frames with gaps from bad detections.
        
        This simulates the test_character dataset:
        - 715 total frames
        - Some gaps due to low-confidence detections
        - Should create multiple continuous chunks
        """
        # Simulate: frames 0-99 good, 100-104 bad (gap), 105-714 good
        indices = list(range(100)) + list(range(105, 715))
        chunks, sequences = create_continuous_chunks(indices, chunk_size=50)
        
        # First sequence: [0-99] → 2 chunks
        # Second sequence: [105-714] → 12 chunks
        assert len(chunks) == 2 + 12
        assert len(sequences) == 2
        
        # Verify all chunks are continuous
        assert verify_chunks_are_continuous(chunks)
    
    def test_insufficient_data(self):
        """Test when no sequences are long enough for even one chunk."""
        indices = [0, 1, 2, 5, 6, 7, 10, 11]  # All sequences < 5
        chunks, sequences = create_continuous_chunks(indices, chunk_size=5)
        
        # No chunks should be created (all sequences too short)
        assert len(chunks) == 0
        # By default, min_sequence_length = chunk_size, so no sequences returned
        assert len(sequences) == 0
        
        # But if we lower min_sequence_length, sequences should be found
        chunks2, sequences2 = create_continuous_chunks(indices, chunk_size=5, min_sequence_length=2)
        assert len(chunks2) == 0  # Still no valid chunks
        assert len(sequences2) == 3  # But 3 sequences found: [0,1,2], [5,6,7], [10,11]
    
    def test_custom_min_sequence_length(self):
        """Test with custom minimum sequence length."""
        indices = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]  # Gap at 4
        
        # Default: min_sequence_length = chunk_size = 5
        chunks, sequences = create_continuous_chunks(indices, chunk_size=5)
        assert len(chunks) == 1  # Only [5-9] makes a chunk
        assert len(sequences) == 1  # [0-3] filtered out (len < 5)
        
        # Custom: min_sequence_length = 3
        chunks, sequences = create_continuous_chunks(
            indices, chunk_size=5, min_sequence_length=3
        )
        assert len(chunks) == 1  # Still only [5-9] makes a chunk
        assert len(sequences) == 2  # Both [0-3] and [5-9] kept
    
    def test_overlapping_chunks_50_percent(self):
        """Test 50% overlapping chunks (stride = chunk_size / 2)."""
        indices = list(range(100))  # [0, 1, 2, ..., 99]
        chunk_size = 50
        stride = 25  # 50% overlap
        
        chunks, sequences = create_continuous_chunks(indices, chunk_size=chunk_size, stride=stride)
        
        # With 50% overlap: [0-49], [25-74], [50-99]
        assert len(chunks) == 3
        assert chunks[0] == list(range(0, 50))
        assert chunks[1] == list(range(25, 75))
        assert chunks[2] == list(range(50, 100))
        
        # Verify all chunks are continuous
        assert verify_chunks_are_continuous(chunks)
    
    def test_overlapping_chunks_with_gaps(self):
        """Test overlapping chunks respect gaps (don't cross sequence boundaries)."""
        # Frames with gap: [0-49, 100-149]
        indices = list(range(50)) + list(range(100, 150))
        chunk_size = 30
        stride = 15  # 50% overlap
        
        chunks, sequences = create_continuous_chunks(indices, chunk_size=chunk_size, stride=stride)
        
        # Sequence 1: [0-49] → chunks at 0, 15 → [0-29], [15-44]
        # Sequence 2: [100-149] → chunks at 0, 15 → [100-129], [115-144]
        assert len(chunks) == 4
        assert len(sequences) == 2
        
        # Verify no chunk crosses the gap
        for chunk in chunks:
            # Each chunk should be either entirely < 50 or entirely >= 100
            assert all(f < 50 for f in chunk) or all(f >= 100 for f in chunk)
        
        # Verify all chunks are continuous
        assert verify_chunks_are_continuous(chunks)
    
    def test_overlapping_75_percent(self):
        """Test 75% overlap (stride = chunk_size / 4)."""
        indices = list(range(60))
        chunk_size = 20
        stride = 5  # 75% overlap
        
        chunks, sequences = create_continuous_chunks(indices, chunk_size=chunk_size, stride=stride)
        
        # With 75% overlap: [0-19], [5-24], [10-29], [15-34], ..., [40-59]
        # Expected: 9 chunks (start positions: 0, 5, 10, 15, 20, 25, 30, 35, 40)
        assert len(chunks) == 9
        assert chunks[0] == list(range(0, 20))
        assert chunks[1] == list(range(5, 25))
        assert chunks[-1] == list(range(40, 60))
        
        # Verify all chunks are continuous
        assert verify_chunks_are_continuous(chunks)


class TestVerifyChunksAreContinuous:
    """Test chunk verification utility."""
    
    def test_all_continuous(self):
        """Test with all continuous chunks."""
        chunks = [[0, 1, 2], [5, 6, 7], [10, 11, 12, 13]]
        assert verify_chunks_are_continuous(chunks) is True
    
    def test_with_gap_in_chunk(self):
        """Test with a gap within a chunk."""
        chunks = [[0, 1, 2], [5, 6, 8], [10, 11, 12]]  # Gap: 6→8
        assert verify_chunks_are_continuous(chunks) is False
    
    def test_single_frame_chunks(self):
        """Test with single-frame chunks (edge case)."""
        chunks = [[0], [5], [10]]
        assert verify_chunks_are_continuous(chunks) is True
    
    def test_empty_chunks(self):
        """Test with empty chunk list."""
        assert verify_chunks_are_continuous([]) is True


class TestIntegration:
    """Integration tests combining multiple functions."""
    
    def test_stage2_training_workflow(self):
        """
        Test the complete workflow used in Stage 2 training.
        
        Simulates:
        1. Loading frame indices from split
        2. Filtering by source_indices
        3. Creating continuous chunks
        4. Verifying chunk validity
        """
        # Simulate train split (609 frames)
        train_indices = list(range(609))
        
        # Simulate source_indices filtering (remove some bad frames)
        source_indices = set(range(609)) - {74, 200, 201, 202, 400}  # 5 bad frames
        filtered_indices = sorted([idx for idx in train_indices if idx in source_indices])
        
        # Create chunks (50 frames each, 2 seconds at 25fps)
        chunks, sequences = create_continuous_chunks(filtered_indices, chunk_size=50)
        
        # Verify
        assert len(chunks) > 0, "Should create at least some chunks"
        assert verify_chunks_are_continuous(chunks), "All chunks must be continuous"
        
        # Each chunk should be exactly 50 frames
        for chunk in chunks:
            assert len(chunk) == 50
        
        # Chunks should not overlap
        all_indices_in_chunks = set()
        for chunk in chunks:
            chunk_set = set(chunk)
            assert len(all_indices_in_chunks & chunk_set) == 0, "Chunks should not overlap"
            all_indices_in_chunks.update(chunk_set)
    
    def test_edge_case_single_gap(self):
        """Test edge case: single missing frame creates two sequences."""
        indices = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]  # Gap at 5
        chunks, sequences = create_continuous_chunks(indices, chunk_size=5)
        
        assert len(sequences) == 2
        assert sequences[0] == [0, 1, 2, 3, 4]
        assert sequences[1] == [6, 7, 8, 9, 10]
        
        assert len(chunks) == 2
        assert verify_chunks_are_continuous(chunks)


class TestFindAudioAwareSequences:
    """Test audio-aware sequence detection."""
    
    def test_backward_compatible_no_audio(self):
        """Test that behavior matches find_continuous_sequences when audio_presence is None."""
        indices = [0, 1, 2, 5, 6, 7, 8, 10]
        
        # Should behave exactly like find_continuous_sequences
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        result_no_audio = find_audio_aware_sequences(indices, audio_presence=None, min_length=2)
        result_visual_only = find_continuous_sequences(indices, min_length=2)
        
        assert result_no_audio == result_visual_only
    
    def test_break_at_prolonged_silence(self):
        """Test that sequences break at prolonged silence gaps."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        # Continuous visual frames: 0-8
        indices = list(range(9))
        
        # Audio: speech - long silence - speech
        audio_presence = np.array(
            [True, True, False, False, False, False, True, True, True],
            dtype=bool
        )
        
        # With max_silence_gap=2, the 4-frame silence (indices 2-5) should split the sequence
        sequences = find_audio_aware_sequences(
            indices, 
            audio_presence=audio_presence,
            min_length=2,
            max_silence_gap=2
        )
        
        # Should get 2 sequences: [0,1] and [6,7,8]
        assert len(sequences) == 2
        assert sequences[0] == [0, 1]
        assert sequences[1] == [6, 7, 8]
    
    def test_tolerate_short_silence(self):
        """Test that short silence gaps within threshold are tolerated."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        indices = list(range(10))
        
        # Audio with short silence gaps
        audio_presence = np.array(
            [True, True, False, False, True, True, False, True, True, True],
            dtype=bool
        )
        
        # With max_silence_gap=3, all gaps should be tolerated
        sequences = find_audio_aware_sequences(
            indices,
            audio_presence=audio_presence,
            min_length=5,
            max_silence_gap=3
        )
        
        # Should get 1 continuous sequence
        assert len(sequences) == 1
        assert sequences[0] == indices
    
    def test_visual_and_audio_gaps(self):
        """Test that both visual and audio gaps cause breaks."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        # Visual gap at index 5
        indices = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
        
        # Audio silence at indices 2-3 and 12-13
        audio_presence = np.zeros(15, dtype=bool)
        audio_presence[[0, 1, 4, 10, 11, 14]] = True
        
        sequences = find_audio_aware_sequences(
            indices,
            audio_presence=audio_presence,
            min_length=1,
            max_silence_gap=1
        )
        
        # Should break at visual gap (4->10) and audio gap (1->2, 11->12)
        assert len(sequences) >= 2  # At least 2 sequences due to visual/audio breaks
    
    def test_empty_input(self):
        """Test with empty input."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        sequences = find_audio_aware_sequences([], audio_presence=None)
        assert sequences == []
    
    def test_all_speech(self):
        """Test when all frames have speech."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        indices = list(range(100))
        audio_presence = np.ones(100, dtype=bool)
        
        sequences = find_audio_aware_sequences(
            indices,
            audio_presence=audio_presence,
            min_length=50
        )
        
        # Should get 1 continuous sequence
        assert len(sequences) == 1
        assert sequences[0] == indices
    
    def test_all_silence(self):
        """Test when all frames are silence."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        indices = list(range(100))
        audio_presence = np.zeros(100, dtype=bool)
        
        sequences = find_audio_aware_sequences(
            indices,
            audio_presence=audio_presence,
            min_length=10,
            max_silence_gap=200  # Very high threshold
        )
        
        # Should tolerate all silence with high threshold
        assert len(sequences) == 1


class TestSplitSequenceAtBoundaries:
    """Test audio-aware sequence splitting."""
    
    def test_no_split_short_sequence(self):
        """Test that short sequences are not split."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        sequence = list(range(100))
        audio_presence = np.ones(1000, dtype=bool)  # All speech
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=audio_presence,
            target_chunk_frames=150,
            min_subsequence_length=50
        )
        
        # Sequence is shorter than target, should not split
        assert len(result) == 1
        assert result[0] == sequence
    
    def test_split_at_silence(self):
        """Test splitting at silence boundaries."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        # Long sequence: 200 frames
        sequence = list(range(200))
        
        # Audio: speech - silence gap at 90-105 - speech
        audio_presence = np.ones(200, dtype=bool)
        audio_presence[90:106] = False  # 16-frame silence gap
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=audio_presence,
            target_chunk_frames=150,
            max_silence_gap=10,  # Gaps >10 frames are split points
            min_subsequence_length=50
        )
        
        # Should split at the silence gap
        assert len(result) == 2
        # Verify split happened roughly in the middle
        assert result[0][-1] < 105  # First part ends before silence
        assert result[1][0] >= 90   # Second part starts after silence begins
    
    def test_no_split_no_audio(self):
        """Test even splitting when no audio presence data."""
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        sequence = list(range(300))
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=None,
            target_chunk_frames=150,
            min_subsequence_length=50
        )
        
        # Should split evenly without audio awareness
        assert len(result) == 2
        assert len(result[0]) == 150
        assert len(result[1]) == 150
    
    def test_recursive_splitting(self):
        """Test that very long sequences are split recursively."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        # Very long sequence: 600 frames
        sequence = list(range(600))
        
        # Multiple silence gaps
        audio_presence = np.ones(600, dtype=bool)
        audio_presence[150:165] = False  # Gap at 150
        audio_presence[300:315] = False  # Gap at 300
        audio_presence[450:465] = False  # Gap at 450
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=audio_presence,
            target_chunk_frames=150,
            max_silence_gap=10,
            min_subsequence_length=50
        )
        
        # Should split into multiple subsequences
        assert len(result) >= 2
        # All subsequences should be within reasonable size
        for subseq in result:
            assert len(subseq) <= 200  # Not too long
            assert len(subseq) >= 50   # Not too short
    
    def test_no_good_split_points(self):
        """Test when no suitable silence gaps exist."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        # Long sequence with all speech (no silence gaps)
        sequence = list(range(250))
        audio_presence = np.ones(250, dtype=bool)
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=audio_presence,
            target_chunk_frames=150,
            max_silence_gap=10,
            min_subsequence_length=50
        )
        
        # Should fall back to even splitting
        assert len(result) >= 1
        # Total frames should be preserved
        total_frames = sum(len(subseq) for subseq in result)
        assert total_frames >= 200  # Most frames preserved (some may be lost to min_length)
    
    def test_min_subsequence_filtering(self):
        """Test that subsequences shorter than minimum are filtered."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import split_sequence_at_boundaries
        
        sequence = list(range(120))
        
        # Silence gap very early (would create tiny first subsequence)
        audio_presence = np.ones(120, dtype=bool)
        audio_presence[10:25] = False
        
        result = split_sequence_at_boundaries(
            sequence,
            audio_presence=audio_presence,
            target_chunk_frames=150,
            max_silence_gap=10,
            min_subsequence_length=50  # First part would be <50, should be filtered
        )
        
        # First part (0-9) is too short, should be filtered
        # Only second part should remain
        if len(result) == 1:
            assert result[0][0] >= 10  # Starts after the short prefix


class TestTwoStageSequenceDetection:
    """Test the two-stage approach: temporal gaps first, then audio-based splitting."""
    
    def test_temporal_gaps_before_audio_splitting(self):
        """
        Verify that temporal gaps (from failed face detection) are detected 
        before audio-based splitting is applied.
        
        This is the critical fix: we cannot allow sequences that span temporal gaps
        even if the saved image numbers are consecutive.
        """
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        # Simulate source_indices with temporal gaps
        # Original frames: [268, 269, 270, 272, 273, 274, 280, 281, 282, 283]
        # Gaps at: 271 (missing), 275-279 (missing)
        source_indices = np.array([268, 269, 270, 272, 273, 274, 280, 281, 282, 283])
        
        # STEP 1: Find temporal sequences from source_indices
        temporal_seqs = find_continuous_sequences(list(source_indices), min_length=1)
        
        # Should split at temporal gaps
        assert len(temporal_seqs) == 3
        assert temporal_seqs[0] == [268, 269, 270]
        assert temporal_seqs[1] == [272, 273, 274]
        assert temporal_seqs[2] == [280, 281, 282, 283]
        
        # STEP 2: Map to saved image indices
        saved_image_sequences = []
        for orig_seq in temporal_seqs:
            first_orig = orig_seq[0]
            last_orig = orig_seq[-1]
            
            first_idx = int(np.where(source_indices == first_orig)[0][0])
            last_idx = int(np.where(source_indices == last_orig)[0][0])
            
            saved_seq = list(range(first_idx, last_idx + 1))
            saved_image_sequences.append(saved_seq)
        
        assert len(saved_image_sequences) == 3
        assert saved_image_sequences[0] == [0, 1, 2]
        assert saved_image_sequences[1] == [3, 4, 5]
        assert saved_image_sequences[2] == [6, 7, 8, 9]
        
        # STEP 3: Apply audio splitting within each temporal sequence
        # Simulate audio: all speech for simplicity
        audio_presence = np.ones(10, dtype=bool)
        
        final_sequences = []
        for saved_seq in saved_image_sequences:
            audio_split = find_audio_aware_sequences(
                saved_seq,
                audio_presence=audio_presence,
                min_length=2,
                max_silence_gap=5
            )
            final_sequences.extend(audio_split)
        
        # Should preserve temporal boundaries
        assert len(final_sequences) == 3
        assert final_sequences[0] == [0, 1, 2]
        assert final_sequences[1] == [3, 4, 5]
        assert final_sequences[2] == [6, 7, 8, 9]
    
    def test_temporal_then_audio_splitting(self):
        """Test that both temporal and audio splitting work together."""
        import numpy as np
        from flash_lips.scripts.utils.chunking import find_audio_aware_sequences
        
        # Source indices with temporal gap
        source_indices = np.array([100, 101, 102, 110, 111, 112, 113, 114])
        # Temporal gap between 102 and 110
        
        # Find temporal sequences
        temporal_seqs = find_continuous_sequences(list(source_indices))
        assert len(temporal_seqs) == 2
        
        # Map to saved images: [0,1,2] and [3,4,5,6,7]
        saved_image_sequences = []
        for orig_seq in temporal_seqs:
            first_idx = int(np.where(source_indices == orig_seq[0])[0][0])
            last_idx = int(np.where(source_indices == orig_seq[-1])[0][0])
            saved_image_sequences.append(list(range(first_idx, last_idx + 1)))
        
        # Audio has silence gap in second sequence
        audio_presence = np.array([
            True, True, True,           # Seq 1: all speech
            True, True, False, True, True  # Seq 2: silence at index 5
        ])
        
        final_sequences = []
        for saved_seq in saved_image_sequences:
            audio_split = find_audio_aware_sequences(
                saved_seq,
                audio_presence=audio_presence,
                min_length=2,
                max_silence_gap=0  # No tolerance for silence
            )
            final_sequences.extend(audio_split)
        
        # Should have 3 sequences:
        # [0,1,2] (temporal seq 1, no audio split)
        # [3,4] (temporal seq 2, before silence)
        # [6,7] (temporal seq 2, after silence)
        assert len(final_sequences) == 3
        assert final_sequences[0] == [0, 1, 2]
        assert final_sequences[1] == [3, 4]
        assert final_sequences[2] == [6, 7]


class TestTemporalGapDetection:
    """Tests for source_indices-based temporal gap detection in chunking."""
    
    def test_merge_sequences_when_temporally_continuous(self):
        """
        Chunks should cross artificial boundaries (audio silence) when frames are
        temporally continuous in the original video.
        """
        # Two sequences split by audio silence: [0,1,2] and [3,4,5]
        # But they're actually temporally continuous in original video
        frame_indices = [0, 1, 2, 3, 4, 5]
        source_indices = np.array([268, 269, 270, 271, 272, 273])  # Continuous!
        
        chunks, sequences = create_continuous_chunks(
            frame_indices, 
            chunk_size=5,
            source_indices=source_indices
        )
        
        # Should create one sequence (merges both), and one chunk
        assert len(sequences) == 1
        assert sequences[0] == [0, 1, 2, 3, 4, 5]
        assert len(chunks) == 1
        assert chunks[0] == [0, 1, 2, 3, 4]
    
    def test_respect_temporal_gaps(self):
        """
        Chunks should NOT cross temporal gaps from face detection failures,
        even when saved image numbers are consecutive.
        """
        # Saved images [0,1,2,3,4,5] appear consecutive...
        frame_indices = [0, 1, 2, 3, 4, 5]
        # But there's a temporal gap: 270→280 (face detection failed on frames 271-279)
        source_indices = np.array([268, 269, 270, 280, 281, 282])
        
        chunks, sequences = create_continuous_chunks(
            frame_indices,
            chunk_size=5,
            min_sequence_length=3,  # Allow shorter sequences for testing
            source_indices=source_indices
        )
        
        # Should detect temporal gap at index 3 (270→280)
        assert len(sequences) == 2
        assert sequences[0] == [0, 1, 2]  # Before gap
        assert sequences[1] == [3, 4, 5]  # After gap
        
        # Can't create any chunks of size 5 (both sequences too short)
        assert len(chunks) == 0
    
    def test_chunk_crosses_audio_boundary_not_temporal_gap(self):
        """
        Real-world scenario: Multiple audio sequences that are temporally continuous
        should allow chunks to cross audio boundaries.
        """
        # Three audio sequences: [0,1,2], [3,4], [5,6,7,8,9]
        # All temporally continuous in original video
        frame_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        source_indices = np.array([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
        
        chunks, sequences = create_continuous_chunks(
            frame_indices,
            chunk_size=5,
            source_indices=source_indices
        )
        
        # Should merge into one sequence
        assert len(sequences) == 1
        assert sequences[0] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        
        # Should create multiple chunks crossing audio boundaries
        assert len(chunks) == 2
        assert chunks[0] == [0, 1, 2, 3, 4]  # Crosses [0,1,2] → [3,4]
        assert chunks[1] == [5, 6, 7, 8, 9]  # All in [5,6,7,8,9]
    
    def test_multiple_temporal_gaps(self):
        """
        Handle multiple temporal gaps correctly.
        """
        # Saved images with two temporal gaps
        frame_indices = [0, 1, 2, 5, 6, 7, 10, 11, 12]
        # source_indices shows where the temporal gaps are:
        # [0,1,2] → original frames [100,101,102] ✓ continuous
        # [5,6,7] → original frames [200,201,202] ✓ continuous
        # [10,11,12] → original frames [300,301,302] ✓ continuous
        # But gaps at 2→5 (102→200) and 7→10 (202→300)
        source_indices = np.array([
            100, 101, 102,  # indices 0-2
            -1, -1,          # indices 3-4 (not used)
            200, 201, 202,  # indices 5-7
            -1, -1,          # indices 8-9 (not used)
            300, 301, 302   # indices 10-12
        ])
        
        chunks, sequences = create_continuous_chunks(
            frame_indices,
            chunk_size=3,
            source_indices=source_indices
        )
        
        # Should find 3 separate sequences
        assert len(sequences) == 3
        assert sequences[0] == [0, 1, 2]
        assert sequences[1] == [5, 6, 7]
        assert sequences[2] == [10, 11, 12]
        
        # Can create 3 chunks (one per sequence)
        assert len(chunks) == 3
        assert chunks[0] == [0, 1, 2]
        assert chunks[1] == [5, 6, 7]
        assert chunks[2] == [10, 11, 12]
    
    def test_backward_compatibility_without_source_indices(self):
        """
        Without source_indices, should fall back to saved image continuity check.
        """
        # Gap in saved images at 2→5
        frame_indices = [0, 1, 2, 5, 6, 7, 8]
        
        # Without source_indices, detects gap at 2→5
        chunks, sequences = create_continuous_chunks(
            frame_indices,
            chunk_size=3,
            source_indices=None  # No source_indices
        )
        
        # Should split at saved image gap
        assert len(sequences) == 2
        assert sequences[0] == [0, 1, 2]
        assert sequences[1] == [5, 6, 7, 8]


