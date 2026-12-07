#!/usr/bin/env python3
"""
Real data integration test for character data preparation pipeline.

This script tests the full pipeline on actual video data WITHOUT mocks.
Use this to verify the pipeline works end-to-end with real InsightFace
face detection and librosa audio processing.

Usage:
    python -m flash_lips.scripts.tests.test_real_data path/to/video.mp4
    
    # With options
    python -m flash_lips.scripts.tests.test_real_data path/to/video.mp4 \
        --max-frames 100 \
        --character-name test_real \
        --keep-output

Requirements:
    - Video file with clear face visibility
    - Audio track (for mel extraction test)
    - InsightFace model (downloads automatically on first run)
"""

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parents[2]  # flash_lips/

import cv2
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_face_extraction_real(video_path: str, max_frames: int = 10) -> dict:
    """Test face extraction on real video frames."""
    from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
    
    logger.info("=" * 60)
    logger.info("TEST: Face Extraction (Real InsightFace)")
    logger.info("=" * 60)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    extractor = FaceExtractor(target_size=256)
    
    results = {
        "total": 0,
        "success": 0,
        "failed": 0,
        "confidences": [],
        "has_landmarks": 0,
    }
    
    frame_idx = 0
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = extractor.extract(frame)
        results["total"] += 1
        
        if result.success:
            results["success"] += 1
            results["confidences"].append(result.confidence)
            if result.landmarks is not None:
                results["has_landmarks"] += 1
            
            # Visual check: save first successful extraction
            if results["success"] == 1:
                output_path = _ROOT / "output/tests/test_real_data"
                output_path.mkdir(parents=True, exist_ok=True)
                output_path = output_path / "face_extraction_sample.png"
                cv2.imwrite(str(output_path), result.face_crop)
                logger.info(f"  Saved sample face crop to: {output_path}")
        else:
            results["failed"] += 1
        
        frame_idx += 1
    
    cap.release()
    
    success_rate = results["success"] / results["total"] if results["total"] > 0 else 0
    avg_confidence = np.mean(results["confidences"]) if results["confidences"] else 0
    
    logger.info(f"  Frames tested: {results['total']}")
    logger.info(f"  Success: {results['success']} ({success_rate:.1%})")
    logger.info(f"  Failed: {results['failed']}")
    logger.info(f"  Avg confidence: {avg_confidence:.3f}")
    logger.info(f"  With landmarks: {results['has_landmarks']}")
    
    # Assertions
    assert results["total"] > 0, "No frames processed"
    assert success_rate >= 0.5, f"Success rate too low: {success_rate:.1%} (expected >= 50%)"
    
    logger.info("  ✅ PASSED")
    return results


def test_audio_extraction_real(video_path: str) -> dict:
    """Test audio/mel extraction on real video."""
    from flash_lips.scripts.preprocessing.audio_features import MelExtractor
    
    logger.info("=" * 60)
    logger.info("TEST: Audio/Mel Extraction (Real librosa)")
    logger.info("=" * 60)
    
    extractor = MelExtractor(n_mels=80, sample_rate=16000)
    result = extractor.extract_from_video(video_path, target_fps=25.0)
    
    logger.info(f"  Success: {result.success}")
    if result.success:
        logger.info(f"  Mel shape: {result.mel_features.shape}")
        logger.info(f"  Duration: {result.duration_seconds:.2f}s")
        logger.info(f"  Value range: [{result.mel_features.min():.3f}, {result.mel_features.max():.3f}]")
        
        # Assertions
        assert result.mel_features.shape[1] == 80, f"Expected 80 mels, got {result.mel_features.shape[1]}"
        assert result.mel_features.min() >= 0.0, "Mel values should be >= 0 (normalized)"
        assert result.mel_features.max() <= 1.0, "Mel values should be <= 1 (normalized)"
        assert result.duration_seconds > 0, "Duration should be positive"
        
        logger.info("  ✅ PASSED")
    else:
        logger.error(f"  Error: {result.error_message}")
        raise AssertionError(f"Audio extraction failed: {result.error_message}")
    
    return {
        "shape": result.mel_features.shape,
        "duration": result.duration_seconds,
        "min": float(result.mel_features.min()),
        "max": float(result.mel_features.max()),
    }


def test_full_pipeline_real(
    video_path: str,
    character_name: str = "real_test",
    max_frames: int = 100,
    keep_output: bool = False,
) -> dict:
    """Test the full pipeline on real data."""
    from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
    
    logger.info("=" * 60)
    logger.info("TEST: Full Pipeline (Real Data)")
    logger.info("=" * 60)
    
    output_dir = _ROOT / "data/characters"
    
    # Clean up any previous test output
    test_output = output_dir / character_name
    if test_output.exists():
        shutil.rmtree(test_output)
    
    try:
        pipeline = CharacterDataPipeline(
            character_name=character_name,
            output_dir=str(output_dir),
        )
        
        # Process video
        logger.info(f"  Processing video (max {max_frames} frames)...")
        start_time = time.time()
        stats = pipeline.process_video(video_path, max_frames=max_frames)
        processing_time = time.time() - start_time
        
        logger.info(f"  Processed: {stats.processed_frames} frames")
        logger.info(f"  Failed: {stats.failed_frames} frames")
        logger.info(f"  Success rate: {stats.success_rate:.1%}")
        logger.info(f"  Processing time: {processing_time:.1f}s")
        logger.info(f"  Speed: {stats.processed_frames / processing_time:.1f} frames/sec")
        
        # Create splits: ten segments over this short clip, no gap
        if stats.processed_frames >= 10:
            logger.info("  Creating train/val/test splits...")
            train, val, test = pipeline.create_train_val_split(
                segment_seconds=stats.processed_frames / (10 * pipeline.target_fps),
                gap_seconds=0.0,
            )
            logger.info(f"  Splits: train={len(train)}, val={len(val)}, test={len(test)}")
        
        # Select references from the training split
        if stats.processed_frames >= 10:
            n_refs = min(10, len(train))
            logger.info(f"  Selecting {n_refs} reference frames...")
            refs = pipeline.select_reference_pool(n_references=n_refs)
            logger.info(f"  Selected {len(refs)} references")
        
        # Save metadata
        logger.info("  Saving metadata...")
        pipeline.save_metadata()
        
        # Validate output
        logger.info("  Validating output...")
        validation = pipeline.validate_output()
        
        logger.info(f"  Validation: {'PASSED' if validation['valid'] else 'FAILED'}")
        for key, value in validation['stats'].items():
            logger.info(f"    {key}: {value}")
        
        if validation['issues']:
            logger.warning("  Issues found:")
            for issue in validation['issues']:
                logger.warning(f"    - {issue}")
        
        # Assertions
        assert stats.processed_frames > 0, "No frames were processed"
        assert stats.success_rate >= 0.5, f"Success rate too low: {stats.success_rate:.1%}"
        
        # Check frame/mel/landmark alignment
        mel = pipeline.get_mel_features()
        landmarks = pipeline.get_landmarks()
        n_frames = len(list(pipeline.frames_dir.glob("*.png")))
        
        logger.info(f"  Alignment check:")
        logger.info(f"    Frames: {n_frames}")
        logger.info(f"    Mel features: {mel.shape[0] if mel is not None else 'None'}")
        logger.info(f"    Landmarks: {landmarks.shape[0] if landmarks is not None else 'None'}")
        
        if mel is not None:
            assert mel.shape[0] == n_frames, f"Mel/frame mismatch: {mel.shape[0]} vs {n_frames}"
        if landmarks is not None:
            assert landmarks.shape[0] == n_frames, f"Landmarks/frame mismatch: {landmarks.shape[0]} vs {n_frames}"
        
        logger.info("  ✅ PASSED")
        
        return {
            "processed_frames": stats.processed_frames,
            "failed_frames": stats.failed_frames,
            "success_rate": stats.success_rate,
            "processing_time": processing_time,
            "validation": validation,
        }
        
    finally:
        # Cleanup unless user wants to keep output
        if not keep_output and test_output.exists():
            logger.info(f"  Cleaning up test output: {test_output}")
            shutil.rmtree(test_output)


def test_visual_inspection(video_path: str, output_dir: str = "test_visual_output"):
    """Generate visual outputs for manual inspection."""
    from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
    
    logger.info("=" * 60)
    logger.info("TEST: Visual Inspection Outputs")
    logger.info("=" * 60)
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    extractor = FaceExtractor(target_size=256)
    
    # Extract 5 frames spread across the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = [int(i * total_frames / 5) for i in range(5)]
    
    for i, target_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        
        result = extractor.extract(frame)
        
        if result.success:
            # Save face crop
            crop_path = output_path / f"face_crop_{i:02d}.png"
            cv2.imwrite(str(crop_path), result.face_crop)
            
            # Draw landmarks on crop if available
            if result.landmarks is not None:
                crop_with_landmarks = result.face_crop.copy()
                for lm in result.landmarks:
                    x, y = int(lm[0]), int(lm[1])
                    if 0 <= x < 256 and 0 <= y < 256:
                        cv2.circle(crop_with_landmarks, (x, y), 2, (0, 255, 0), -1)
                landmarks_path = output_path / f"face_landmarks_{i:02d}.png"
                cv2.imwrite(str(landmarks_path), crop_with_landmarks)
            
            logger.info(f"  Frame {target_idx}: saved to {crop_path}")
        else:
            logger.warning(f"  Frame {target_idx}: face extraction failed")
    
    cap.release()
    
    logger.info(f"  Visual outputs saved to: {output_path}/")
    logger.info("  ✅ Manual inspection required - check the images")


def main():
    parser = argparse.ArgumentParser(
        description="Test data preparation pipeline on real video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "video_path",
        type=str,
        help="Path to test video file"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum frames to process (default: 100)"
    )
    parser.add_argument(
        "--character-name",
        type=str,
        default="real_test",
        help="Character name for test output (default: real_test)"
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="Keep test output directory after completion"
    )
    parser.add_argument(
        "--skip-face",
        action="store_true",
        help="Skip face extraction test"
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Skip audio extraction test"
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip full pipeline test"
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Generate visual outputs for manual inspection"
    )
    
    args = parser.parse_args()
    
    # Verify video exists
    if not Path(args.video_path).exists():
        logger.error(f"Video not found: {args.video_path}")
        sys.exit(1)
    
    logger.info(f"Testing with video: {args.video_path}")
    logger.info(f"Max frames: {args.max_frames}")
    logger.info("")
    
    all_passed = True
    results = {}
    
    try:
        # Test 1: Face extraction
        if not args.skip_face:
            try:
                results["face_extraction"] = test_face_extraction_real(
                    args.video_path, 
                    max_frames=min(10, args.max_frames)
                )
            except Exception as e:
                logger.error(f"Face extraction test FAILED: {e}")
                all_passed = False
            logger.info("")
        
        # Test 2: Audio extraction
        if not args.skip_audio:
            try:
                results["audio_extraction"] = test_audio_extraction_real(args.video_path)
            except Exception as e:
                logger.error(f"Audio extraction test FAILED: {e}")
                all_passed = False
            logger.info("")
        
        # Test 3: Full pipeline
        if not args.skip_pipeline:
            try:
                results["full_pipeline"] = test_full_pipeline_real(
                    args.video_path,
                    character_name=args.character_name,
                    max_frames=args.max_frames,
                    keep_output=args.keep_output,
                )
            except Exception as e:
                logger.error(f"Full pipeline test FAILED: {e}")
                all_passed = False
            logger.info("")
        
        # Test 4: Visual inspection (optional)
        if args.visual:
            try:
                test_visual_inspection(args.video_path)
            except Exception as e:
                logger.error(f"Visual inspection test FAILED: {e}")
                all_passed = False
            logger.info("")
        
    except KeyboardInterrupt:
        logger.info("\nTest interrupted by user")
        sys.exit(1)
    
    # Summary
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    
    if all_passed:
        logger.info("✅ ALL TESTS PASSED")
        logger.info("")
        logger.info("The data preparation pipeline is working correctly on real data.")
        if args.keep_output:
            logger.info(f"Test output kept at: flash_lips/data/characters/{args.character_name}/")
        sys.exit(0)
    else:
        logger.error("❌ SOME TESTS FAILED")
        logger.info("")
        logger.info("Check the error messages above for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
