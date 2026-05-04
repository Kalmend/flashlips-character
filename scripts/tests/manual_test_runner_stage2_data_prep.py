"""
Interactive viewer for audio-aware sequences.

Allows clicking through sequences to:
1. View the frames in each sequence
2. Listen to the corresponding audio
3. Check audio quality and sequence boundaries
"""

import json
import numpy as np
from pathlib import Path
import argparse
import cv2
import sounddevice as sd

_ROOT = Path(__file__).parents[2]  # flash_lips/


class SequenceViewer:
    def __init__(self, character_name: str, speed: float = 1.0):
        """Initialize the sequence viewer."""
        self.character_name = character_name
        self.speed = speed
        self.character_path = _ROOT / "data/characters" / character_name
        self.stage2_dir = self.character_path / "stage2"
        
        # Load sequences debug data
        sequences_path = self.stage2_dir / "sequences_debug.json"
        if not sequences_path.exists():
            raise FileNotFoundError(
                f"{sequences_path} not found. "
                "Run Stage 2 preprocessing first to generate sequences_debug.json"
            )
        
        print(f"Loading sequences from {sequences_path}...")
        with open(sequences_path) as f:
            data = json.load(f)
        
        self.sequences = data['sequences']
        self.source_indices = np.array(data['source_indices'])
        self.audio_presence = np.array(data['audio_presence'])
        
        # Load audio waveform
        audio_path = self.character_path / "audio" / "waveform_16khz.npy"
        if not audio_path.exists():
            raise FileNotFoundError(f"{audio_path} not found")
        
        print(f"Loading audio from {audio_path}...")
        self.audio_waveform = np.load(audio_path)  # Shape: (N_frames, samples_per_frame)
        
        # Calculate actual FPS from audio segment size
        # audio is at 16kHz, so fps = sample_rate / samples_per_frame
        samples_per_frame = self.audio_waveform.shape[1]
        self.fps = 16000 / samples_per_frame
        
        self.frames_dir = self.character_path / "frames"
        
        self.current_seq_idx = 0
        
        print(f"\nLoaded {len(self.sequences)} sequences")
        print(f"Total frames: {sum(len(seq) for seq in self.sequences)}")
        print(f"Audio shape: {self.audio_waveform.shape}")
        print(f"Detected FPS: {self.fps:.2f} fps ({samples_per_frame} samples/frame @ 16kHz)")
        print(f"Playback speed: {self.speed}x")
        print(f"\nControls:")
        print("  n/SPACE - Next sequence (or skip during playback)")
        print("  p/BACKSPACE - Previous sequence")
        print("  s - Show static frames only (no playback)")
        print("  q/ESC - Quit")
    
    def get_sequence_info(self, seq_idx: int) -> dict:
        """Get detailed info about a sequence."""
        seq = self.sequences[seq_idx]
        
        # Saved image range
        saved_start = seq[0]
        saved_end = seq[-1]
        
        # Original frame range
        original_start = self.source_indices[saved_start]
        original_end = self.source_indices[saved_end]
        
        # Audio info
        audio_frames = self.audio_presence[seq]
        speech_frames = np.sum(audio_frames)
        silence_frames = len(audio_frames) - speech_frames
        
        # Check temporal continuity
        is_temporally_continuous = True
        for i in range(len(seq) - 1):
            curr_orig = self.source_indices[seq[i]]
            next_orig = self.source_indices[seq[i + 1]]
            if next_orig != curr_orig + 1:
                is_temporally_continuous = False
                break
        
        # Check if adjacent to previous sequence
        adjacent_to_prev = False
        if seq_idx > 0:
            prev_seq = self.sequences[seq_idx - 1]
            prev_last = prev_seq[-1]
            curr_first = seq[0]
            if curr_first == prev_last + 1:
                prev_last_orig = self.source_indices[prev_last]
                curr_first_orig = self.source_indices[curr_first]
                adjacent_to_prev = (curr_first_orig == prev_last_orig + 1)
        
        return {
            'length': len(seq),
            'saved_range': (saved_start, saved_end),
            'original_range': (original_start, original_end),
            'speech_frames': speech_frames,
            'silence_frames': silence_frames,
            'speech_ratio': speech_frames / len(seq) if len(seq) > 0 else 0,
            'is_temporally_continuous': is_temporally_continuous,
            'adjacent_to_prev': adjacent_to_prev
        }
    
    def play_audio_for_sequence(self, seq_idx: int):
        """Play audio for the given sequence."""
        seq = self.sequences[seq_idx]
        
        # Extract audio samples for this sequence
        audio_samples = self.audio_waveform[seq].flatten()
        
        print(f"\n🔊 Playing audio for sequence {seq_idx + 1}/{len(self.sequences)} ({len(audio_samples)} samples)...")
        
        # Play at 16kHz
        sd.play(audio_samples, samplerate=16000)
        sd.wait()
        
        print("✓ Audio playback complete")
    
    def show_sequence(self, seq_idx: int, play_video: bool = True):
        """Display frames for a sequence, optionally playing as video with audio."""
        if seq_idx < 0 or seq_idx >= len(self.sequences):
            return
        
        seq = self.sequences[seq_idx]
        info = self.get_sequence_info(seq_idx)
        
        print(f"\n{'='*80}")
        print(f"SEQUENCE {seq_idx + 1} / {len(self.sequences)}")
        print(f"{'='*80}")
        print(f"Length: {info['length']} frames")
        print(f"Saved images: [{info['saved_range'][0]}..{info['saved_range'][1]}]")
        print(f"Original frames: [{info['original_range'][0]}..{info['original_range'][1]}]")
        print(f"Audio: {info['speech_frames']} speech / {info['silence_frames']} silence ({info['speech_ratio']*100:.1f}% speech)")
        print(f"Temporally continuous: {'✓' if info['is_temporally_continuous'] else '✗'}")
        
        if info['adjacent_to_prev']:
            print(f"⚠️  ADJACENT TO PREVIOUS - Could have been merged!")
        
        if play_video:
            # Play sequence as video with audio
            print(f"🎬 Playing video with audio...")
            
            # Extract audio for this sequence
            audio_samples = self.audio_waveform[seq].flatten()
            
            # Debug: Check audio stats
            print(f"   Audio samples: {len(audio_samples)}, range: [{audio_samples.min():.3f}, {audio_samples.max():.3f}]")
            
            # NOTE: Ensure audio is contiguous and normalized for playback
            # This is for the viewer only - training code uses np.concatenate which
            # already creates contiguous arrays. Any crackling here is due to
            # sounddevice buffer issues during cv2.waitKey blocking, NOT a data issue.
            audio_samples = np.ascontiguousarray(audio_samples, dtype=np.float32)
            
            # Clip to valid range [-1, 1] to prevent crackling
            audio_samples = np.clip(audio_samples, -1.0, 1.0)
            
            # Start audio playback in background with larger blocksize to reduce underruns
            # Adjust sample rate by speed multiplier for pitch-preserved speed change
            sd.play(audio_samples, samplerate=int(16000 * self.speed), blocksize=2048)
            
            # Display frames synchronized to detected FPS from audio, adjusted by speed
            frame_duration_ms = int(1000 / self.fps / self.speed)
            
            for frame_idx in seq:
                frame_path = self.frames_dir / f"{frame_idx:06d}.png"
                if frame_path.exists():
                    frame = cv2.imread(str(frame_path))
                    if frame is not None:
                        # Add text overlay
                        text = f"Seq {seq_idx + 1}/{len(self.sequences)}: Frame {frame_idx} ({info['speech_ratio']*100:.0f}% speech)"
                        frame_display = frame.copy()
                        cv2.putText(frame_display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.7, (0, 255, 0), 2)
                        
                        cv2.imshow('Sequence Viewer', frame_display)
                        
                        # Wait for frame duration (and check for key press)
                        key = cv2.waitKey(frame_duration_ms) & 0xFF
                        if key == ord('q') or key == 27:  # Allow quitting during playback
                            sd.stop()
                            return 'quit'
                        elif key == ord(' ') or key == ord('n'):  # Skip to next sequence
                            sd.stop()
                            return 'next'
                        elif key == ord('p'):  # Go to previous sequence
                            sd.stop()
                            return 'prev'
            
            # Wait for audio to finish
            sd.wait()
            print("✓ Playback complete")
        else:
            # Static display mode - show first, middle, and last frame
            indices_to_show = [seq[0]]
            if len(seq) > 1:
                indices_to_show.append(seq[len(seq) // 2])
                indices_to_show.append(seq[-1])
            
            frames_to_display = []
            for idx in indices_to_show:
                frame_path = self.frames_dir / f"{idx:06d}.png"
                if frame_path.exists():
                    frame = cv2.imread(str(frame_path))
                    if frame is not None:
                        frames_to_display.append(frame)
            
            if frames_to_display:
                # Concatenate horizontally
                display = cv2.hconcat(frames_to_display)
                
                # Add text overlay
                text = f"Seq {seq_idx + 1}/{len(self.sequences)}: {info['length']} frames, {info['speech_ratio']*100:.0f}% speech"
                cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 0), 2)
                
                cv2.imshow('Sequence Viewer', display)
        
        return None
    
    def run(self):
        """Run the interactive viewer."""
        # Create named window and position it at a visible location
        cv2.namedWindow('Sequence Viewer', cv2.WINDOW_NORMAL)
        cv2.moveWindow('Sequence Viewer', 100, 100)
        
        while True:
            # Play video with audio by default
            result = self.show_sequence(self.current_seq_idx, play_video=True)
            
            if result == 'quit':
                break
            elif result == 'next':
                self.current_seq_idx = min(self.current_seq_idx + 1, len(self.sequences) - 1)
                continue
            elif result == 'prev':
                self.current_seq_idx = max(self.current_seq_idx - 1, 0)
                continue
            
            # After playback, wait for command
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('n') or key == ord(' '):  # n or SPACE
                self.current_seq_idx = min(self.current_seq_idx + 1, len(self.sequences) - 1)
            elif key == ord('p') or key == 8:  # p or BACKSPACE
                self.current_seq_idx = max(self.current_seq_idx - 1, 0)
            elif key == ord('s'):  # Show static frames
                self.show_sequence(self.current_seq_idx, play_video=False)
                cv2.waitKey(0)  # Wait for any key
        
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View and listen to audio-aware sequences")
    parser.add_argument(
        "--character",
        default="test_character",
        help="Character name to view"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (e.g., 0.5 for half speed, 2.0 for double speed)"
    )
    
    args = parser.parse_args()
    
    try:
        viewer = SequenceViewer(args.character, speed=args.speed)
        viewer.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
