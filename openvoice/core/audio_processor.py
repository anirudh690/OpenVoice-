"""
Audio Processor Module
Handles audio capture, loading, and preprocessing for bird sound analysis.
"""

import io
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union
import librosa
import soundfile as sf


class AudioProcessor:
    """Process and prepare bird audio recordings for AI analysis."""

    DEFAULT_SAMPLE_RATE = 22050
    DEFAULT_DURATION = 10  # seconds

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE):
        self.sample_rate = sample_rate

    def load_audio(
        self,
        file_path: Union[str, Path],
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Load an audio file and return the waveform.

        Args:
            file_path: Path to the audio file
            duration: Optional max duration in seconds

        Returns:
            Tuple of (audio waveform, sample rate)
        """
        audio, sr = librosa.load(
            file_path,
            sr=self.sample_rate,
            duration=duration
        )
        return audio, sr

    def load_audio_bytes(
        self,
        audio_bytes: bytes,
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio from bytes (for uploaded files).

        Args:
            audio_bytes: Raw audio file bytes
            duration: Optional max duration in seconds

        Returns:
            Tuple of (audio waveform, sample rate)
        """
        audio_io = io.BytesIO(audio_bytes)
        audio, sr = librosa.load(
            audio_io,
            sr=self.sample_rate,
            duration=duration
        )
        return audio, sr

    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def remove_silence(
        self,
        audio: np.ndarray,
        top_db: int = 30
    ) -> np.ndarray:
        """Remove silent portions from the audio."""
        intervals = librosa.effects.split(audio, top_db=top_db)
        if len(intervals) == 0:
            return audio

        non_silent = []
        for start, end in intervals:
            non_silent.append(audio[start:end])

        return np.concatenate(non_silent) if non_silent else audio

    def segment_audio(
        self,
        audio: np.ndarray,
        segment_duration: float = 3.0,
        overlap: float = 0.5
    ) -> list[np.ndarray]:
        """
        Segment audio into overlapping chunks for analysis.

        Args:
            audio: Audio waveform
            segment_duration: Duration of each segment in seconds
            overlap: Overlap ratio between segments (0-1)

        Returns:
            List of audio segments
        """
        segment_samples = int(segment_duration * self.sample_rate)
        hop_samples = int(segment_samples * (1 - overlap))

        segments = []
        for start in range(0, len(audio) - segment_samples + 1, hop_samples):
            segment = audio[start:start + segment_samples]
            segments.append(segment)

        return segments

    def detect_bird_calls(
        self,
        audio: np.ndarray,
        threshold: float = 0.1
    ) -> list[Tuple[int, int]]:
        """
        Detect potential bird call regions in audio.

        Args:
            audio: Audio waveform
            threshold: Energy threshold for detection

        Returns:
            List of (start, end) sample indices for detected calls
        """
        # Compute short-time energy
        frame_length = int(0.025 * self.sample_rate)  # 25ms frames
        hop_length = int(0.010 * self.sample_rate)    # 10ms hop

        energy = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]

        # Normalize energy
        energy = energy / (np.max(energy) + 1e-8)

        # Find regions above threshold
        above_threshold = energy > threshold

        # Convert to sample indices
        regions = []
        in_region = False
        start_frame = 0

        for i, is_above in enumerate(above_threshold):
            if is_above and not in_region:
                start_frame = i
                in_region = True
            elif not is_above and in_region:
                start_sample = start_frame * hop_length
                end_sample = i * hop_length
                regions.append((start_sample, end_sample))
                in_region = False

        # Handle case where audio ends during a region
        if in_region:
            regions.append((start_frame * hop_length, len(audio)))

        return regions

    def save_audio(
        self,
        audio: np.ndarray,
        file_path: Union[str, Path],
        sample_rate: Optional[int] = None
    ) -> None:
        """Save audio waveform to file."""
        sr = sample_rate or self.sample_rate
        sf.write(file_path, audio, sr)
