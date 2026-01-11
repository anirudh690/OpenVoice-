"""
Feature Extractor Module
Extract acoustic features from bird sounds for AI analysis.
"""

import numpy as np
from typing import Dict, Optional
import librosa


class FeatureExtractor:
    """Extract acoustic features from bird audio for pattern recognition."""

    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate

    def extract_all_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive acoustic features for bird sound analysis.

        Args:
            audio: Audio waveform

        Returns:
            Dictionary of feature arrays
        """
        features = {}

        # Spectral features
        features['mel_spectrogram'] = self.extract_mel_spectrogram(audio)
        features['mfcc'] = self.extract_mfcc(audio)
        features['spectral_centroid'] = self.extract_spectral_centroid(audio)
        features['spectral_bandwidth'] = self.extract_spectral_bandwidth(audio)
        features['spectral_rolloff'] = self.extract_spectral_rolloff(audio)

        # Temporal features
        features['zero_crossing_rate'] = self.extract_zero_crossing_rate(audio)
        features['rms_energy'] = self.extract_rms_energy(audio)

        # Pitch features (important for bird calls)
        features['pitch'] = self.extract_pitch(audio)

        # Chroma features (harmonic content)
        features['chroma'] = self.extract_chroma(audio)

        return features

    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> np.ndarray:
        """Extract mel spectrogram - great for bird call patterns."""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        # Convert to log scale
        return librosa.power_to_db(mel_spec, ref=np.max)

    def extract_mfcc(
        self,
        audio: np.ndarray,
        n_mfcc: int = 20
    ) -> np.ndarray:
        """Extract MFCCs - captures timbral texture of bird calls."""
        return librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc
        )

    def extract_spectral_centroid(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral centroid - indicates 'brightness' of sound."""
        return librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sample_rate
        )[0]

    def extract_spectral_bandwidth(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral bandwidth - indicates spread of frequencies."""
        return librosa.feature.spectral_bandwidth(
            y=audio,
            sr=self.sample_rate
        )[0]

    def extract_spectral_rolloff(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral rolloff - frequency below which 85% of energy exists."""
        return librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sample_rate
        )[0]

    def extract_zero_crossing_rate(self, audio: np.ndarray) -> np.ndarray:
        """Extract zero crossing rate - indicates noisiness/pitch."""
        return librosa.feature.zero_crossing_rate(audio)[0]

    def extract_rms_energy(self, audio: np.ndarray) -> np.ndarray:
        """Extract RMS energy - indicates loudness over time."""
        return librosa.feature.rms(y=audio)[0]

    def extract_pitch(
        self,
        audio: np.ndarray,
        fmin: float = 100,
        fmax: float = 10000
    ) -> np.ndarray:
        """
        Extract pitch contour - crucial for bird call identification.
        Bird calls typically range from 1kHz to 10kHz.
        """
        pitches, magnitudes = librosa.piptrack(
            y=audio,
            sr=self.sample_rate,
            fmin=fmin,
            fmax=fmax
        )

        # Get the pitch with highest magnitude at each time step
        pitch_contour = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch_contour.append(pitches[index, t])

        return np.array(pitch_contour)

    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma features - harmonic content of bird calls."""
        return librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate
        )

    def compute_feature_statistics(
        self,
        features: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute statistical summaries of features for classification.

        Returns a flat dictionary of feature statistics.
        """
        stats = {}

        for name, feature in features.items():
            if feature.ndim == 1:
                data = feature
            else:
                # Flatten 2D features by taking mean across frequency axis
                data = np.mean(feature, axis=0) if feature.shape[0] < feature.shape[1] else np.mean(feature, axis=1)

            stats[f'{name}_mean'] = float(np.mean(data))
            stats[f'{name}_std'] = float(np.std(data))
            stats[f'{name}_min'] = float(np.min(data))
            stats[f'{name}_max'] = float(np.max(data))
            stats[f'{name}_median'] = float(np.median(data))

        return stats

    def extract_embedding(self, audio: np.ndarray) -> np.ndarray:
        """
        Create a fixed-size embedding vector for the audio.
        Useful for similarity comparison between bird calls.
        """
        features = self.extract_all_features(audio)
        stats = self.compute_feature_statistics(features)

        # Create embedding vector from statistics
        embedding = np.array(list(stats.values()))

        # Normalize embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding
