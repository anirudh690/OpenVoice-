"""
Visualization utilities for bird sound analysis.
"""

import numpy as np
from typing import Optional
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_spectrogram(
    audio: np.ndarray,
    sr: int = 22050,
    title: str = "Bird Call Spectrogram",
    save_path: Optional[str] = None
) -> None:
    """
    Plot a mel spectrogram of bird audio.

    Args:
        audio: Audio waveform
        sr: Sample rate
        title: Plot title
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(12, 4))

    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Plot
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        cmap='magma'
    )

    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_waveform(
    audio: np.ndarray,
    sr: int = 22050,
    title: str = "Bird Call Waveform",
    save_path: Optional[str] = None
) -> None:
    """
    Plot the waveform of bird audio.

    Args:
        audio: Audio waveform
        sr: Sample rate
        title: Plot title
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(12, 3))

    times = np.arange(len(audio)) / sr
    plt.plot(times, audio, color='green', linewidth=0.5)

    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_analysis(
    audio: np.ndarray,
    sr: int = 22050,
    features: dict = None,
    title: str = "Bird Call Analysis",
    save_path: Optional[str] = None
) -> None:
    """
    Create a comprehensive analysis plot.

    Args:
        audio: Audio waveform
        sr: Sample rate
        features: Optional feature dictionary
        title: Plot title
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # Waveform
    times = np.arange(len(audio)) / sr
    axes[0].plot(times, audio, color='green', linewidth=0.5)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Waveform')

    # Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    img = librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        ax=axes[1],
        cmap='magma'
    )
    fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
    axes[1].set_title('Mel Spectrogram')

    # Pitch contour
    if features and 'pitch' in features:
        pitch = features['pitch']
        pitch_times = np.linspace(0, len(audio) / sr, len(pitch))
        axes[2].plot(pitch_times, pitch, color='blue', linewidth=1)
        axes[2].set_xlabel('Time (s)')
        axes[2].set_ylabel('Frequency (Hz)')
        axes[2].set_title('Pitch Contour')
    else:
        # Compute pitch if not provided
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_contour = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch_contour.append(pitches[index, t])

        pitch_times = np.linspace(0, len(audio) / sr, len(pitch_contour))
        axes[2].plot(pitch_times, pitch_contour, color='blue', linewidth=1)
        axes[2].set_xlabel('Time (s)')
        axes[2].set_ylabel('Frequency (Hz)')
        axes[2].set_title('Pitch Contour')

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
