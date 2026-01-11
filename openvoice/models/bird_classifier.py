"""
Bird Species Classifier
AI model to identify bird species from their calls.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class BirdSoundCNN(nn.Module):
    """Convolutional Neural Network for bird call classification."""

    def __init__(self, num_classes: int = 100, input_channels: int = 1):
        super().__init__()

        # Convolutional layers for spectrogram analysis
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv blocks
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))

        # Adaptive pooling
        x = self.adaptive_pool(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)

        return x

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get the embedding before final classification layer."""
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


class BirdClassifier:
    """
    Bird Species Classifier using deep learning.

    Identifies bird species from audio spectrograms.
    """

    # Common bird species for demo (expandable)
    DEFAULT_SPECIES = [
        "American Robin", "Blue Jay", "Cardinal", "Crow",
        "Dove", "Eagle", "Finch", "Hawk", "Hummingbird",
        "Mockingbird", "Owl", "Parrot", "Peacock", "Pelican",
        "Robin", "Sparrow", "Starling", "Swallow", "Woodpecker",
        "Wren", "Unknown"
    ]

    def __init__(
        self,
        species_list: Optional[List[str]] = None,
        model_path: Optional[Path] = None,
        device: Optional[str] = None
    ):
        self.species = species_list or self.DEFAULT_SPECIES
        self.num_classes = len(self.species)

        # Set device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize model
        self.model = BirdSoundCNN(num_classes=self.num_classes)
        self.model.to(self.device)

        # Load pretrained weights if available
        if model_path and model_path.exists():
            self.load_model(model_path)

        self.model.eval()

    def preprocess_spectrogram(self, mel_spec: np.ndarray) -> torch.Tensor:
        """Prepare mel spectrogram for model input."""
        # Ensure correct shape: (batch, channel, height, width)
        if mel_spec.ndim == 2:
            mel_spec = mel_spec[np.newaxis, np.newaxis, :, :]
        elif mel_spec.ndim == 3:
            mel_spec = mel_spec[np.newaxis, :, :, :]

        # Convert to tensor
        tensor = torch.from_numpy(mel_spec).float()

        # Normalize
        tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)

        return tensor.to(self.device)

    def predict(self, mel_spec: np.ndarray) -> Dict[str, float]:
        """
        Predict bird species from mel spectrogram.

        Args:
            mel_spec: Mel spectrogram array

        Returns:
            Dictionary mapping species names to confidence scores
        """
        with torch.no_grad():
            input_tensor = self.preprocess_spectrogram(mel_spec)
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)[0]

        # Create results dictionary
        results = {}
        for i, species in enumerate(self.species):
            results[species] = float(probs[i])

        # Sort by probability
        return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

    def predict_top_k(
        self,
        mel_spec: np.ndarray,
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """Get top-k predictions."""
        predictions = self.predict(mel_spec)
        return list(predictions.items())[:k]

    def get_embedding(self, mel_spec: np.ndarray) -> np.ndarray:
        """Get embedding vector for the audio."""
        with torch.no_grad():
            input_tensor = self.preprocess_spectrogram(mel_spec)
            embedding = self.model.get_embedding(input_tensor)
            return embedding.cpu().numpy()[0]

    def save_model(self, path: Path) -> None:
        """Save model weights."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'species': self.species
        }, path)

    def load_model(self, path: Path) -> None:
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'species' in checkpoint:
            self.species = checkpoint['species']
