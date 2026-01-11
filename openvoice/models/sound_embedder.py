"""
Sound Embedder Module
Creates vector embeddings from bird sounds using transformer models.
"""

import numpy as np
from typing import List, Optional
from pathlib import Path
import torch
import torch.nn as nn


class AudioTransformerEncoder(nn.Module):
    """Transformer encoder for audio feature sequences."""

    def __init__(
        self,
        input_dim: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_projection = nn.Linear(d_model, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)

        Returns:
            Embedding tensor of shape (batch, d_model)
        """
        # Project to model dimension
        x = self.input_projection(x)

        # Add positional encoding could be added here

        # Transform
        x = self.transformer_encoder(x)

        # Global average pooling over sequence
        x = torch.mean(x, dim=1)

        # Final projection
        x = self.output_projection(x)

        return x


class SoundEmbedder:
    """
    Creates semantic embeddings from bird sounds.

    These embeddings capture the "meaning" of sounds in a way that
    similar sounds have similar embeddings.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        model_path: Optional[Path] = None,
        device: Optional[str] = None
    ):
        self.embedding_dim = embedding_dim

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = AudioTransformerEncoder(d_model=embedding_dim)
        self.model.to(self.device)

        if model_path and model_path.exists():
            self.load_model(model_path)

        self.model.eval()

    def embed_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Create embedding from mel spectrogram.

        Args:
            mel_spec: Mel spectrogram of shape (n_mels, time_frames)

        Returns:
            Embedding vector of shape (embedding_dim,)
        """
        with torch.no_grad():
            # Transpose to (time_frames, n_mels) for sequence processing
            if mel_spec.ndim == 2:
                mel_spec = mel_spec.T

            # Add batch dimension: (1, seq_len, features)
            tensor = torch.from_numpy(mel_spec).float().unsqueeze(0)
            tensor = tensor.to(self.device)

            # Get embedding
            embedding = self.model(tensor)

            return embedding.cpu().numpy()[0]

    def embed_batch(self, spectrograms: List[np.ndarray]) -> np.ndarray:
        """
        Create embeddings for a batch of spectrograms.

        Args:
            spectrograms: List of mel spectrograms

        Returns:
            Embeddings array of shape (n_samples, embedding_dim)
        """
        embeddings = []

        for spec in spectrograms:
            emb = self.embed_spectrogram(spec)
            embeddings.append(emb)

        return np.stack(embeddings)

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))

    def find_similar(
        self,
        query_embedding: np.ndarray,
        embeddings_db: np.ndarray,
        top_k: int = 5
    ) -> List[tuple]:
        """
        Find most similar sounds in a database.

        Args:
            query_embedding: Query embedding vector
            embeddings_db: Database of embeddings (n_samples, embedding_dim)
            top_k: Number of results to return

        Returns:
            List of (index, similarity) tuples
        """
        similarities = []

        for i, emb in enumerate(embeddings_db):
            sim = self.compute_similarity(query_embedding, emb)
            similarities.append((i, sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def cluster_sounds(
        self,
        embeddings: np.ndarray,
        n_clusters: int = 10
    ) -> np.ndarray:
        """
        Cluster sounds by their embeddings.

        Args:
            embeddings: Array of embeddings
            n_clusters: Number of clusters

        Returns:
            Cluster labels for each embedding
        """
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(embeddings)

        return labels

    def save_model(self, path: Path) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: Path) -> None:
        """Load model weights."""
        self.model.load_state_dict(
            torch.load(path, map_location=self.device)
        )
