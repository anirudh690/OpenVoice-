"""
Pattern Recognizer Module
Identifies recurring patterns in bird vocalizations - the key to "decoding" bird language.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import json


@dataclass
class VocalPattern:
    """Represents a discovered vocal pattern in bird communication."""
    pattern_id: str
    pattern_type: str  # 'call', 'song', 'alarm', 'contact', 'mating', 'territorial'
    embedding: np.ndarray
    frequency_range: Tuple[float, float]  # Hz
    duration: float  # seconds
    occurrences: int
    contexts: List[str]  # When this pattern appears
    confidence: float

    def to_dict(self) -> dict:
        return {
            'pattern_id': self.pattern_id,
            'pattern_type': self.pattern_type,
            'frequency_range': self.frequency_range,
            'duration': self.duration,
            'occurrences': self.occurrences,
            'contexts': self.contexts,
            'confidence': self.confidence
        }


class PatternRecognizer:
    """
    Recognizes and catalogs patterns in bird vocalizations.

    This is where we start to "decode" bird language by finding:
    - Recurring vocal patterns (potential "words")
    - Pattern sequences (potential "phrases")
    - Context associations (potential "meanings")
    """

    # Known bird vocalization types
    PATTERN_TYPES = {
        'alarm': 'Warning calls indicating predators or danger',
        'contact': 'Calls to maintain flock cohesion',
        'mating': 'Songs for attracting mates',
        'territorial': 'Songs/calls for defending territory',
        'begging': 'Calls from chicks for food',
        'flight': 'Calls during takeoff or flight',
        'roosting': 'Calls at dusk when settling',
        'unknown': 'Unclassified vocalization'
    }

    def __init__(self):
        self.patterns: Dict[str, VocalPattern] = {}
        self.pattern_sequences: List[List[str]] = []
        self.scaler = StandardScaler()
        self._pattern_counter = 0

    def discover_patterns(
        self,
        embeddings: np.ndarray,
        features_list: List[Dict],
        min_samples: int = 2,
        eps: float = 0.5
    ) -> List[VocalPattern]:
        """
        Discover recurring patterns using clustering.

        Args:
            embeddings: Array of audio embeddings (n_samples, embedding_dim)
            features_list: List of feature dictionaries for each sample
            min_samples: Minimum samples to form a cluster
            eps: DBSCAN epsilon parameter

        Returns:
            List of discovered VocalPatterns
        """
        if len(embeddings) < min_samples:
            return []

        # Normalize embeddings
        embeddings_scaled = self.scaler.fit_transform(embeddings)

        # Cluster similar sounds
        clustering = DBSCAN(eps=eps, min_samples=min_samples)
        labels = clustering.fit_predict(embeddings_scaled)

        # Create patterns from clusters
        discovered = []
        unique_labels = set(labels)

        for label in unique_labels:
            if label == -1:  # Skip noise
                continue

            mask = labels == label
            cluster_embeddings = embeddings[mask]
            cluster_features = [f for i, f in enumerate(features_list) if mask[i]]

            pattern = self._create_pattern_from_cluster(
                cluster_embeddings,
                cluster_features
            )
            discovered.append(pattern)
            self.patterns[pattern.pattern_id] = pattern

        return discovered

    def _create_pattern_from_cluster(
        self,
        embeddings: np.ndarray,
        features_list: List[Dict]
    ) -> VocalPattern:
        """Create a VocalPattern from a cluster of similar sounds."""
        self._pattern_counter += 1
        pattern_id = f"PATTERN_{self._pattern_counter:04d}"

        # Compute centroid embedding
        centroid = np.mean(embeddings, axis=0)

        # Analyze features to determine pattern characteristics
        freq_mins = []
        freq_maxs = []
        durations = []

        for features in features_list:
            if 'spectral_centroid_min' in features:
                freq_mins.append(features.get('spectral_centroid_min', 0))
                freq_maxs.append(features.get('spectral_centroid_max', 10000))

        freq_range = (
            np.mean(freq_mins) if freq_mins else 1000.0,
            np.mean(freq_maxs) if freq_maxs else 5000.0
        )

        # Classify pattern type based on features
        pattern_type = self._classify_pattern_type(features_list, freq_range)

        return VocalPattern(
            pattern_id=pattern_id,
            pattern_type=pattern_type,
            embedding=centroid,
            frequency_range=freq_range,
            duration=np.mean(durations) if durations else 1.0,
            occurrences=len(embeddings),
            contexts=[],
            confidence=min(len(embeddings) / 10.0, 1.0)
        )

    def _classify_pattern_type(
        self,
        features_list: List[Dict],
        freq_range: Tuple[float, float]
    ) -> str:
        """Classify the type of vocalization based on acoustic features."""
        avg_energy = np.mean([
            f.get('rms_energy_mean', 0)
            for f in features_list
        ])
        avg_zcr = np.mean([
            f.get('zero_crossing_rate_mean', 0)
            for f in features_list
        ])
        freq_mid = (freq_range[0] + freq_range[1]) / 2

        # Simple heuristic classification
        if avg_energy > 0.5 and freq_mid > 4000:
            return 'alarm'
        elif avg_zcr > 0.1 and freq_mid > 3000:
            return 'contact'
        elif freq_mid > 2000 and avg_energy < 0.3:
            return 'mating'
        elif freq_mid < 2000 and avg_energy > 0.4:
            return 'territorial'
        else:
            return 'unknown'

    def find_similar_patterns(
        self,
        embedding: np.ndarray,
        threshold: float = 0.8
    ) -> List[Tuple[VocalPattern, float]]:
        """
        Find patterns similar to a given embedding.

        Returns list of (pattern, similarity_score) tuples.
        """
        results = []

        for pattern in self.patterns.values():
            # Cosine similarity
            similarity = np.dot(embedding, pattern.embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(pattern.embedding) + 1e-8
            )

            if similarity >= threshold:
                results.append((pattern, float(similarity)))

        return sorted(results, key=lambda x: x[1], reverse=True)

    def detect_sequences(
        self,
        pattern_ids: List[str],
        min_length: int = 2,
        max_gap: int = 3
    ) -> List[List[str]]:
        """
        Detect recurring sequences of patterns (potential "phrases").

        Args:
            pattern_ids: Ordered list of pattern IDs from a recording
            min_length: Minimum sequence length to consider
            max_gap: Maximum gap between pattern occurrences

        Returns:
            List of pattern sequences that occur multiple times
        """
        # Find all subsequences
        sequences = defaultdict(int)

        for length in range(min_length, len(pattern_ids) + 1):
            for i in range(len(pattern_ids) - length + 1):
                seq = tuple(pattern_ids[i:i + length])
                sequences[seq] += 1

        # Filter to recurring sequences
        recurring = [
            list(seq) for seq, count in sequences.items()
            if count >= 2
        ]

        self.pattern_sequences.extend(recurring)
        return recurring

    def get_pattern_vocabulary(self) -> Dict[str, Dict]:
        """
        Get the discovered "vocabulary" of bird patterns.

        Returns a dictionary describing all known patterns.
        """
        vocabulary = {}

        for pattern_id, pattern in self.patterns.items():
            vocabulary[pattern_id] = {
                'type': pattern.pattern_type,
                'type_description': self.PATTERN_TYPES.get(
                    pattern.pattern_type,
                    'Unknown vocalization type'
                ),
                'frequency_range_hz': pattern.frequency_range,
                'occurrences': pattern.occurrences,
                'confidence': pattern.confidence,
                'contexts': pattern.contexts
            }

        return vocabulary

    def interpret_sequence(
        self,
        pattern_ids: List[str]
    ) -> Dict[str, any]:
        """
        Attempt to interpret a sequence of patterns.

        This is speculative "translation" based on pattern types and contexts.
        """
        if not pattern_ids:
            return {'interpretation': 'No patterns detected'}

        types = []
        for pid in pattern_ids:
            if pid in self.patterns:
                types.append(self.patterns[pid].pattern_type)

        # Build interpretation
        interpretation = {
            'sequence_length': len(pattern_ids),
            'pattern_types': types,
            'possible_meaning': self._infer_meaning(types),
            'confidence': 'low'  # We're being honest about uncertainty!
        }

        return interpretation

    def _infer_meaning(self, types: List[str]) -> str:
        """Infer possible meaning from pattern types."""
        if not types:
            return "Unknown - no patterns"

        type_counts = defaultdict(int)
        for t in types:
            type_counts[t] += 1

        dominant = max(type_counts.keys(), key=lambda k: type_counts[k])

        meanings = {
            'alarm': "Warning! Possible predator or threat detected.",
            'contact': "Social call - maintaining contact with others.",
            'mating': "Courtship display - attracting or communicating with mate.",
            'territorial': "Territory declaration - 'This area is mine!'",
            'begging': "Food request - typically from young birds.",
            'flight': "Flight coordination - 'I'm taking off!' or 'Follow me!'",
            'roosting': "Settling down - evening calls.",
            'unknown': "Undetermined vocalization - more data needed."
        }

        return meanings.get(dominant, "Complex vocalization - analysis ongoing.")

    def save_patterns(self, path: str) -> None:
        """Save discovered patterns to JSON."""
        data = {
            'patterns': {k: v.to_dict() for k, v in self.patterns.items()},
            'sequences': self.pattern_sequences,
            'pattern_counter': self._pattern_counter
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load_patterns(self, path: str) -> None:
        """Load patterns from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)

        self._pattern_counter = data.get('pattern_counter', 0)
        self.pattern_sequences = data.get('sequences', [])

        # Reconstruct patterns (without embeddings)
        for pid, pdata in data.get('patterns', {}).items():
            self.patterns[pid] = VocalPattern(
                pattern_id=pdata['pattern_id'],
                pattern_type=pdata['pattern_type'],
                embedding=np.zeros(256),  # Placeholder
                frequency_range=tuple(pdata['frequency_range']),
                duration=pdata['duration'],
                occurrences=pdata['occurrences'],
                contexts=pdata['contexts'],
                confidence=pdata['confidence']
            )
