"""
Bird Language Agent
The core AI agent that learns to decode and understand bird communication.

This agent:
1. Processes incoming bird audio
2. Extracts features and creates embeddings
3. Discovers patterns (potential "words")
4. Tracks sequences (potential "phrases")
5. Builds a vocabulary of bird communication
6. Attempts to interpret meaning based on context
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import logging

from ..core.audio_processor import AudioProcessor
from ..core.feature_extractor import FeatureExtractor
from ..models.bird_classifier import BirdClassifier
from ..models.pattern_recognizer import PatternRecognizer, VocalPattern
from ..models.sound_embedder import SoundEmbedder


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BirdVocalization:
    """Represents a single bird vocalization event."""
    id: str
    timestamp: datetime
    species: str
    species_confidence: float
    audio_path: Optional[str]
    embedding: np.ndarray
    patterns: List[str]
    interpretation: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationEvent:
    """Represents a potential 'conversation' between birds."""
    id: str
    start_time: datetime
    end_time: datetime
    participants: List[str]  # Species involved
    vocalizations: List[BirdVocalization]
    analysis: Dict[str, Any]


class BirdLanguageAgent:
    """
    AI Agent for decoding bird language.

    The agent continuously learns from bird audio data, building a
    vocabulary of patterns and attempting to understand bird communication.
    """

    def __init__(
        self,
        data_dir: str = "./data",
        model_dir: str = "./models"
    ):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)

        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.audio_processor = AudioProcessor()
        self.feature_extractor = FeatureExtractor()
        self.classifier = BirdClassifier()
        self.pattern_recognizer = PatternRecognizer()
        self.embedder = SoundEmbedder()

        # Knowledge base
        self.vocalizations: Dict[str, BirdVocalization] = {}
        self.conversations: List[ConversationEvent] = []
        self.species_vocabulary: Dict[str, Dict] = {}  # Per-species patterns

        # Embeddings database for similarity search
        self.embeddings_db: List[Tuple[str, np.ndarray]] = []

        self._vocalization_counter = 0

        logger.info("Bird Language Agent initialized!")

    def process_audio(
        self,
        audio_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        metadata: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Process bird audio and extract insights.

        Args:
            audio_path: Path to audio file
            audio_bytes: Raw audio bytes (for uploads)
            metadata: Optional metadata (location, time, etc.)

        Returns:
            Analysis results dictionary
        """
        logger.info("Processing audio...")

        # Load audio
        if audio_path:
            audio, sr = self.audio_processor.load_audio(audio_path)
        elif audio_bytes:
            audio, sr = self.audio_processor.load_audio_bytes(audio_bytes)
        else:
            raise ValueError("Must provide either audio_path or audio_bytes")

        # Preprocess
        audio = self.audio_processor.normalize_audio(audio)

        # Detect bird calls in the audio
        call_regions = self.audio_processor.detect_bird_calls(audio)
        logger.info(f"Detected {len(call_regions)} potential bird calls")

        # Process each detected call
        results = {
            'total_calls_detected': len(call_regions),
            'vocalizations': [],
            'species_detected': [],
            'patterns_found': [],
            'interpretation': ''
        }

        all_patterns = []

        for i, (start, end) in enumerate(call_regions):
            call_audio = audio[start:end]

            if len(call_audio) < sr * 0.1:  # Skip very short segments
                continue

            # Analyze this call
            vocalization = self._analyze_call(
                call_audio,
                audio_path=audio_path,
                metadata=metadata
            )

            if vocalization:
                results['vocalizations'].append({
                    'id': vocalization.id,
                    'species': vocalization.species,
                    'confidence': vocalization.species_confidence,
                    'patterns': vocalization.patterns,
                    'interpretation': vocalization.interpretation
                })

                if vocalization.species not in results['species_detected']:
                    results['species_detected'].append(vocalization.species)

                all_patterns.extend(vocalization.patterns)

        # Look for pattern sequences
        if all_patterns:
            sequences = self.pattern_recognizer.detect_sequences(all_patterns)
            results['pattern_sequences'] = sequences

        # Generate overall interpretation
        results['interpretation'] = self._generate_interpretation(results)
        results['vocabulary_size'] = len(self.pattern_recognizer.patterns)

        return results

    def _analyze_call(
        self,
        audio: np.ndarray,
        audio_path: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> Optional[BirdVocalization]:
        """Analyze a single bird call."""
        try:
            # Extract features
            features = self.feature_extractor.extract_all_features(audio)
            mel_spec = features['mel_spectrogram']

            # Get feature statistics
            feature_stats = self.feature_extractor.compute_feature_statistics(features)

            # Classify species
            predictions = self.classifier.predict_top_k(mel_spec, k=3)
            top_species, top_confidence = predictions[0]

            # Create embedding
            embedding = self.embedder.embed_spectrogram(mel_spec)

            # Find matching patterns
            matching_patterns = self.pattern_recognizer.find_similar_patterns(
                embedding,
                threshold=0.7
            )

            pattern_ids = [p.pattern_id for p, _ in matching_patterns]

            # If no matching patterns, this might be a new pattern
            if not pattern_ids:
                # Try to discover new patterns
                new_patterns = self.pattern_recognizer.discover_patterns(
                    embeddings=np.array([embedding]),
                    features_list=[feature_stats],
                    min_samples=1
                )
                pattern_ids = [p.pattern_id for p in new_patterns]

            # Get interpretation for patterns
            interpretation = self.pattern_recognizer.interpret_sequence(pattern_ids)

            # Create vocalization record
            self._vocalization_counter += 1
            voc_id = f"VOC_{self._vocalization_counter:06d}"

            vocalization = BirdVocalization(
                id=voc_id,
                timestamp=datetime.now(),
                species=top_species,
                species_confidence=top_confidence,
                audio_path=audio_path,
                embedding=embedding,
                patterns=pattern_ids,
                interpretation=interpretation.get('possible_meaning', 'Unknown'),
                metadata=metadata or {}
            )

            # Store in knowledge base
            self.vocalizations[voc_id] = vocalization
            self.embeddings_db.append((voc_id, embedding))

            # Update species vocabulary
            self._update_species_vocabulary(top_species, pattern_ids)

            return vocalization

        except Exception as e:
            logger.error(f"Error analyzing call: {e}")
            return None

    def _update_species_vocabulary(
        self,
        species: str,
        pattern_ids: List[str]
    ) -> None:
        """Update the vocabulary for a specific species."""
        if species not in self.species_vocabulary:
            self.species_vocabulary[species] = {
                'patterns': {},
                'total_vocalizations': 0
            }

        self.species_vocabulary[species]['total_vocalizations'] += 1

        for pid in pattern_ids:
            if pid not in self.species_vocabulary[species]['patterns']:
                self.species_vocabulary[species]['patterns'][pid] = 0
            self.species_vocabulary[species]['patterns'][pid] += 1

    def _generate_interpretation(self, results: Dict) -> str:
        """Generate a human-readable interpretation of the analysis."""
        if not results['vocalizations']:
            return "No bird vocalizations detected in this audio."

        species = results['species_detected']
        num_calls = results['total_calls_detected']

        interpretation = f"Detected {num_calls} bird call(s) "

        if len(species) == 1:
            interpretation += f"from a {species[0]}. "
        else:
            interpretation += f"from {len(species)} species: {', '.join(species)}. "

        # Summarize vocalization types
        types_found = []
        for voc in results['vocalizations']:
            if voc['interpretation'] and voc['interpretation'] not in types_found:
                types_found.append(voc['interpretation'])

        if types_found:
            interpretation += f"Communication types: {'; '.join(types_found[:3])}"

        return interpretation

    def find_similar_calls(
        self,
        audio_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Find similar bird calls in the database.

        Returns list of similar vocalizations with similarity scores.
        """
        # Load and process query audio
        if audio_path:
            audio, sr = self.audio_processor.load_audio(audio_path)
        elif audio_bytes:
            audio, sr = self.audio_processor.load_audio_bytes(audio_bytes)
        else:
            raise ValueError("Must provide audio")

        # Get embedding
        features = self.feature_extractor.extract_all_features(audio)
        query_embedding = self.embedder.embed_spectrogram(features['mel_spectrogram'])

        # Search database
        if not self.embeddings_db:
            return []

        embeddings_array = np.array([e for _, e in self.embeddings_db])
        similar = self.embedder.find_similar(query_embedding, embeddings_array, top_k)

        results = []
        for idx, similarity in similar:
            voc_id = self.embeddings_db[idx][0]
            voc = self.vocalizations.get(voc_id)

            if voc:
                results.append({
                    'vocalization_id': voc_id,
                    'species': voc.species,
                    'patterns': voc.patterns,
                    'interpretation': voc.interpretation,
                    'similarity': similarity
                })

        return results

    def get_vocabulary(self, species: Optional[str] = None) -> Dict:
        """
        Get the discovered vocabulary of bird patterns.

        Args:
            species: Optional species to filter by

        Returns:
            Dictionary of patterns and their meanings
        """
        if species and species in self.species_vocabulary:
            species_patterns = self.species_vocabulary[species]['patterns']
            vocab = {}

            for pid in species_patterns:
                if pid in self.pattern_recognizer.patterns:
                    pattern = self.pattern_recognizer.patterns[pid]
                    vocab[pid] = {
                        'type': pattern.pattern_type,
                        'meaning': self.pattern_recognizer.PATTERN_TYPES.get(
                            pattern.pattern_type,
                            'Unknown'
                        ),
                        'occurrences': species_patterns[pid],
                        'confidence': pattern.confidence
                    }

            return vocab

        return self.pattern_recognizer.get_pattern_vocabulary()

    def get_statistics(self) -> Dict:
        """Get agent statistics and learning progress."""
        return {
            'total_vocalizations_analyzed': len(self.vocalizations),
            'unique_patterns_discovered': len(self.pattern_recognizer.patterns),
            'species_learned': list(self.species_vocabulary.keys()),
            'pattern_sequences_found': len(self.pattern_recognizer.pattern_sequences),
            'vocabulary_by_species': {
                species: {
                    'patterns': len(data['patterns']),
                    'vocalizations': data['total_vocalizations']
                }
                for species, data in self.species_vocabulary.items()
            }
        }

    def learn_from_labeled_data(
        self,
        audio_paths: List[str],
        labels: List[Dict]
    ) -> Dict:
        """
        Learn from labeled bird audio data.

        Args:
            audio_paths: Paths to audio files
            labels: Labels containing species, call type, etc.

        Returns:
            Training summary
        """
        logger.info(f"Learning from {len(audio_paths)} labeled samples...")

        embeddings = []
        feature_list = []

        for audio_path, label in zip(audio_paths, labels):
            try:
                audio, sr = self.audio_processor.load_audio(audio_path)
                features = self.feature_extractor.extract_all_features(audio)
                stats = self.feature_extractor.compute_feature_statistics(features)
                embedding = self.embedder.embed_spectrogram(features['mel_spectrogram'])

                embeddings.append(embedding)
                feature_list.append(stats)

            except Exception as e:
                logger.warning(f"Error processing {audio_path}: {e}")

        # Discover patterns from this batch
        if embeddings:
            embeddings_array = np.array(embeddings)
            new_patterns = self.pattern_recognizer.discover_patterns(
                embeddings_array,
                feature_list
            )

            return {
                'samples_processed': len(embeddings),
                'new_patterns_discovered': len(new_patterns),
                'total_patterns': len(self.pattern_recognizer.patterns)
            }

        return {'samples_processed': 0}

    def save_state(self, path: Optional[str] = None) -> None:
        """Save agent state to disk."""
        save_path = Path(path) if path else self.data_dir / "agent_state.json"

        state = {
            'vocalization_counter': self._vocalization_counter,
            'species_vocabulary': self.species_vocabulary,
            'statistics': self.get_statistics()
        }

        with open(save_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)

        # Save patterns
        patterns_path = self.data_dir / "patterns.json"
        self.pattern_recognizer.save_patterns(str(patterns_path))

        logger.info(f"Agent state saved to {save_path}")

    def load_state(self, path: Optional[str] = None) -> None:
        """Load agent state from disk."""
        load_path = Path(path) if path else self.data_dir / "agent_state.json"

        if load_path.exists():
            with open(load_path, 'r') as f:
                state = json.load(f)

            self._vocalization_counter = state.get('vocalization_counter', 0)
            self.species_vocabulary = state.get('species_vocabulary', {})

            logger.info(f"Agent state loaded from {load_path}")

        # Load patterns
        patterns_path = self.data_dir / "patterns.json"
        if patterns_path.exists():
            self.pattern_recognizer.load_patterns(str(patterns_path))

    def decode_message(self, pattern_ids: List[str]) -> Dict:
        """
        Attempt to decode a sequence of patterns into a 'message'.

        This is speculative translation - we're honest about uncertainty!
        """
        interpretation = self.pattern_recognizer.interpret_sequence(pattern_ids)

        # Build detailed response
        decoded = {
            'patterns': pattern_ids,
            'pattern_details': [],
            'sequence_analysis': interpretation,
            'confidence': 'speculative',
            'note': (
                "Bird vocalization 'translation' is speculative. "
                "Birds communicate complex information that we're still learning to understand. "
                "This interpretation is based on pattern analysis and known vocalization types."
            )
        }

        for pid in pattern_ids:
            if pid in self.pattern_recognizer.patterns:
                pattern = self.pattern_recognizer.patterns[pid]
                decoded['pattern_details'].append({
                    'id': pid,
                    'type': pattern.pattern_type,
                    'possible_meaning': self.pattern_recognizer.PATTERN_TYPES.get(
                        pattern.pattern_type,
                        'Unknown'
                    )
                })

        return decoded
