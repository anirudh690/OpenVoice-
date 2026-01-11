"""
OpenVoice API
FastAPI web service for bird sound analysis and language decoding.
"""

import os
import uuid
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import aiofiles

from ..agents.bird_language_agent import BirdLanguageAgent


# Initialize FastAPI app
app = FastAPI(
    title="OpenVoice - Bird Language AI",
    description=(
        "AI-powered platform for capturing, analyzing, and decoding bird vocalizations. "
        "Upload bird sounds and let our AI discover patterns, identify species, "
        "and attempt to understand what birds are communicating!"
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the Bird Language Agent
UPLOAD_DIR = Path("./uploads")
DATA_DIR = Path("./data")
UPLOAD_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

agent = BirdLanguageAgent(data_dir=str(DATA_DIR))


# Request/Response Models
class AnalysisResponse(BaseModel):
    """Response model for audio analysis."""
    success: bool
    message: str
    analysis: dict


class VocabularyResponse(BaseModel):
    """Response model for vocabulary retrieval."""
    species: Optional[str]
    vocabulary: dict
    total_patterns: int


class SimilarCallsResponse(BaseModel):
    """Response model for similar calls search."""
    query_id: str
    similar_calls: List[dict]


class StatsResponse(BaseModel):
    """Response model for agent statistics."""
    statistics: dict


class DecodeRequest(BaseModel):
    """Request model for decoding patterns."""
    pattern_ids: List[str]


class DecodeResponse(BaseModel):
    """Response model for decoded message."""
    decoded: dict


# API Endpoints

@app.get("/")
async def root():
    """Welcome endpoint."""
    return {
        "message": "Welcome to OpenVoice - Bird Language AI!",
        "description": "Upload bird sounds to analyze and decode their communication.",
        "endpoints": {
            "upload": "/api/upload - Upload and analyze bird audio",
            "vocabulary": "/api/vocabulary - View discovered patterns",
            "stats": "/api/stats - View learning statistics",
            "docs": "/docs - API documentation"
        },
        "version": "0.1.0"
    }


@app.post("/api/upload", response_model=AnalysisResponse)
async def upload_audio(
    file: UploadFile = File(...),
    location: Optional[str] = Query(None, description="Recording location"),
    notes: Optional[str] = Query(None, description="Observer notes")
):
    """
    Upload and analyze bird audio.

    Accepts audio files (WAV, MP3, FLAC, OGG) and returns:
    - Detected bird species
    - Discovered vocal patterns
    - Interpretation of the vocalizations
    """
    # Validate file type
    allowed_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )

    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{file_id}{file_ext}"

    try:
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)

        # Process with the agent
        metadata = {
            'original_filename': file.filename,
            'location': location,
            'notes': notes,
            'upload_time': datetime.now().isoformat()
        }

        analysis = agent.process_audio(
            audio_path=str(file_path),
            metadata=metadata
        )

        return AnalysisResponse(
            success=True,
            message="Audio analyzed successfully!",
            analysis=analysis
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing audio: {str(e)}"
        )


@app.post("/api/analyze-bytes", response_model=AnalysisResponse)
async def analyze_bytes(file: UploadFile = File(...)):
    """
    Analyze audio directly from bytes without saving.

    Useful for real-time analysis or streaming applications.
    """
    try:
        audio_bytes = await file.read()

        analysis = agent.process_audio(audio_bytes=audio_bytes)

        return AnalysisResponse(
            success=True,
            message="Audio analyzed successfully!",
            analysis=analysis
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing audio: {str(e)}"
        )


@app.get("/api/vocabulary", response_model=VocabularyResponse)
async def get_vocabulary(
    species: Optional[str] = Query(None, description="Filter by species")
):
    """
    Get the discovered vocabulary of bird patterns.

    Returns all patterns the AI has learned, optionally filtered by species.
    """
    vocabulary = agent.get_vocabulary(species=species)

    return VocabularyResponse(
        species=species,
        vocabulary=vocabulary,
        total_patterns=len(vocabulary)
    )


@app.post("/api/find-similar", response_model=SimilarCallsResponse)
async def find_similar_calls(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=20, description="Number of results")
):
    """
    Find similar bird calls in the database.

    Upload a bird sound to find the most similar vocalizations
    that have been previously analyzed.
    """
    try:
        audio_bytes = await file.read()

        similar = agent.find_similar_calls(
            audio_bytes=audio_bytes,
            top_k=top_k
        )

        return SimilarCallsResponse(
            query_id=str(uuid.uuid4()),
            similar_calls=similar
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error finding similar calls: {str(e)}"
        )


@app.get("/api/stats", response_model=StatsResponse)
async def get_statistics():
    """
    Get agent learning statistics.

    Returns information about how much the AI has learned:
    - Total vocalizations analyzed
    - Patterns discovered
    - Species learned
    """
    stats = agent.get_statistics()

    return StatsResponse(statistics=stats)


@app.post("/api/decode", response_model=DecodeResponse)
async def decode_patterns(request: DecodeRequest):
    """
    Decode a sequence of patterns into a message.

    Provide pattern IDs to get an interpretation of what
    the bird might be communicating.

    Note: This is speculative translation based on pattern analysis!
    """
    decoded = agent.decode_message(request.pattern_ids)

    return DecodeResponse(decoded=decoded)


@app.post("/api/save")
async def save_agent_state():
    """Save the current agent state and learned patterns."""
    try:
        agent.save_state()
        return {"success": True, "message": "Agent state saved successfully!"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error saving state: {str(e)}"
        )


@app.post("/api/load")
async def load_agent_state():
    """Load previously saved agent state."""
    try:
        agent.load_state()
        return {"success": True, "message": "Agent state loaded successfully!"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error loading state: {str(e)}"
        )


@app.get("/api/species")
async def list_species():
    """List all species the agent has learned about."""
    stats = agent.get_statistics()
    return {
        "species": stats.get('species_learned', []),
        "details": stats.get('vocabulary_by_species', {})
    }


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "agent_status": "active"
    }
