#!/usr/bin/env python3
"""
OpenVoice - Bird Language AI
Run the web server for bird sound analysis.
"""

import uvicorn
from openvoice.api.main import app


def main():
    """Start the OpenVoice server."""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🐦 OpenVoice - Bird Language AI                            ║
    ║                                                               ║
    ║   Decoding bird communication through the power of AI        ║
    ║                                                               ║
    ║   API Documentation: http://localhost:8000/docs              ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "openvoice.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )


if __name__ == "__main__":
    main()
