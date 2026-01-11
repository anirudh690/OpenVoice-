"""Setup script for OpenVoice."""
from setuptools import setup, find_packages

setup(
    name="openvoice",
    version="0.1.0",
    description="AI-powered bird sound analysis and language decoding",
    author="OpenVoice Community",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "fastapi>=0.109.0",
        "uvicorn>=0.27.0",
        "librosa>=0.10.1",
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "transformers>=4.37.0",
        "scikit-learn>=1.4.0",
        "numpy>=1.26.0",
        "pydantic>=2.5.0",
        "python-multipart>=0.0.6",
        "aiofiles>=23.2.1",
    ],
    entry_points={
        "console_scripts": [
            "openvoice=run:main",
        ],
    },
)
