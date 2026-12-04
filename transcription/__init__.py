"""Subsistema de reconhecimento de voz do teleprompter.

O único provedor suportado é o Gemini Live. A API pública expõe a fachada
``service``, o rótulo do modelo e os wrappers síncronos usados por
``main.py``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from .audio_processor import MAX_PCM_DURATION_SECONDS, SAMPLE_RATE
from .base import EngineStatus, TranscriptionEngine
from .gemini_engine import DEFAULT_MODEL, GeminiEngine, GeminiTranscriptionError
from .streaming_manager import StreamingManager
from .transcription_service import (
    TRANSCRIPTION_MODELS,
    preload_model,
    service,
    transcription_model_label,
)

__all__ = [
    "DEFAULT_MODEL",
    "EngineStatus",
    "GeminiEngine",
    "GeminiTranscriptionError",
    "MAX_PCM_DURATION_SECONDS",
    "SAMPLE_RATE",
    "StreamingManager",
    "TRANSCRIPTION_MODELS",
    "TranscriptionEngine",
    "preload_model",
    "service",
    "transcribe_audio_bytes",
    "transcribe_file",
    "transcribe_live_audio",
    "transcribe_pcm16_bytes",
    "transcription_model_label",
]

# Wrappers de conveniência para testes e integrações fora do FastAPI.
def transcribe_file(path: str | Path, model: str = "gemini") -> str:
    path = Path(path)
    return asyncio.run(service.transcribe_file(path.read_bytes(), path.suffix, model))


def transcribe_live_audio(path: str | Path, model: str = "gemini") -> str:
    path = Path(path)
    return asyncio.run(service.transcribe_pcm16(path.read_bytes(), SAMPLE_RATE, model))


def transcribe_audio_bytes(
    contents: bytes, suffix: str, model: str = "gemini"
) -> str:
    return asyncio.run(service.transcribe_file(contents, suffix, model))


def transcribe_pcm16_bytes(
    contents: bytes, sample_rate: int = SAMPLE_RATE, model: str = "gemini"
) -> str:
    return asyncio.run(service.transcribe_pcm16(contents, sample_rate, model))
