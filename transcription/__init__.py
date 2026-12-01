"""Subsistema de reconhecimento de voz modular.

A API pública deste pacote mantém as funções usadas originalmente por ``main.py``
e pelos testes, enquanto a implementação real foi dividida em engine, processamento
de áudio, gerenciador de streaming e fachada de seleção.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from .audio_processor import MAX_PCM_DURATION_SECONDS, SAMPLE_RATE, write_wav
from .base import EngineStatus, StreamCallbacks, TranscriptionEngine
from .faster_whisper_engine import FasterWhisperEngine
from .nemotron_engine import (
    NemotronEngine,
    local_weights_are_complete,
    resolve_model_path,
)
from .streaming_manager import StreamingManager
from .transcription_service import (
    MODEL_NAME,
    NEMOTRON_MODEL_ID,
    TRANSCRIPTION_MODELS,
    preload_model,
    service,
    transcription_model_label,
)

__all__ = [
    "EngineStatus",
    "FasterWhisperEngine",
    "MAX_PCM_DURATION_SECONDS",
    "MODEL_NAME",
    "NEMOTRON_MODEL_ID",
    "NEMOTRON_MODEL_PATH",
    "NemotronEngine",
    "SAMPLE_RATE",
    "StreamCallbacks",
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


def transcribe_file(path: str | Path, model: str = "whisper") -> str:
    path = Path(path)
    return asyncio.run(service.transcribe_file(path.read_bytes(), path.suffix, model))


def transcribe_live_audio(path: str | Path, model: str = "whisper") -> str:
    path = Path(path)
    return asyncio.run(service.transcribe_pcm16(path.read_bytes(), SAMPLE_RATE, model))


# Compatibilidade com a API original do módulo único de transcrição.
NEMOTRON_MODEL_PATH = resolve_model_path()


def _get_nemotron_model() -> object | None:
    if not local_weights_are_complete(str(NEMOTRON_MODEL_PATH)):
        raise RuntimeError(
            "Os pesos do Nemotron ainda são ponteiros do Git LFS; execute git lfs pull."
        )
    engine = NemotronEngine()
    engine.ensure_ready_sync()
    return engine._model


_DEFAULT_TRANSCRIBE_FILE = transcribe_file
_DEFAULT_TRANSCRIBE_LIVE = transcribe_live_audio


def transcribe_audio_bytes(
    contents: bytes, suffix: str, model: str = "whisper"
) -> str:
    """Entrada para arquivos; respeita testes que injetam ``transcribe_file``."""
    if transcribe_file is not _DEFAULT_TRANSCRIBE_FILE:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / f"audio{suffix}"
            path.write_bytes(contents)
            return transcribe_file(path, model)
    return asyncio.run(service.transcribe_file(contents, suffix, model))


def transcribe_pcm16_bytes(
    contents: bytes, sample_rate: int = SAMPLE_RATE, model: str = "whisper"
) -> str:
    """Entrada para PCM16; respeita testes que injetam ``transcribe_live_audio``."""
    if transcribe_live_audio is not _DEFAULT_TRANSCRIBE_LIVE:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audio.wav"
            write_wav(path, contents, sample_rate)
            return transcribe_live_audio(path, model)
    return asyncio.run(service.transcribe_pcm16(contents, sample_rate, model))
