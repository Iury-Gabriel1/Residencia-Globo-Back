from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Iterable

from .audio_processor import MAX_PCM_DURATION_SECONDS, SAMPLE_RATE, validate_pcm16
from .base import EngineStatus, TranscriptionEngine
from .faster_whisper_engine import FasterWhisperEngine
from .gemini_engine import DEFAULT_MODEL as GEMINI_MODEL_ID, GeminiEngine
from .nemotron_engine import (
    DEFAULT_MODEL as NEMOTRON_MODEL_ID,
    NemotronEngine,
    local_weights_are_complete,
    resolve_model_path,
)
from .streaming_manager import DeltaHandler, StreamingManager

logger = logging.getLogger("teleprompter.asr")
TRANSCRIPTION_MODELS = ("whisper", "nemotron", "gemini", "auto")


class TranscriptionService:
    """Fachada única: seleção de engine, contingência e status observável."""

    def __init__(self) -> None:
        configured = os.getenv("ASR_ENGINE", "auto").strip().lower()
        if configured not in {"auto", "nemotron", "faster-whisper", "faster_whisper", "gemini"}:
            configured = "auto"
        self.configured = configured
        self._nemotron = NemotronEngine()
        self._fallback = FasterWhisperEngine()
        self._gemini = GeminiEngine()
        self._active_engine: TranscriptionEngine | None = None
        # threading.Lock permite que a fachada seja usada tanto pelo loop do FastAPI
        # quanto pelos wrappers síncronos executados em threadpool.
        self._lock = threading.Lock()
        self.manager = StreamingManager(self._active_or_fallback)

    def _active_or_fallback(self) -> TranscriptionEngine:
        return self._active_engine or self._fallback

    def resolve_model(self, model: str) -> str:
        """Resolve `auto` sem carregar modelos nem bloquear o event loop."""
        if model not in TRANSCRIPTION_MODELS:
            raise ValueError(f"Modelo de transcrição inválido: {model}.")
        if model != "auto":
            return model
        if self.configured in {"faster-whisper", "faster_whisper"}:
            return "whisper"
        if self.configured == "gemini" and self._gemini.status().available:
            return "gemini"
        if self.configured == "nemotron":
            return "nemotron"
        # Auto mode: prefer Gemini when API key is configured, then Nemotron, then Whisper
        if self._gemini.status().available:
            return "gemini"
        if self.nemotron_usable():
            return "nemotron"
        return "whisper"

    def _engine_for(self, model: str) -> TranscriptionEngine:
        resolved = self.resolve_model(model)
        if resolved == "nemotron":
            return self._nemotron
        if resolved == "gemini":
            return self._gemini
        return self._fallback

    def _select_engine(self) -> TranscriptionEngine:
        if self._active_engine is not None:
            return self._active_engine
        with self._lock:
            if self._active_engine is not None:
                return self._active_engine
            order: Iterable[TranscriptionEngine]
            if self.configured == "nemotron":
                order = [self._nemotron]
            elif self.configured in {"faster-whisper", "faster_whisper"}:
                order = [self._fallback]
            elif self.configured == "gemini":
                order = [self._gemini, self._fallback]
            else:
                # Auto mode: prefer Gemini when available, then Nemotron, then Whisper
                if self._gemini.status().available:
                    order = [self._gemini, self._nemotron, self._fallback]
                else:
                    order = [self._nemotron, self._fallback]
            problems: list[str] = []
            for candidate in order:
                try:
                    candidate.ensure_ready_sync()
                    self._active_engine = candidate
                    logger.info("Engine de ASR selecionada: %s", candidate.name)
                    return candidate
                except BaseException as error:
                    problems.append(f"{candidate.name}: {error}")
                    logger.warning("Falha ao inicializar engine %s: %s", candidate.name, error)
            self._active_engine = self._fallback
            self._fallback.mark_unavailable("; ".join(problems) or "Nenhuma engine disponível.")
            return self._active_engine

    def _ensure_engine(self, model: str) -> TranscriptionEngine:
        """Carrega sob demanda a engine explicitamente solicitada pelo cliente."""
        engine = self._engine_for(model)
        try:
            engine.ensure_ready_sync()
        except BaseException as error:
            if engine is self._gemini:
                logger.warning("Gemini indisponível; usando fallback local faster-whisper: %s", type(error).__name__)
                self._gemini.mark_error(error)
                engine = self._fallback
                engine.ensure_ready_sync()
        self._active_engine = engine
        return engine

    @staticmethod
    async def _decode_file(contents: bytes, suffix: str) -> bytes:
        """Decodifica MP3/WAV/WEBM para PCM16 mono a 24 kHz via PyAV."""
        from faster_whisper.audio import decode_audio

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / f"audio{suffix}"
            path.write_bytes(contents)
            samples = await asyncio.to_thread(decode_audio, str(path), SAMPLE_RATE)
        return (samples * 32767).round().astype("<i2").tobytes()

    async def transcribe_pcm16(
        self,
        data: bytes,
        sample_rate: int = SAMPLE_RATE,
        model: str = "whisper",
        initial_prompt: str | None = None,
    ) -> str:
        validate_pcm16(data, sample_rate)
        engine = self._ensure_engine(model)
        if isinstance(engine, FasterWhisperEngine) and initial_prompt:
            return await engine.transcribe_samples(data, sample_rate, initial_prompt=initial_prompt)
        return await engine.transcribe_samples(data, sample_rate)

    async def transcribe_file(
        self, contents: bytes, suffix: str, model: str = "whisper"
    ) -> str:
        if not contents:
            raise ValueError("O arquivo de áudio está vazio.")
        engine = self._ensure_engine(model)
        pcm16 = await self._decode_file(contents, suffix)
        return await engine.transcribe_samples(pcm16, SAMPLE_RATE)

    @staticmethod
    def nemotron_usable() -> bool:
        """Verifica disponibilidade sem carregar modelos nem bloquear o loop de eventos."""
        if not local_weights_are_complete(resolve_model_path()):
            return False
        return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))

    async def start_stream(
        self,
        session_id: str,
        on_delta: DeltaHandler,
        model: str = "whisper",
        open_model_stream: bool = True,
    ) -> None:
        if model not in TRANSCRIPTION_MODELS:
            raise ValueError(f"Modelo de transcrição inválido: {model}.")
        # A engine de contingência apenas acumula PCM; o modelo só é carregado no commit.
        # Nemotron abre um stream cache-aware real, com tokens incrementais por sessão.
        if model == "nemotron" and open_model_stream:
            engine = self._ensure_engine("nemotron")
        elif model == "gemini":
            engine = self._ensure_engine("gemini")
        else:
            engine = self._fallback
        await self.manager.start(session_id, on_delta, engine=engine)

    async def append_audio(self, session_id: str, pcm16: bytes, sample_rate: int) -> None:
        await self.manager.append(session_id, pcm16, sample_rate)

    async def finalize_stream(self, session_id: str) -> str:
        return await self.manager.finalize(session_id)

    async def cancel_stream(self, session_id: str, keep_buffer: bool = False) -> None:
        await self.manager.cancel(session_id, keep_buffer=keep_buffer)

    def statuses(self) -> list[EngineStatus]:
        return [self._nemotron.status(), self._gemini.status(), self._fallback.status()]

    def status(self) -> EngineStatus:
        return self.active_engine.status()

    def status_for(self, model: str) -> EngineStatus:
        return self._engine_for(model).status()

    @property
    def active_engine(self) -> TranscriptionEngine:
        return self._active_engine or self._fallback

    def describe(self) -> dict[str, object]:
        active = self.active_engine
        return {
            "configured": self.configured,
            "active": active.name,
            "activeState": active.status().state,
            "engines": [engine.as_dict() for engine in self.statuses()],
            "activeStreams": sorted(self.manager._active),
        }


service = TranscriptionService()

# API pública legada, preservada para testes e para o contrato existente do main.py.
MODEL_NAME = os.getenv("FASTER_WHISPER_MODEL", "small")
NEMOTRON_MODEL_ID = NEMOTRON_MODEL_ID
SAMPLE_RATE = 24_000
MAX_PCM_DURATION_SECONDS = 30


def transcription_model_label(model: str) -> str:
    if model not in TRANSCRIPTION_MODELS:
        raise ValueError(f"Modelo de transcrição inválido: {model}.")
    if model == "nemotron":
        return NEMOTRON_MODEL_ID
    if model == "gemini":
        return GEMINI_MODEL_ID
    return f"faster-whisper:{MODEL_NAME}"


def preload_model() -> None:
    """Aquecimento opcional em segundo plano; falhas não derrubam a API."""
    try:
        service._fallback.ensure_ready_sync()
    except BaseException as error:  # pragma: no cover - best effort
        logger.warning("Não foi possível aquecer o modelo de contingência: %s", error)


def transcribe_audio_bytes(
    contents: bytes, suffix: str, model: str = "whisper"
) -> str:
    return asyncio.run(service.transcribe_file(contents, suffix, model))


def transcribe_pcm16_bytes(
    contents: bytes, sample_rate: int = SAMPLE_RATE, model: str = "whisper"
) -> str:
    return asyncio.run(service.transcribe_pcm16(contents, sample_rate, model))
