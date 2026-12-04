from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from .audio_processor import (
    MAX_PCM_DURATION_SECONDS,
    SAMPLE_RATE,
    decode_audio_bytes,
    validate_pcm16,
)
from .base import EngineStatus, TranscriptionEngine
from .gemini_engine import (
    DEFAULT_MODEL as GEMINI_MODEL_ID,
    LEGACY_MODEL_ALIASES,
    GeminiEngine,
)
from .streaming_manager import DeltaHandler, StreamingManager

logger = logging.getLogger("teleprompter.asr")

# Único provedor de reconhecimento de voz do produto.
TRANSCRIPTION_MODELS = ("gemini",)
# Blocos de arquivo enviados ao Gemini Live; mantém cada sessão curta.
FILE_CHUNK_SECONDS = 20


class TranscriptionService:
    """Fachada Gemini-only: transcrição de arquivo, PCM e status observável."""

    def __init__(self) -> None:
        self.configured = "gemini"
        self._gemini = GeminiEngine()
        self.manager = StreamingManager(lambda: self._gemini)

    @staticmethod
    def resolve_model(model: str | None = None) -> str:
        """Aceita ``auto``/vazio para compatibilidade e sempre resolve para Gemini."""
        if model in (None, "", "auto", "gemini"):
            return "gemini"
        raise ValueError(f"Modelo de transcrição inválido: {model}.")

    async def ensure_ready(self) -> None:
        await self._gemini.ensure_ready()

    def ensure_ready_sync(self) -> None:
        self._gemini.ensure_ready_sync()

    async def transcribe_pcm16(
        self,
        data: bytes,
        sample_rate: int = SAMPLE_RATE,
        model: str = "gemini",
        initial_prompt: str | None = None,
        on_partial: Any = None,
        custom_vocabulary: list[str] | None = None,
    ) -> str:
        self.resolve_model(model)
        validate_pcm16(data, sample_rate)
        return await self._gemini.transcribe_samples(
            data,
            sample_rate,
            initial_prompt=initial_prompt,
            on_partial=on_partial,
            custom_vocabulary=custom_vocabulary,
        )

    async def transcribe_file(
        self, contents: bytes, suffix: str, model: str = "gemini"
    ) -> str:
        self.resolve_model(model)
        if not contents:
            raise ValueError("O arquivo de áudio está vazio.")
        await self._gemini.ensure_ready()
        pcm16 = await asyncio.to_thread(decode_audio_bytes, contents, suffix, SAMPLE_RATE)
        # Arquivos longos são transcritos em blocos de 20 s para respeitar o
        # limite por sessão Live e evitar uma única conexão longa.
        max_chunk_bytes = SAMPLE_RATE * 2 * FILE_CHUNK_SECONDS
        transcripts: list[str] = []
        for offset in range(0, len(pcm16), max_chunk_bytes):
            chunk = pcm16[offset : offset + max_chunk_bytes]
            if len(chunk) < 2:
                continue
            text = await self._gemini.transcribe_samples(chunk, SAMPLE_RATE)
            if text.strip():
                transcripts.append(text.strip())
        return " ".join(transcripts)

    async def start_stream(
        self,
        session_id: str,
        on_delta: DeltaHandler,
        model: str = "gemini",
        open_model_stream: bool = True,
    ) -> None:
        del open_model_stream  # Mantido no contrato; o commit sempre abre a sessão Live.
        self.resolve_model(model)
        await self.manager.start(session_id, on_delta, engine=self._gemini)

    async def append_audio(self, session_id: str, pcm16: bytes, sample_rate: int) -> None:
        await self.manager.append(session_id, pcm16, sample_rate)

    async def finalize_stream(self, session_id: str) -> str:
        return await self.manager.finalize(session_id)

    async def cancel_stream(self, session_id: str, keep_buffer: bool = False) -> None:
        await self.manager.cancel(session_id, keep_buffer=keep_buffer)

    def statuses(self) -> list[EngineStatus]:
        return [self._gemini.status()]

    def status(self) -> EngineStatus:
        return self._gemini.status()

    def status_for(self, model: str) -> EngineStatus:
        self.resolve_model(model)
        return self._gemini.status()

    @property
    def active_engine(self) -> TranscriptionEngine:
        return self._gemini

    def describe(self) -> dict[str, object]:
        active = self.active_engine
        return {
            "configured": self.configured,
            "active": active.name,
            "activeState": active.status().state,
            "engines": [engine.as_dict() for engine in self.statuses()],
            "activeStreams": self.manager.active_session_ids,
        }


service = TranscriptionService()

SAMPLE_RATE = SAMPLE_RATE
MAX_PCM_DURATION_SECONDS = MAX_PCM_DURATION_SECONDS


def transcription_model_label(model: str | None = "gemini") -> str:
    service.resolve_model(model)
    configured_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL_ID).strip() or GEMINI_MODEL_ID
    return LEGACY_MODEL_ALIASES.get(configured_model, configured_model)


def preload_model() -> None:
    """Inicializa o cliente Gemini; falhas não derrubam a API."""
    try:
        service.ensure_ready_sync()
    except BaseException as error:  # pragma: no cover - best effort
        logger.warning("Não foi possível preparar o cliente Gemini: %s", error)


def transcribe_audio_bytes(
    contents: bytes, suffix: str, model: str = "gemini"
) -> str:
    return asyncio.run(service.transcribe_file(contents, suffix, model))


def transcribe_pcm16_bytes(
    contents: bytes, sample_rate: int = SAMPLE_RATE, model: str = "gemini"
) -> str:
    return asyncio.run(service.transcribe_pcm16(contents, sample_rate, model))
