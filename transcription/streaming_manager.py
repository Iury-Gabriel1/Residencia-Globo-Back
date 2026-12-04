from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Union

from .audio_processor import NEMOTRON_SAMPLE_RATE, prepare_for_engine, rms
from .base import EngineStatus, StreamCallbacks, TranscriptionEngine
from .gemini_engine import GeminiStream
from .nemotron_engine import NemotronStream

logger = logging.getLogger("teleprompter.asr")

DeltaHandler = Callable[[str], None]

StreamType = Union[NemotronStream, GeminiStream]


@dataclass
class ActiveStream:
    engine_name: str
    engine: TranscriptionEngine
    stream: StreamType | None = None
    chunks: list[bytes] = field(default_factory=list)
    samples: int = 0
    speech_detected: bool = False

    @property
    def has_audio(self) -> bool:
        return self.samples > 0


class StreamingManager:
    """Gerencia streams por sessão, isolando áudio e callbacks entre clientes."""

    def __init__(self, engine_provider: Callable[[], TranscriptionEngine]) -> None:
        # Provider em vez de engine fixo: a seleção pode mudar entre sessões.
        self._engine_provider = engine_provider
        self._active: dict[str, ActiveStream] = {}
        self._lock = asyncio.Lock()

    @property
    def engine(self) -> TranscriptionEngine:
        return self._engine_provider()

    def _get_stream_sample_rate(self, engine_name: str) -> int:
        if engine_name == "nemotron":
            return NEMOTRON_SAMPLE_RATE
        if engine_name == "gemini":
            return 16_000
        return 24_000

    async def start(
        self,
        session_id: str,
        on_delta: DeltaHandler,
        engine: TranscriptionEngine | None = None,
    ) -> None:
        async with self._lock:
            if session_id in self._active:
                previous = self._active.pop(session_id)
                if previous.stream is not None:
                    try:
                        previous.stream.close()
                    except Exception:
                        logger.exception("Falha ao encerrar stream anterior durante reconexão")
            engine = engine or self.engine
            active = ActiveStream(engine_name=engine.name, engine=engine)
            if engine.name in ("nemotron", "gemini"):
                await engine.ensure_ready()
                active.stream = engine.open_stream(StreamCallbacks(on_delta=on_delta))
            self._active[session_id] = active

    async def append(self, session_id: str, pcm16: bytes, sample_rate: int) -> None:
        async with self._lock:
            active = self._active.get(session_id)
        if active is None:
            raise KeyError("Não há stream ativo para esta sessão.")
        stream_sample_rate = self._get_stream_sample_rate(active.engine_name)
        float_samples = prepare_for_engine(pcm16, sample_rate, stream_sample_rate)
        if rms(float_samples) >= 0.008:
            active.speech_detected = True
        active.samples += len(float_samples)
        if active.stream is not None:
            active.stream.append(float_samples)
        else:
            active.chunks.append(pcm16)

    async def finalize(self, session_id: str) -> str:
        async with self._lock:
            active = self._active.pop(session_id, None)
        if active is None:
            return ""
        if active.stream is not None:
            transcript = await asyncio.to_thread(active.stream.finish)
            if transcript:
                return transcript
        if not active.chunks:
            return ""
        pcm = b"".join(active.chunks)
        engine = active.engine
        stream_sample_rate = self._get_stream_sample_rate(active.engine_name)
        fallback_rate = stream_sample_rate if engine.name in ("nemotron", "gemini") else 24_000
        return await engine.transcribe_samples(pcm, fallback_rate)

    async def cancel(self, session_id: str, keep_buffer: bool = False) -> None:
        async with self._lock:
            active = self._active.get(session_id)
            if active is None:
                return
            if active.stream is not None:
                try:
                    active.stream.close()
                except Exception:
                    logger.exception("Falha ao fechar stream ASR")
                active.stream = None
            if keep_buffer:
                # O modo em lotes continua ativo após cada commit.
                active.chunks = []
                active.samples = 0
                active.speech_detected = False
                return
            self._active.pop(session_id, None)

    def is_active(self, session_id: str) -> bool:
        return session_id in self._active

    def status(self) -> EngineStatus:
        return self.engine.status()