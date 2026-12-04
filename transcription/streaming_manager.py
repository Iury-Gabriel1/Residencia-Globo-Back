from __future__ import annotations

import asyncio
import logging
from typing import Callable

from .base import EngineStatus, TranscriptionEngine

logger = logging.getLogger("teleprompter.asr")

DeltaHandler = Callable[[str], None]


class StreamingManager:
    """Registra sessões de captura ativas por sessão de teleprompter.

    O áudio de cada trecho é acumulado pelo endpoint WebSocket e transcrito no
    commit. Este gerenciador existe apenas para impedir duas capturas
    simultâneas na mesma sessão e para expor o estado observável.
    """

    def __init__(self, engine_provider: Callable[[], TranscriptionEngine]) -> None:
        self._engine_provider = engine_provider
        self._active: dict[str, TranscriptionEngine] = {}
        self._lock = asyncio.Lock()

    @property
    def engine(self) -> TranscriptionEngine:
        return self._engine_provider()

    async def start(
        self,
        session_id: str,
        on_delta: DeltaHandler,
        engine: TranscriptionEngine | None = None,
    ) -> None:
        del on_delta  # Os parciais são enviados durante a transcrição do commit.
        async with self._lock:
            # Reconexões do mesmo apresentador substituem o registro anterior;
            # não há stream persistente para encerrar.
            self._active[session_id] = engine or self.engine

    async def append(self, session_id: str, pcm16: bytes, sample_rate: int) -> None:
        # O endpoint mantém o buffer do trecho. Mantido no contrato para
        # integrações que chamem a fachada diretamente.
        del pcm16, sample_rate
        if session_id not in self._active:
            raise KeyError("Não há stream ativo para esta sessão.")

    async def finalize(self, session_id: str) -> str:
        async with self._lock:
            self._active.pop(session_id, None)
        return ""

    async def cancel(self, session_id: str, keep_buffer: bool = False) -> None:
        del keep_buffer
        async with self._lock:
            self._active.pop(session_id, None)

    def is_active(self, session_id: str) -> bool:
        return session_id in self._active

    @property
    def active_session_ids(self) -> list[str]:
        return sorted(self._active)

    def status(self) -> EngineStatus:
        return self.engine.status()
