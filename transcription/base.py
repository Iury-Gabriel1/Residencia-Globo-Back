from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

_NOOP: Callable[[str], None] = lambda _: None


@dataclass(frozen=True)
class EngineStatus:
    """Estado observável de um mecanismo de reconhecimento de voz."""

    name: str
    model: str
    state: str  # uninitialized | loading | ready | error | unavailable
    available: bool
    detail: str = ""
    sample_rate: int = 16_000
    chunk_ms: int | None = None
    supports_token_streaming: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model": self.model,
            "state": self.state,
            "available": self.available,
            "detail": self.detail,
            "sampleRate": self.sample_rate,
            "chunkMs": self.chunk_ms,
            "supportsTokenStreaming": self.supports_token_streaming,
        }


@dataclass
class StreamCallbacks:
    on_delta: Callable[[str], None] = field(default_factory=lambda: _NOOP)


class TranscriptionEngine(ABC):
    """Abstração estável para mecanismos de ASR (Nemotron, faster-whisper, etc.)."""

    name = "base"

    def __init__(self) -> None:
        self._state = "uninitialized"
        self._detail = ""
        self._model: object | None = None
        self._model_name = ""

    @abstractmethod
    async def ensure_ready(self) -> None:
        """Carrega o modelo de forma preguiçosa, nunca no import do módulo."""

    def ensure_ready_sync(self) -> None:
        """Variante síncrona usada por wrappers em threadpool."""
        raise NotImplementedError

    @abstractmethod
    async def transcribe_samples(self, samples: bytes, sample_rate: int) -> str:
        """Transcreve PCM16 mono. Deve aceitar qualquer taxa de amostragem suportada."""

    @abstractmethod
    def status(self) -> EngineStatus:
        ...

    def mark_loading(self) -> None:
        self._state = "loading"

    def mark_ready(self, model: str, detail: str = "") -> None:
        self._state = "ready"
        # `_model` guarda a instância carregada; o nome fica em campo serializável.
        self._model_name = model
        self._detail = detail

    def mark_error(self, error: BaseException) -> None:
        self._state = "error"
        self._detail = f"{type(error).__name__}: {error}"[:500]

    def mark_unavailable(self, detail: str) -> None:
        self._state = "unavailable"
        self._detail = detail[:500]
