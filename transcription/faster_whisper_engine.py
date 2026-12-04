from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
from pathlib import Path

from .audio_processor import write_wav
from .base import EngineStatus, TranscriptionEngine

logger = logging.getLogger("teleprompter.asr")

MODEL_NAME = os.getenv("FASTER_WHISPER_MODEL", "small")
DEVICE = os.getenv("FASTER_WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "int8")
SAMPLE_RATE = 24_000


class FasterWhisperEngine(TranscriptionEngine):
    """Mecanismo de contingência: inference local via CTranslate2 (referência externa)."""

    name = "faster-whisper"

    def __init__(self) -> None:
        super().__init__()
        self._model: object | None = None
        self._model_id = MODEL_NAME
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _load(self) -> object:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                self.mark_loading()
                try:
                    from faster_whisper import WhisperModel

                    logger.info("Carregando faster-whisper %s (%s/%s)", self._model_id, DEVICE, COMPUTE_TYPE)
                    self._model = WhisperModel(self._model_id, device=DEVICE, compute_type=COMPUTE_TYPE)
                    self.mark_ready(self._model_id, f"device={DEVICE}, compute_type={COMPUTE_TYPE}")
                except BaseException as error:
                    self.mark_error(error)
                    raise
        return self._model

    async def ensure_ready(self) -> None:
        if self._model is None:
            await asyncio.to_thread(self._load)

    def ensure_ready_sync(self) -> None:
        self._load()

    def status(self) -> EngineStatus:
        return EngineStatus(
            name=self.name,
            model=self._model_id,
            state=self._state,
            available=self._state == "ready",
            detail=self._detail,
            sample_rate=SAMPLE_RATE,
            chunk_ms=None,
            supports_token_streaming=False,
        )

    async def transcribe_samples(
        self,
        samples: bytes,
        sample_rate: int = SAMPLE_RATE,
        initial_prompt: str | None = None,
    ) -> str:
        await self.ensure_ready()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chunk.wav"
            write_wav(path, samples, sample_rate)
            return await asyncio.to_thread(self._transcribe_file, path, initial_prompt)

    def _transcribe_file(self, path: Path, initial_prompt: str | None = None) -> str:
        model = self._model
        if model is None:
            raise RuntimeError("Modelo faster-whisper não inicializado.")
        kwargs: dict[str, object] = {
            "language": "pt",
            "beam_size": 5,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.4,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt[:240]
        with self._inference_lock:
            segments, _ = model.transcribe(str(path), **kwargs)
            return " ".join(segment.text.strip() for segment in segments).strip()


__all__ = ["FasterWhisperEngine", "MODEL_NAME", "SAMPLE_RATE"]
