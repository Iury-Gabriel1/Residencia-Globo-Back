from __future__ import annotations

import asyncio
import array
import logging
import os
import sys
import threading

from google import genai
from google.genai import types

from .audio_processor import prepare_for_engine
from .base import EngineStatus, TranscriptionEngine

logger = logging.getLogger("teleprompter.asr")
DEFAULT_MODEL = "gemini-3.5-transcribe-live"


class GeminiEngine(TranscriptionEngine):
    name = "gemini"

    def __init__(self) -> None:
        super().__init__()
        self._model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self._client: genai.Client | None = None
        self._load_lock = threading.Lock()
        self._timeout_seconds = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))

    def _create_client(self) -> genai.Client:
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY não configurada.")
        return genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )

    async def ensure_ready(self) -> None:
        if self._state == "ready":
            return
        self.mark_loading()
        try:
            with self._load_lock:
                self._client = self._create_client()
            self.mark_ready(self._model_name)
        except BaseException as error:
            self.mark_error(error)
            raise

    def ensure_ready_sync(self) -> None:
        if self._state == "ready":
            return
        self.mark_loading()
        try:
            with self._load_lock:
                self._client = self._create_client()
            self.mark_ready(self._model_name)
        except BaseException as error:
            self.mark_error(error)
            raise

    async def transcribe_samples(self, samples: bytes, sample_rate: int) -> str:
        await self.ensure_ready()
        assert self._client is not None

        pcm16k = prepare_for_engine(samples, sample_rate, 16_000)
        pcm16 = array.array(
            "h",
            (
                max(-32768, min(32767, round(max(-1.0, min(1.0, sample)) * 32767)))
                for sample in pcm16k
            ),
        )
        if sys.byteorder != "little":
            pcm16.byteswap()
        audio_bytes = pcm16.tobytes()
        if not audio_bytes:
            return ""

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(
                language_codes=["pt-BR"],
            ),
        )
        finals: list[str] = []
        interims: list[str] = []
        final_event = asyncio.Event()

        async with self._client.aio.live.connect(model=self._model_name, config=config) as session:
            async def receive() -> None:
                async for response in session.receive():
                    server_content = response.server_content
                    if not server_content:
                        continue
                    interim = getattr(server_content, "interim_input_transcription", None)
                    if interim and getattr(interim, "text", None):
                        interims.append(interim.text)
                    final = getattr(server_content, "input_transcription", None)
                    if final and getattr(final, "text", None):
                        finals.append(final.text)
                        final_event.set()

            receive_task = asyncio.create_task(receive())
            try:
                chunk_bytes = 1600
                for offset in range(0, len(audio_bytes), chunk_bytes):
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=audio_bytes[offset : offset + chunk_bytes],
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                await session.send_realtime_input(audio_stream_end=True)
                try:
                    await asyncio.wait_for(final_event.wait(), timeout=self._timeout_seconds)
                except asyncio.TimeoutError:
                    pass
            finally:
                if not receive_task.done():
                    receive_task.cancel()
                    await asyncio.gather(receive_task, return_exceptions=True)

        return "\n".join(dict.fromkeys(finals)).strip() or "\n".join(dict.fromkeys(interims)).strip()

    def status(self) -> EngineStatus:
        return EngineStatus(
            name=self.name,
            model=self._model_name,
            state=self._state,
            available=bool(self._api_key),
            detail=self._detail,
            sample_rate=16_000,
            chunk_ms=None,
            supports_token_streaming=False,
        )
