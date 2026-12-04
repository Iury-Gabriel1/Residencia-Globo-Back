from __future__ import annotations

import asyncio
import array
import logging
import os
import queue
import sys
import threading
from typing import TYPE_CHECKING

from google import genai
from google.genai import types

from .audio_processor import prepare_for_engine
from .base import EngineStatus, StreamCallbacks, TranscriptionEngine

if TYPE_CHECKING:
    from google.genai.live import AsyncSession

logger = logging.getLogger("teleprompter.asr")
DEFAULT_MODEL = "gemini-3.5-transcribe-live"


class GeminiStream:
    """Streaming session for Gemini Live API with real-time transcription."""

    def __init__(self, engine: "GeminiEngine", callbacks: StreamCallbacks) -> None:
        self._engine = engine
        self._callbacks = callbacks
        self._audio_queue: queue.Queue[bytes | None] = queue.Queue()
        self._session: AsyncSession | None = None
        self._receive_task: asyncio.Task | None = None
        self._send_task: asyncio.Task | None = None
        self._closed = False
        self._transcript_parts: list[str] = []
        self._parts_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def transcript(self) -> str:
        with self._parts_lock:
            return "".join(self._transcript_parts).strip()

    def append(self, samples: object) -> None:
        if self._closed:
            return
        # samples is float32 array from prepare_for_engine at 16kHz
        import numpy as np
        float_samples = np.asarray(samples, dtype=np.float32)
        # Convert to PCM16 bytes
        pcm16 = array.array(
            "h",
            (
                max(-32768, min(32767, round(max(-1.0, min(1.0, sample)) * 32767)))
                for sample in float_samples
            ),
        )
        if sys.byteorder != "little":
            pcm16.byteswap()
        audio_bytes = pcm16.tobytes()
        if audio_bytes:
            self._audio_queue.put(audio_bytes)
        if not self._send_task and self._loop:
            self._send_task = self._loop.create_task(self._send_loop())

    def _start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self._receive_task:
            self._receive_task = loop.create_task(self._receive_loop())

    async def _ensure_session(self) -> AsyncSession:
        if self._session is not None:
            return self._session
        await self._engine.ensure_ready()
        assert self._engine._client is not None

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )
        self._session = await self._engine._client.aio.live.connect(
            model=self._engine._model_name, config=config
        )
        return self._session

    async def _receive_loop(self) -> None:
        try:
            session = await self._ensure_session()
            async for response in session.receive():
                if self._closed:
                    break
                server_content = response.server_content
                if not server_content:
                    continue
                interim = getattr(server_content, "interim_input_transcription", None)
                if interim and getattr(interim, "text", None):
                    delta = interim.text
                    with self._parts_lock:
                        self._transcript_parts.append(delta)
                    self._callbacks.on_delta(delta)
                final = getattr(server_content, "input_transcription", None)
                if final and getattr(final, "text", None):
                    # Final transcription replaces interim for this segment
                    pass
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            logger.warning("Falha ao receber transcrição do Gemini: %s", error)

    async def _send_loop(self) -> None:
        try:
            session = await self._ensure_session()
            chunk_bytes = 1600  # ~50ms at 16kHz
            while not self._closed:
                try:
                    audio_bytes = self._audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if audio_bytes is None:
                    break
                for offset in range(0, len(audio_bytes), chunk_bytes):
                    if self._closed:
                        break
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=audio_bytes[offset : offset + chunk_bytes],
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
            if not self._closed:
                await session.send_realtime_input(audio_stream_end=True)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            logger.warning("Falha ao enviar áudio para Gemini: %s", error)

    def finish(self, timeout: float = 30.0) -> str:
        self._closed = True
        self._audio_queue.put(None)
        if self._send_task and self._loop:
            try:
                # Run the finish in the event loop
                future = asyncio.run_coroutine_threadsafe(self._finish_async(), self._loop)
                future.result(timeout=timeout)
            except Exception as error:
                logger.warning("Erro ao finalizar stream Gemini: %s", error)
        if self._receive_task and self._loop:
            future = asyncio.run_coroutine_threadsafe(self._cancel_receive(), self._loop)
            try:
                future.result(timeout=5.0)
            except Exception:
                pass
        return self.transcript

    async def _finish_async(self) -> None:
        if self._session:
            await self._session.send_realtime_input(audio_stream_end=True)
            await asyncio.sleep(0.5)  # Allow final transcriptions to arrive

    async def _cancel_receive(self) -> None:
        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
        if self._session:
            try:
                await self._session.close()
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        self._audio_queue.put(None)
        if self._receive_task and self._loop:
            future = asyncio.run_coroutine_threadsafe(self._cancel_receive(), self._loop)
            try:
                future.result(timeout=5.0)
            except Exception:
                pass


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
            input_audio_transcription=types.AudioTranscriptionConfig(),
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

    def open_stream(self, callbacks: StreamCallbacks) -> GeminiStream:
        if self._client is None:
            raise RuntimeError("O modelo Gemini ainda não foi carregado.")
        return GeminiStream(self, callbacks)

    def status(self) -> EngineStatus:
        return EngineStatus(
            name=self.name,
            model=self._model_name,
            state=self._state,
            available=bool(self._api_key),
            detail=self._detail,
            sample_rate=16_000,
            chunk_ms=50,
            supports_token_streaming=True,
        )