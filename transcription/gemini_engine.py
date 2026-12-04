from __future__ import annotations

import array
import asyncio
import logging
import os
import re
import sys
import threading
from typing import Any

from google import genai
from google.genai import types

from .audio_processor import prepare_for_engine
from .base import EngineStatus, PartialHandler, TranscriptionEngine

logger = logging.getLogger("teleprompter.asr")

# Único modelo de reconhecimento suportado pelo produto.
DEFAULT_MODEL = "gemini-4-live"
DEFAULT_TIMEOUT_SECONDS = 12.0
DEFAULT_FINAL_GRACE_SECONDS = 0.45
SEND_CHUNK_BYTES = 12_800  # ~400 ms de PCM16 mono a 16 kHz
LEGACY_MODEL_ALIASES = {"gemini-3.5-transcribe-live": DEFAULT_MODEL}


class GeminiTranscriptionError(RuntimeError):
    """Falha isolada de uma conexão Gemini; o chamador decide se tenta de novo."""


def _pcm16_bytes(samples: Any) -> bytes:
    """Converte amostras float normalizadas (ou PCM16) em PCM16 little-endian."""
    if isinstance(samples, (bytes, bytearray)):
        raw = bytes(samples)
        if len(raw) % 2:
            raise GeminiTranscriptionError("O áudio PCM precisa conter amostras de 16 bits completas.")
        return raw

    float_samples = array.array("f", samples)
    pcm16 = array.array(
        "h",
        (
            max(-32768, min(32767, round(max(-1.0, min(1.0, sample)) * 32767)))
            for sample in float_samples
        ),
    )
    if sys.byteorder != "little":
        pcm16.byteswap()
    return pcm16.tobytes()


def _normalize_for_compare(value: str) -> str:
    """Compara texto ignorando caixa, pontuação e espaços repetidos."""
    without_punctuation = re.sub(r"[^\w\s]", "", value.casefold())
    return " ".join(without_punctuation.split())


def _merge_finals(values: list[str]) -> str:
    """Combina mensagens finais cumulativas ou fragmentadas sem duplicar texto.

    No modo VERBATIM cada mensagem final representa apenas o turno atual e deve
    ser anexada. O mesmo trecho pode chegar repetido ou de forma cumulativa;
    nesses casos a versão mais completa substitui a anterior. Repetições reais
    (por exemplo, o apresentador dizer a mesma palavra duas vezes) são mantidas.
    """
    merged = ""
    merged_key = ""
    for value in values:
        cleaned = " ".join(value.split())
        if not cleaned:
            continue
        key = _normalize_for_compare(cleaned)
        if not key:
            continue
        if not merged:
            merged, merged_key = cleaned, key
        elif key == merged_key:
            continue
        elif key.startswith(merged_key):
            merged, merged_key = cleaned, key
        else:
            merged = f"{merged} {cleaned}"
            merged_key = f"{merged_key} {key}"
    return merged


class GeminiEngine(TranscriptionEngine):
    """Transcrição via Gemini Live API, sem provedores alternativos.

    Cada commit abre uma sessão Live curta, envia o trecho em PCM16 16 kHz e
    aguarda a transcrição final. O isolamento por trecho evita que uma falha
    derrube a captura do microfone ou a sessão inteira do apresentador.
    """

    name = "gemini"

    def __init__(self) -> None:
        super().__init__()
        configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self._model_name = LEGACY_MODEL_ALIASES.get(configured_model, configured_model)
        if self._model_name != configured_model:
            logger.warning(
                "GEMINI_MODEL=%s não é mais suportado; usando %s.",
                configured_model,
                self._model_name,
            )
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self._client: genai.Client | None = None
        self._load_lock = threading.Lock()
        self._timeout_seconds = max(
            2.0, float(os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        )
        self._final_grace_seconds = max(
            0.0, float(os.getenv("GEMINI_FINAL_GRACE_SECONDS", str(DEFAULT_FINAL_GRACE_SECONDS)))
        )
        self._max_attempts = max(1, int(os.getenv("GEMINI_MAX_ATTEMPTS", "2")))

    def _create_client(self) -> genai.Client:
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY não configurada.")
        return genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )

    def ensure_ready_sync(self) -> None:
        if self._state == "ready" and self._client is not None:
            return
        self.mark_loading()
        try:
            with self._load_lock:
                if self._client is None:
                    self._client = self._create_client()
            self.mark_ready(self._model_name)
        except BaseException as error:
            self.mark_error(error)
            raise

    async def ensure_ready(self) -> None:
        if self._state == "ready" and self._client is not None:
            return
        await asyncio.to_thread(self.ensure_ready_sync)

    def _live_config(self, custom_vocabulary: list[str] | None = None) -> types.LiveConnectConfig:
        vocabulary = list(
            dict.fromkeys(
                " ".join(term.split())
                for term in (custom_vocabulary or [])
                if term.strip()
            )
        )[:100]
        return types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(
                custom_vocabulary=vocabulary or None,
            ),
        )

    async def transcribe_samples(
        self,
        samples: Any,
        sample_rate: int,
        initial_prompt: str | None = None,
        on_partial: PartialHandler | None = None,
        custom_vocabulary: list[str] | None = None,
    ) -> str:
        # A API Live aplica o vocabulário de contexto sem uma chamada extra de geração.
        del initial_prompt
        await self.ensure_ready()
        assert self._client is not None

        pcm16k = prepare_for_engine(samples, sample_rate, 16_000)
        audio_bytes = _pcm16_bytes(pcm16k)
        if not audio_bytes:
            return ""

        last_error: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await asyncio.wait_for(
                    self._transcribe_once(audio_bytes, on_partial, custom_vocabulary),
                    timeout=self._timeout_seconds,
                )
            except asyncio.CancelledError:
                raise
            except BaseException as error:
                last_error = error
                logger.warning(
                    "Tentativa %s/%s de transcrição Gemini falhou: %s",
                    attempt,
                    self._max_attempts,
                    error,
                )
                self._detail = f"{type(error).__name__}: {error}"[:500]
                if attempt < self._max_attempts:
                    await asyncio.sleep(0.25 * attempt)
        raise GeminiTranscriptionError(
            f"Gemini não conseguiu transcrever o trecho: {last_error}"
        ) from last_error

    async def _transcribe_once(
        self,
        audio_bytes: bytes,
        on_partial: PartialHandler | None,
        custom_vocabulary: list[str] | None = None,
    ) -> str:
        assert self._client is not None
        del on_partial  # O SDK atual entrega apenas a transcrição final por turno.
        loop = asyncio.get_running_loop()
        finals: list[str] = []
        last_final_at: float | None = None
        receive_error: BaseException | None = None
        turn_complete = False

        async with self._client.aio.live.connect(
            model=self._model_name,
            config=self._live_config(custom_vocabulary),
        ) as session:
            async def receive() -> None:
                nonlocal last_final_at, receive_error, turn_complete
                try:
                    async for response in session.receive():
                        server_content = getattr(response, "server_content", None)
                        if not server_content:
                            continue
                        final_message = getattr(server_content, "input_transcription", None)
                        final_text = getattr(final_message, "text", None) if final_message else None
                        if final_text and final_text.strip():
                            finals.append(final_text.strip())
                            last_final_at = loop.time()
                        if getattr(server_content, "turn_complete", False) or getattr(
                            server_content, "generation_complete", False
                        ):
                            turn_complete = True
                            break
                except asyncio.CancelledError:
                    raise
                except BaseException as error:  # pragma: no cover - depende da rede
                    receive_error = error
                    logger.warning("Falha ao receber transcrição Gemini: %s", error)

            receive_task = asyncio.create_task(receive())
            try:
                for offset in range(0, len(audio_bytes), SEND_CHUNK_BYTES):
                    if receive_task.done():
                        break
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=audio_bytes[offset : offset + SEND_CHUNK_BYTES],
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                if not receive_task.done():
                    # Sinaliza o fim local para finalizar sem esperar o silêncio do servidor.
                    await session.send_realtime_input(audio_stream_end=True)

                started_at = loop.time()
                while True:
                    now = loop.time()
                    if turn_complete:
                        break
                    if last_final_at is not None and now - last_final_at >= self._final_grace_seconds:
                        break
                    if now - started_at >= self._timeout_seconds:
                        break
                    if receive_task.done():
                        break
                    await asyncio.sleep(0.05)
            finally:
                if not receive_task.done():
                    receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)

        transcript = _merge_finals(finals)
        if not transcript and receive_error is not None:
            raise GeminiTranscriptionError(str(receive_error))
        if not transcript:
            raise GeminiTranscriptionError(
                "Gemini encerrou a sessão sem retornar uma transcrição."
            )
        return transcript

    def status(self) -> EngineStatus:
        return EngineStatus(
            name=self.name,
            model=self._model_name,
            state=self._state,
            available=bool(self._api_key),
            detail=self._detail,
            sample_rate=16_000,
            chunk_ms=100,
            # O endpoint entrega apenas o texto final de cada trecho; não há
            # repasse de hipóteses parciais para o navegador.
            supports_token_streaming=False,
        )
