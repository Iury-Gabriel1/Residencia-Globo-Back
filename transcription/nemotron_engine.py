from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

from .audio_processor import NEMOTRON_SAMPLE_RATE, prepare_for_engine
from .base import EngineStatus, StreamCallbacks, TranscriptionEngine

if TYPE_CHECKING:  # pragma: no cover - apenas para type checkers
    import torch

logger = logging.getLogger("teleprompter.asr")

DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
CHUNK_MS_TO_LOOKAHEAD = {80: 0, 320: 3, 560: 6, 1120: 13}
LANGUAGE_TAG = re.compile(r"<[a-zA-Z]{2}-[a-zA-Z]{2}>")


def resolve_model_path() -> str:
    """Usa os pesos locais do workspace quando presentes; caso contrário o repo HF."""
    configured = os.getenv("NEMOTRON_MODEL_PATH") or os.getenv("ASR_MODEL_PATH")
    if configured:
        return configured
    here = Path(__file__).resolve()
    candidate = here.parents[2] / "models" / "nemotron-3.5-asr-streaming-0.6b"
    if candidate.is_dir() and any(candidate.glob("*.safetensors")):
        return str(candidate)
    return DEFAULT_MODEL


def local_weights_are_complete(path: str) -> bool:
    directory = Path(path)
    if not directory.is_dir():
        return True  # id do Hugging Face: o hub resolve o cache
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        return False
    for weight in weights:
        if weight.stat().st_size < 1_000_000:
            return False
        with weight.open("rb") as handle:
            if handle.read(32).startswith(b"version https://git-lfs"):
                return False
    return True


class NemotronStream:
    """Sessão de streaming cache-aware independente, com caches mantidos pelo generate."""

    def __init__(self, engine: "NemotronEngine", callbacks: StreamCallbacks) -> None:
        self._engine = engine
        self._callbacks = callbacks
        self._audio_queue: queue.Queue[object] = queue.Queue()
        self._start_lock = threading.Lock()
        self._buffer: list[float] = []
        self._buffer_start = 0
        self._started = False
        self._closed = False
        self._transcript_parts: list[str] = []
        self._parts_lock = threading.Lock()
        self._generate_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._streamer: object | None = None

    @property
    def transcript(self) -> str:
        with self._parts_lock:
            return LANGUAGE_TAG.sub("", "".join(self._transcript_parts)).strip()

    def append(self, samples: object) -> None:
        if self._closed:
            return
        self._audio_queue.put(np.asarray(samples, dtype=np.float32))
        if not self._started:
            with self._start_lock:
                if not self._started and not self._closed:
                    self._start()

    def _drain_queue(self) -> None:
        while True:
            try:
                item = self._audio_queue.get_nowait()
            except queue.Empty:
                return
            if item is None:
                continue
            self._buffer.extend(item.tolist())

    def _wait_for_samples(self, end: int) -> bool:
        """Espera até que a janela `[início, fim]` exista, sem descartar sobreposição."""
        while self._buffer_start + len(self._buffer) < end:
            self._drain_queue()
            if self._buffer_start + len(self._buffer) >= end:
                return True
            if self._closed:
                return False
            try:
                item = self._audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is not None:
                self._buffer.extend(item.tolist())
        return True

    def _window(self, start: int, end: int) -> np.ndarray | None:
        if not self._wait_for_samples(end):
            return None
        drop = max(0, start - self._buffer_start)
        if drop:
            del self._buffer[:drop]
            self._buffer_start += drop
        if self._buffer_start > start:
            raise RuntimeError("Janela de áudio Nemotron fora de ordem.")
        return np.asarray(self._buffer[: end - start], dtype=np.float32)

    def _feature_tensor(self, processor: object, chunk: np.ndarray, first: bool) -> object:
        inputs = processor(
            chunk,
            sampling_rate=NEMOTRON_SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=first,
            language=self._engine.language,
            return_tensors="pt",
        )
        model = self._engine.model
        return inputs.input_features.to(device=model.device, dtype=model.dtype)

    def _features(self, processor: object, first_features: object) -> Iterator[object]:
        """Yield janelas progressivas com sobreposição, exatamente como o modelo espera."""
        yield first_features
        frame = int(processor.num_mel_frames_first_audio_chunk)
        hop = int(processor.feature_extractor.hop_length)
        n_fft = int(processor.feature_extractor.n_fft)
        stride = int(processor.num_mel_frames_per_audio_chunk) * hop
        start = frame * hop - n_fft // 2
        while True:
            end = start + int(processor.num_samples_per_audio_chunk)
            chunk = self._window(start, end)
            if chunk is None:
                return
            yield self._feature_tensor(processor, chunk, first=False)
            frame += int(processor.num_mel_frames_per_audio_chunk)
            start = frame * hop - n_fft // 2
            if stride <= 0:
                return

    def _read_streamer(self) -> None:
        assert self._streamer is not None
        try:
            for token in self._streamer:
                if not token:
                    continue
                with self._parts_lock:
                    self._transcript_parts.append(token)
                self._callbacks.on_delta(LANGUAGE_TAG.sub("", token))
        except BaseException as error:  # pragma: no cover - defensivo
            logger.warning("Falha ao ler tokens do Nemotron: %s", error)

    def _start(self) -> None:
        from transformers import TextIteratorStreamer

        processor = self._engine.processor
        assert processor is not None
        model = self._engine.model
        assert model is not None
        if not self._wait_for_samples(int(processor.num_samples_first_audio_chunk)):
            return
        self._drain_queue()
        first_chunk = np.asarray(
            self._buffer[: int(processor.num_samples_first_audio_chunk)], dtype=np.float32
        )
        # Mantemos o início do áudio: a primeira janela seguinte começa antes do
        # fim do primeiro chunk para formar a sobreposição exigida pelo modelo.
        first_inputs = processor(
            first_chunk,
            sampling_rate=NEMOTRON_SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=True,
            language=self._engine.language,
            return_tensors="pt",
        )
        first_inputs = first_inputs.to(device=model.device, dtype=model.dtype)
        first_features = first_inputs.input_features[
            :, : int(processor.num_mel_frames_first_audio_chunk), :
        ]
        streamer = TextIteratorStreamer(processor.tokenizer, skip_special_tokens=True)
        self._streamer = streamer
        kwargs = dict(first_inputs)
        kwargs["input_features"] = self._features(processor, first_features)
        kwargs["streamer"] = streamer

        def generate() -> None:
            try:
                model.generate(**kwargs)
            except BaseException as error:
                logger.exception("Falha na geração streaming do Nemotron: %s", error)

        self._generate_thread = threading.Thread(target=generate, name="nemotron-generate", daemon=True)
        self._generate_thread.start()
        self._reader_thread = threading.Thread(target=self._read_streamer, name="nemotron-tokens", daemon=True)
        self._reader_thread.start()
        self._started = True

    def finish(self, timeout: float = 120.0) -> str:
        self._closed = True
        self._audio_queue.put(None)
        if not self._started:
            return ""
        if self._generate_thread is not None:
            self._generate_thread.join(timeout=timeout)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=5.0)
        return self.transcript


class NemotronEngine(TranscriptionEngine):
    """Nemotron 3.5 ASR com streaming cache-aware via Transformers 5.13+."""

    name = "nemotron"

    def __init__(self) -> None:
        super().__init__()
        self._processor: object | None = None
        self._model: object | None = None
        self._lock = threading.RLock()
        self._path = resolve_model_path()
        self._chunk_ms = int(os.getenv("NEMOTRON_CHUNK_MS", "320"))
        if self._chunk_ms not in CHUNK_MS_TO_LOOKAHEAD:
            self._chunk_ms = 320
        self._language = os.getenv("ASR_LANGUAGE", "pt-BR") or "auto"
        self._state = "uninitialized"
        self._model_id = self._path
        self._model = None

    @property
    def processor(self) -> object | None:
        return self._processor

    @property
    def model(self) -> object | None:
        return self._model

    @property
    def language(self) -> str:
        return self._language

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            self.mark_loading()
            if not local_weights_are_complete(self._path):
                raise RuntimeError(
                    f"Pesos do Nemotron ausentes ou ainda ponteiros Git LFS em {self._path}."
                )
            try:
                import torch
                from transformers import AutoModelForRNNT, AutoProcessor
            except ImportError as error:
                raise RuntimeError(
                    "Dependências opcionais ausentes. Instale requirements-nemotron.txt "
                    "(transformers>=5.13, torch, accelerate)."
                ) from error

            threads = int(os.getenv("ASR_TORCH_THREADS", "2"))
            torch.set_num_threads(max(1, threads))
            logger.info("Carregando Nemotron de %s (chunk=%s ms, lang=%s)", self._path, self._chunk_ms, self._language)
            processor = AutoProcessor.from_pretrained(self._path)
            processor.set_num_lookahead_tokens(CHUNK_MS_TO_LOOKAHEAD[self._chunk_ms])
            dtype = torch.float16 if os.getenv("ASR_DEVICE") == "cuda" else torch.float32
            model = AutoModelForRNNT.from_pretrained(
                self._path,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            model.to(os.getenv("ASR_DEVICE", "cpu"))
            model.eval()
            self._processor = processor
            self._model = model
            self.mark_ready(
                self._path,
                f"chunk={self._chunk_ms}ms, language={self._language}, device={os.getenv('ASR_DEVICE', 'cpu')}",
            )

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
            sample_rate=NEMOTRON_SAMPLE_RATE,
            chunk_ms=self._chunk_ms,
            supports_token_streaming=True,
        )

    async def transcribe_samples(self, samples: bytes, sample_rate: int = NEMOTRON_SAMPLE_RATE) -> str:
        """Transcrição em lote usa o mesmo processador, mas o caminho recomendado é streaming."""
        await self.ensure_ready()
        import torch

        processor = self._processor
        model = self._model
        assert processor is not None and model is not None
        float_samples = prepare_for_engine(samples, sample_rate, NEMOTRON_SAMPLE_RATE)
        array = np.asarray(float_samples, dtype=np.float32)
        inputs = processor(array, sampling_rate=NEMOTRON_SAMPLE_RATE, language=self._language, return_tensors="pt")
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            output = model.generate(**inputs, return_dict_in_generate=True)
        return LANGUAGE_TAG.sub("", processor.decode(output.sequences, skip_special_tokens=True)).strip()

    def open_stream(self, callbacks: StreamCallbacks) -> NemotronStream:
        if self._model is None or self._processor is None:
            raise RuntimeError("O modelo Nemotron ainda não foi carregado.")
        return NemotronStream(self, callbacks)


__all__ = ["NemotronEngine", "NemotronStream", "CHUNK_MS_TO_LOOKAHEAD", "DEFAULT_MODEL"]
