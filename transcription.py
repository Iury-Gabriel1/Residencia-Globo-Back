from __future__ import annotations

import os
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

MODEL_NAME = os.getenv("FASTER_WHISPER_MODEL", "small")
NEMOTRON_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
NEMOTRON_MODEL_PATH = Path(__file__).resolve().parents[1] / "nemotron-3.5-asr-streaming-0.6b"
TRANSCRIPTION_MODELS = ("whisper", "nemotron")
SAMPLE_RATE = 24_000
MAX_PCM_DURATION_SECONDS = 30

_whisper_model: WhisperModel | None = None
_nemotron_processor: Any | None = None
_nemotron_model: Any | None = None
_model_lock = threading.Lock()
_transcription_lock = threading.Lock()


def _validate_model(model: str) -> str:
    if model not in TRANSCRIPTION_MODELS:
        raise ValueError(f"Modelo de transcrição inválido: {model}.")
    return model


def _get_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        with _model_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel(
                    MODEL_NAME,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(2, min(os.cpu_count() or 2, 4)),
                )
    return _whisper_model


def _get_nemotron_model() -> tuple[Any, Any]:
    global _nemotron_processor, _nemotron_model
    if _nemotron_model is None:
        with _model_lock:
            if _nemotron_model is None:
                weights_path = NEMOTRON_MODEL_PATH / "model.safetensors"
                if not weights_path.is_file():
                    raise RuntimeError(
                        f"Não encontrei os pesos do Nemotron em {weights_path}."
                    )
                with weights_path.open("rb") as weights_file:
                    if weights_file.read(64).startswith(b"version https://git-lfs.github.com/spec"):
                        raise RuntimeError(
                            "Os pesos do Nemotron ainda são ponteiros do Git LFS. "
                            "Baixe os arquivos LFS do modelo antes de selecioná-lo."
                        )

                try:
                    from transformers import AutoModelForRNNT, AutoProcessor
                except ImportError as error:
                    raise RuntimeError(
                        "Para usar o Nemotron, instale as dependências opcionais de "
                        "requirements-nemotron.txt."
                    ) from error

                _nemotron_processor = AutoProcessor.from_pretrained(
                    str(NEMOTRON_MODEL_PATH), local_files_only=True
                )
                _nemotron_model = AutoModelForRNNT.from_pretrained(
                    str(NEMOTRON_MODEL_PATH),
                    device_map="auto",
                    local_files_only=True,
                )
    return _nemotron_processor, _nemotron_model


def preload_model() -> None:
    _get_whisper_model()


def _transcribe_nemotron(path: str | Path) -> str:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Para usar o Nemotron, instale as dependências opcionais de "
            "requirements-nemotron.txt."
        ) from error
    from faster_whisper.audio import decode_audio

    processor, model = _get_nemotron_model()
    sample_rate = processor.feature_extractor.sampling_rate
    audio = decode_audio(str(path), sampling_rate=sample_rate)
    inputs = processor(
        audio,
        sampling_rate=sample_rate,
        language="pt-BR",
        return_tensors="pt",
    )
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, return_dict_in_generate=True)
    return processor.decode(output.sequences, skip_special_tokens=True).strip()


def transcribe_file(path: str | Path, model: str = "whisper") -> str:
    model = _validate_model(model)
    with _transcription_lock:
        if model == "nemotron":
            return _transcribe_nemotron(path)
        whisper_model = _get_whisper_model()
        segments, _ = whisper_model.transcribe(
            str(path), language="pt", beam_size=5, vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_live_audio(path: str | Path, model: str = "whisper") -> str:
    model = _validate_model(model)
    with _transcription_lock:
        if model == "nemotron":
            return _transcribe_nemotron(path)
        whisper_model = _get_whisper_model()
        segments, _ = whisper_model.transcribe(
            str(path), language="pt", task="transcribe", beam_size=5,
            vad_filter=True, condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_audio_bytes(contents: bytes, suffix: str, model: str = "whisper") -> str:
    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / f"audio{suffix}"
        audio_path.write_bytes(contents)
        return transcribe_file(audio_path, model)


def transcribe_pcm16_bytes(
    contents: bytes, sample_rate: int = SAMPLE_RATE, model: str = "whisper"
) -> str:
    model = _validate_model(model)
    if len(contents) % 2:
        raise ValueError("O áudio PCM precisa conter amostras de 16 bits completas.")
    if len(contents) > sample_rate * 2 * MAX_PCM_DURATION_SECONDS:
        raise ValueError("O trecho de áudio excede o limite de 30 segundos.")

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / "audio.wav"
        with wave.open(str(audio_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(contents)
        return transcribe_live_audio(audio_path, model)
