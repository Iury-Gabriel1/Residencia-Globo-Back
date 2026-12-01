from __future__ import annotations

import array
import math
import wave
from pathlib import Path

SAMPLE_RATE = 24_000
NEMOTRON_SAMPLE_RATE = 16_000
MAX_PCM_DURATION_SECONDS = 30


def validate_pcm16(data: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    if not data:
        raise ValueError("O trecho de áudio está vazio.")
    if len(data) % 2:
        raise ValueError("O áudio PCM precisa conter amostras de 16 bits completas.")
    if len(data) > sample_rate * 2 * MAX_PCM_DURATION_SECONDS:
        raise ValueError("O trecho de áudio excede o limite de 30 segundos.")


def pcm16_to_float(data: bytes) -> array.array[float]:
    """Converte PCM16 little-endian para float32 normalizado, sem dependência externa."""
    raw = array.array("h")
    raw.frombytes(data)
    if sys_byteorder() != "little":
        raw.byteswap()
    return array.array("f", (max(-1.0, min(1.0, sample / 32768.0)) for sample in raw))


def sys_byteorder() -> str:
    import sys

    return sys.byteorder


def resample_linear(samples: array.array[float], source_rate: int, target_rate: int) -> array.array[float]:
    """Reamostragem linear determinística; suficiente para 24 kHz -> 16 kHz."""
    if source_rate == target_rate or len(samples) == 0:
        return array.array("f", samples)
    ratio = source_rate / target_rate
    output_length = max(1, int(len(samples) / ratio))
    output = array.array("f", [0.0]) * output_length
    for index in range(output_length):
        position = index * ratio
        lower = int(position)
        upper = min(lower + 1, len(samples) - 1)
        fraction = position - lower
        output[index] = samples[lower] * (1.0 - fraction) + samples[upper] * fraction
    return output


def prepare_for_engine(data: bytes, sample_rate: int, target_rate: int) -> array.array[float]:
    validate_pcm16(data, sample_rate)
    return resample_linear(pcm16_to_float(data), sample_rate, target_rate)


def rms(samples: array.array[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def write_wav(path: Path, pcm16: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16)
