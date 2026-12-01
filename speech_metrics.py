from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from alignment import normalize_words

_MIN_SPEAKING_SECONDS = 0.6


def _finite(value: float, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result != result or result in (float("inf"), float("-inf")):
        return default
    return result


@dataclass(frozen=True)
class SpeechMetrics:
    """Métricas de fala usadas pela rolagem adaptativa.

    `ppm` é a velocidade global do trecho (inclui pausas). `articulationPpm`
    desconsidera silêncio e representa a velocidade de articulação. Nenhum
    valor é inventado quando não há fala reconhecida.
    """

    words: int
    durationMs: int
    pauseMs: int
    ppm: float
    articulationPpm: float
    active: bool
    source: str = "asr"
    startedAt: str | None = None
    endedAt: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "words": self.words,
            "durationMs": self.durationMs,
            "pauseMs": self.pauseMs,
            "ppm": round(self.ppm, 1),
            "articulationPpm": round(self.articulationPpm, 1),
            "active": self.active,
            "source": self.source,
            "startedAt": self.startedAt,
            "endedAt": self.endedAt,
        }


def empty_metrics(source: str = "asr") -> SpeechMetrics:
    return SpeechMetrics(0, 0, 0, 0.0, 0.0, False, source, None, None)


def compute_segment_metrics(
    transcript: str,
    duration_ms: float,
    pause_ms: float = 0,
    source: str = "asr",
    speech_detected: bool | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
) -> SpeechMetrics:
    words = len(normalize_words(transcript))
    duration = max(0.0, _finite(duration_ms)) / 1000.0
    pause = min(max(0.0, _finite(pause_ms)) / 1000.0, duration)
    if words == 0 or duration <= 0:
        return empty_metrics(source)
    speaking = max(_MIN_SPEAKING_SECONDS, duration - pause)
    active = pause < duration * 0.6
    if speech_detected is not None:
        active = active and speech_detected
    return SpeechMetrics(
        words=words,
        durationMs=round(duration * 1000),
        pauseMs=round(pause * 1000),
        ppm=words / duration * 60.0,
        articulationPpm=words / speaking * 60.0,
        active=active,
        source=source,
        startedAt=started_at,
        endedAt=ended_at,
    )


def validate_live_metrics(payload: Any) -> dict[str, float | bool]:
    """Valida telemetria enviada pelo operador, sem confiar no cliente."""
    if not isinstance(payload, dict):
        raise ValueError("Métricas de fala inválidas.")
    ppm = min(400.0, max(0.0, _finite(payload.get("ppm"))))
    articulation = min(400.0, max(0.0, _finite(payload.get("articulationPpm"), ppm)))
    pause_ms = min(30_000.0, max(0.0, _finite(payload.get("pauseMs"))))
    words = min(200.0, max(0.0, _finite(payload.get("words"))))
    return {
        "ppm": ppm,
        "articulationPpm": articulation,
        "pauseMs": pause_ms,
        "words": words,
        "active": bool(payload.get("active", False)),
    }
