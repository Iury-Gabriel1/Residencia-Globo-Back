from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class VoiceActivityDetector:
    """Detector de atividade de voz com histerese para PCM16 mono.

    O detector não corta áudio: apenas mede silêncio e fala para que a
    telemetria de PPM e pausas tenha origem na forma de onda, não em suposição.
    """

    sample_rate: int = 24_000
    threshold: float = 0.012
    release_threshold: float = 0.007
    min_silence_ms: int = 80
    max_pause_ms: int = 30_000

    speaking: bool = False
    had_speech: bool = False
    pending_silence_ms: float = 0.0
    last_pause_ms: float = 0.0

    def feed(self, pcm16: bytes) -> bool:
        """Consome um bloco e devolve se há voz no momento atual."""
        level = self._rms(pcm16)
        if level is None:
            return self.speaking
        rms, duration_ms = level
        if rms >= self.threshold:
            self.had_speech = True
            if not self.speaking:
                if self.pending_silence_ms >= self.min_silence_ms:
                    self.last_pause_ms = min(self.max_pause_ms, self.pending_silence_ms)
                self.pending_silence_ms = 0.0
                self.speaking = True
        elif rms < self.release_threshold:
            if self.speaking:
                self.speaking = False
                self.pending_silence_ms = 0.0
            self.pending_silence_ms = min(self.max_pause_ms, self.pending_silence_ms + duration_ms)
        return self.speaking

    def commit(self) -> tuple[bool, float]:
        """Fecha o trecho atual e devolve (houve_fala, pausa_antes_da_fala_ms)."""
        speaking = self.speaking or self.had_speech
        pause = self.last_pause_ms if speaking else self.pending_silence_ms
        self.speaking = False
        self.had_speech = False
        self.pending_silence_ms = 0.0
        self.last_pause_ms = 0.0
        return speaking, pause

    def _rms(self, pcm16: bytes) -> tuple[float, float] | None:
        if len(pcm16) < 2 or len(pcm16) % 2:
            return None
        samples = len(pcm16) // 2
        total = 0.0
        for index in range(0, len(pcm16), 2):
            value = int.from_bytes(pcm16[index : index + 2], "little", signed=True) / 32768.0
            total += value * value
        duration_ms = samples / self.sample_rate * 1000.0
        if duration_ms <= 0:
            return None
        # Normaliza a medida para quadros de 100 ms, mantendo a histerese estável
        # mesmo quando o browser envia blocos de 20 ms, 50 ms ou 200 ms.
        rms = math.sqrt(total / samples) * math.sqrt(min(4.0, max(0.2, duration_ms / 100.0)))
        return rms, duration_ms
