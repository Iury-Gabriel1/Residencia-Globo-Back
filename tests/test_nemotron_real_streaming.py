import os
import wave
from pathlib import Path

import numpy as np
import pytest

from transcription.base import StreamCallbacks
from transcription.nemotron_engine import (
    NemotronEngine,
    local_weights_are_complete,
    resolve_model_path,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_NEMOTRON_REAL_TEST") != "1",
    reason="Teste pesado: requer pesos locais e RUN_NEMOTRON_REAL_TEST=1.",
)


def test_nemotron_streaming_transcribes_real_speech(monkeypatch):
    model_path = resolve_model_path()
    if Path(model_path).is_dir() and not local_weights_are_complete(model_path):
        pytest.skip("Pesos locais do Nemotron ainda são ponteiros Git LFS.")

    monkeypatch.setenv("ASR_LANGUAGE", "en-US")
    monkeypatch.setenv("ASR_DEVICE", "cpu")
    monkeypatch.setenv("ASR_TORCH_THREADS", "2")

    wav_path = Path(__file__).parent / "fixtures" / "streaming-speech.wav"
    with wave.open(str(wav_path), "rb") as handle:
        assert handle.getframerate() == 16_000
        assert handle.getnchannels() == 1
        samples = np.frombuffer(
            handle.readframes(handle.getnframes()), dtype="<i2"
        ).astype(np.float32) / 32768.0

    engine = NemotronEngine()
    engine.ensure_ready_sync()
    assert engine.status().state == "ready"

    deltas: list[str] = []
    stream = engine.open_stream(StreamCallbacks(on_delta=deltas.append))
    stream.append(samples)
    transcript = stream.finish(timeout=180)

    assert deltas, "O streaming cache-aware não emitiu tokens."
    normalized = " ".join(transcript.lower().replace(".", " ").split())
    assert "test" in normalized
    assert "streaming" in normalized
