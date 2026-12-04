import array
import asyncio
import time
from types import SimpleNamespace

import pytest

from transcription.gemini_engine import (
    GeminiEngine,
    GeminiTranscriptionError,
    _merge_finals,
)


class FakeSession:
    def __init__(
        self,
        transcript: str | list[str] = "olá mundo",
        *,
        turn_complete: bool = False,
        delay: float = 0.0,
    ) -> None:
        self.transcripts = [transcript] if isinstance(transcript, str) else transcript
        self.turn_complete = turn_complete
        self.delay = delay
        self.blobs: list[object] = []
        self.stream_end = False

    async def send_realtime_input(self, *, audio=None, audio_stream_end=None) -> None:
        if audio is not None:
            self.blobs.append(audio)
        if audio_stream_end:
            self.stream_end = True

    async def receive(self):
        for transcript in self.transcripts:
            if transcript:
                yield SimpleNamespace(
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(text=transcript)
                    )
                )
            if self.delay:
                await asyncio.sleep(self.delay)
        if self.turn_complete:
            yield SimpleNamespace(server_content=SimpleNamespace(turn_complete=True))


class FakeLive:
    def __init__(self, session: FakeSession) -> None:
        self.session = session

    async def __aenter__(self) -> FakeSession:
        return self.session

    async def __aexit__(self, *_exc) -> None:
        return None


class FakeClient:
    def __init__(self, session: FakeSession) -> None:
        self.aio = SimpleNamespace(live=SimpleNamespace(connect=self._connect))
        self._session = session

    def _connect(self, **_kwargs) -> FakeLive:
        return FakeLive(self._session)


def _engine_with(session: FakeSession) -> GeminiEngine:
    engine = GeminiEngine()
    engine._api_key = "chave-de-teste"
    engine._state = "ready"
    engine._client = FakeClient(session)
    engine._final_grace_seconds = 0.0
    return engine


def test_transcribe_samples_streams_pcm16_and_returns_final_transcript():
    session = FakeSession()
    engine = _engine_with(session)
    samples = array.array("f", [0.0] * 1_600)  # 100 ms a 16 kHz

    transcript = asyncio.run(engine.transcribe_samples(samples, 16_000))

    assert transcript == "olá mundo"
    assert session.blobs
    assert session.blobs[0].mime_type == "audio/pcm;rate=16000"
    assert session.stream_end is True


def test_transcribe_samples_merges_fragmented_turns_without_duplicates():
    session = FakeSession(
        ["primeiro trecho", "primeiro trecho", "segundo trecho"], delay=0.05
    )
    engine = _engine_with(session)
    engine._final_grace_seconds = 0.3
    samples = array.array("f", [0.0] * 1_600)

    transcript = asyncio.run(engine.transcribe_samples(samples, 16_000))

    assert transcript == "primeiro trecho segundo trecho"


def test_turn_complete_finishes_without_waiting_the_full_timeout():
    class SlowTailSession(FakeSession):
        async def receive(self):
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    input_transcription=SimpleNamespace(text="trecho final")
                )
            )
            await asyncio.sleep(0.05)
            yield SimpleNamespace(server_content=SimpleNamespace(turn_complete=True))
            # Se o cliente ignorasse turn_complete, ficaria preso aqui.
            await asyncio.sleep(5)

    engine = _engine_with(SlowTailSession())
    engine._final_grace_seconds = 10.0
    engine._timeout_seconds = 10.0
    samples = array.array("f", [0.0] * 1_600)
    started_at = time.monotonic()

    transcript = asyncio.run(engine.transcribe_samples(samples, 16_000))

    assert transcript == "trecho final"
    assert time.monotonic() - started_at < 3.0


def test_merge_finals_preserves_real_repetitions_and_cumulative_text():
    assert _merge_finals(["olá mundo", "olá mundo"]) == "olá mundo"
    assert (
        _merge_finals(["olá mundo", "Olá mundo, tudo bem"])
        == "Olá mundo, tudo bem"
    )
    assert _merge_finals(["ele disse não", "não"]) == "ele disse não não"
    assert (
        _merge_finals(["primeiro trecho", "segundo trecho"])
        == "primeiro trecho segundo trecho"
    )


def test_status_reports_single_gemini_engine_without_partial_streaming(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-live")
    engine = GeminiEngine()
    engine._api_key = "chave-de-teste"
    status = engine.status()

    assert status.name == "gemini"
    assert status.model == "gemini-4-live"
    assert status.supports_token_streaming is False
    assert status.available is True


def test_live_config_uses_deduplicated_script_vocabulary_and_caps_it():
    engine = GeminiEngine()

    config = engine._live_config(["Saúde Digital", "Saúde Digital", *[f"termo {i}" for i in range(110)]])

    vocabulary = config.input_audio_transcription.custom_vocabulary
    assert vocabulary[0] == "Saúde Digital"
    assert len(vocabulary) == 100
    assert len(vocabulary) == len(set(vocabulary))


def test_legacy_gemini_model_setting_is_migrated(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-transcribe-live")

    engine = GeminiEngine()

    assert engine.status().model == "gemini-4-live"


def test_empty_gemini_response_is_reported_as_transcription_failure():
    engine = _engine_with(FakeSession(transcript=""))
    engine._max_attempts = 1
    samples = array.array("f", [0.0] * 1_600)

    with pytest.raises(GeminiTranscriptionError, match="sem retornar uma transcrição"):
        asyncio.run(engine.transcribe_samples(samples, 16_000))


def test_transcription_failure_is_wrapped_after_retries():
    engine = GeminiEngine()
    engine._api_key = "chave-de-teste"
    engine._state = "ready"
    engine._max_attempts = 2
    engine._final_grace_seconds = 0.0
    attempts = {"count": 0}

    def failing_connect(**_kwargs):
        attempts["count"] += 1
        raise RuntimeError("rede indisponível")

    engine._client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=failing_connect))
    )

    with pytest.raises(GeminiTranscriptionError):
        asyncio.run(
            engine.transcribe_samples(array.array("f", [0.0] * 1_600), 16_000)
        )

    assert attempts["count"] == 2
    assert engine._detail


def test_timeout_covers_audio_upload_as_well_as_transcription_response():
    class SlowSendSession(FakeSession):
        async def send_realtime_input(self, *, audio=None, audio_stream_end=None) -> None:
            if audio is not None:
                await asyncio.sleep(0.2)
            await super().send_realtime_input(audio=audio, audio_stream_end=audio_stream_end)

    engine = _engine_with(SlowSendSession())
    engine._timeout_seconds = 0.05
    engine._max_attempts = 1

    with pytest.raises(GeminiTranscriptionError):
        asyncio.run(engine.transcribe_samples(array.array("f", [0.0] * 1_600), 16_000))
