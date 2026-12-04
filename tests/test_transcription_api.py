from pathlib import Path

from fastapi.testclient import TestClient

import main
import transcription
from transcription.audio_processor import decode_audio_bytes, write_wav


def test_transcribe_audio_uses_gemini(monkeypatch):
    received: dict[str, object] = {}

    def fake_transcribe(contents: bytes, suffix: str, model: str) -> str:
        received["contents"] = contents
        received["suffix"] = suffix
        received["model"] = model
        return "Texto reconhecido."

    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(main, "transcribe_audio_bytes", fake_transcribe)
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.wav", b"audio-content", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "Texto reconhecido.", "model": "gemini-test"}
    assert received == {
        "contents": b"audio-content",
        "suffix": ".wav",
        "model": "gemini",
    }


def test_transcribe_audio_accepts_explicit_gemini(monkeypatch):
    received: list[str] = []
    monkeypatch.setattr(
        main,
        "transcribe_audio_bytes",
        lambda _contents, _suffix, model: received.append(model) or "Texto Gemini.",
    )
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.wav", b"audio-content", "audio/wav")},
            data={"model": "gemini"},
        )

    assert response.status_code == 200
    assert received == ["gemini"]


def test_transcription_response_reports_migrated_gemini_model(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-transcribe-live")
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda *_args: "Texto Gemini.")

    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.wav", b"audio-content", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "gemini-4-live"


def test_transcribe_audio_rejects_unknown_model():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.wav", b"audio-content", "audio/wav")},
            data={"model": "unknown"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Modelo de transcrição inválido."


def test_transcription_is_independent_of_openai_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda *_args: "Texto Gemini.")
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.wav", b"audio-content", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json()["text"] == "Texto Gemini."


def test_transcription_rejects_unsupported_audio_format():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={"audio": ("gravacao.ogg", b"audio-content", "audio/ogg")},
        )

    assert response.status_code == 415


def test_transcription_rejects_audio_over_25_mb():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/transcriptions",
            files={
                "audio": (
                    "gravacao.wav",
                    b"a" * (25 * 1024 * 1024 + 1),
                    "audio/wav",
                )
            },
        )

    assert response.status_code == 413


def test_realtime_transcription_defaults_to_gemini(monkeypatch):
    received: list[bytes] = []

    def fake_transcribe(contents: bytes, sample_rate: int, model: str) -> str:
        received.append(contents)
        assert sample_rate == transcription.SAMPLE_RATE
        assert model == "gemini"
        return "Texto reconhecido ao vivo."

    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(main, "transcribe_pcm16_bytes", fake_transcribe)
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/integration-test/transcription") as websocket:
            ready = websocket.receive_json()
            websocket.send_json(
                {"type": "input_audio_buffer.append", "audio": "AQACAAMA"}
            )
            websocket.send_json({"type": "input_audio_buffer.commit"})
            committed = websocket.receive_json()
            started = websocket.receive_json()
            delta = websocket.receive_json()
            completed = websocket.receive_json()

    assert ready["type"] == "session.updated"
    assert ready["model"] == "gemini-test"
    assert ready["engine"] == "gemini"
    assert committed["type"] == "input_audio_buffer.committed"
    assert started["type"] == "transcription.started"
    assert delta == {
        "type": "conversation.item.input_audio_transcription.delta",
        "item_id": committed["item_id"],
        "delta": "Texto reconhecido ao vivo.",
    }
    assert completed == {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": committed["item_id"],
        "transcript": "Texto reconhecido ao vivo.",
    }
    assert received == [b"\x01\x00\x02\x00\x03\x00"]


def test_pcm_audio_is_decodable_by_pyav(tmp_path: Path):
    pcm16 = b"\x00\x00" * 2_400  # 100 ms de silêncio a 24 kHz
    path = tmp_path / "audio.wav"
    write_wav(path, pcm16, transcription.SAMPLE_RATE)

    decoded = decode_audio_bytes(
        path.read_bytes(), ".wav", transcription.SAMPLE_RATE
    )

    assert len(decoded) == len(pcm16)
    assert len(decoded) % 2 == 0


def test_long_file_is_transcribed_in_bounded_chunks(monkeypatch, tmp_path: Path):
    import asyncio

    pcm16 = b"\x00\x00" * (transcription.SAMPLE_RATE * 45)  # 45 s de silêncio
    path = tmp_path / "long.wav"
    write_wav(path, pcm16, transcription.SAMPLE_RATE)
    chunk_sizes: list[int] = []

    async def fake_ready() -> None:
        return None

    async def fake_samples(samples, sample_rate, **_kwargs) -> str:
        chunk_sizes.append(len(samples) / 2 / sample_rate)
        assert sample_rate == transcription.SAMPLE_RATE
        return "trecho"

    monkeypatch.setattr(transcription.service._gemini, "ensure_ready", fake_ready)
    monkeypatch.setattr(transcription.service._gemini, "transcribe_samples", fake_samples)

    text = asyncio.run(
        transcription.service.transcribe_file(path.read_bytes(), ".wav")
    )

    assert text == "trecho trecho trecho"
    assert len(chunk_sizes) == 3
    assert all(seconds <= transcription.transcription_service.FILE_CHUNK_SECONDS for seconds in chunk_sizes)
