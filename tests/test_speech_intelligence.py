import asyncio
import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from database import SpeechEventRecord, session_factory
from speech_metrics import compute_segment_metrics
from vad import VoiceActivityDetector

RUNDOWN_PATH = Path(__file__).parents[2] / "Residencia-Globo-Front/src/data/stories.json"


def load_rundown() -> list[dict]:
    return json.loads(RUNDOWN_PATH.read_text(encoding="utf-8"))


def test_engine_resolution_is_gemini_only():
    assert main.asr_service.resolve_model("auto") == "gemini"
    assert main.asr_service.resolve_model("gemini") == "gemini"
    assert main.asr_service.resolve_model(None) == "gemini"
    assert main.asr_service.resolve_model("") == "gemini"
    with pytest.raises(ValueError):
        main.asr_service.resolve_model("whisper")
    with pytest.raises(ValueError):
        main.asr_service.resolve_model("nemotron")


def test_gemini_engine_is_visible_but_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    gemini = main.asr_service._gemini
    gemini._api_key = ""
    status = gemini.status()
    assert status.name == "gemini"
    assert status.available is False


def test_ppm_uses_real_duration_and_pause():
    metrics = compute_segment_metrics("Um dois três quatro cinco seis", 12_000, 4_000)
    assert metrics.words == 6
    assert metrics.durationMs == 12_000
    assert metrics.pauseMs == 4_000
    assert metrics.ppm == pytest.approx(30.0)
    assert metrics.articulationPpm == pytest.approx(45.0)
    assert metrics.startedAt is None


def test_vad_detects_silence_before_speech():
    detector = VoiceActivityDetector()
    silence = b"\x00\x00" * 2400  # 100 ms
    speech = b"\x00\x40" * 2400
    assert detector.feed(silence) is False
    assert detector.feed(speech) is True
    speaking, pause_ms = detector.commit()
    assert speaking is True
    assert 90 <= pause_ms <= 110


def test_transcription_websocket_accepts_multiple_commits(monkeypatch):
    transcripts = iter(["Primeiro trecho reconhecido.", "Segundo trecho reconhecido."])

    def fake_transcribe(contents: bytes, sample_rate: int, model: str) -> str:
        return next(transcripts)

    monkeypatch.setattr(main, "transcribe_pcm16_bytes", fake_transcribe)
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/multi-commit/transcription") as websocket:
            assert websocket.receive_json()["type"] == "session.updated"
            results = []
            for _ in range(2):
                websocket.send_json(
                    {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x40" * 4800).decode()}
                )
                websocket.send_json({"type": "input_audio_buffer.commit"})
                assert websocket.receive_json()["type"] == "input_audio_buffer.committed"
                assert websocket.receive_json()["type"] == "transcription.started"
                delta = websocket.receive_json()
                assert websocket.receive_json()["type"] == "conversation.item.input_audio_transcription.completed"
                results.append(delta["delta"])
            metrics = client.get("/api/sessions/multi-commit/speech").json()["metrics"]

    assert results == ["Primeiro trecho reconhecido.", "Segundo trecho reconhecido."]
    assert metrics["words"] == 3
    assert metrics["ppm"] > 0


def test_realtime_segment_id_deduplicates_replayed_commit(monkeypatch):
    calls = []

    def fake_transcribe(contents: bytes, sample_rate: int, model: str) -> str:
        calls.append((len(contents), sample_rate, model))
        return "Trecho confirmado único."

    monkeypatch.setattr(main, "transcribe_pcm16_bytes", fake_transcribe)
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/dedup-transcription/transcription") as websocket:
            websocket.receive_json()
            websocket.send_json({"type": "ping", "timestamp": "2026-12-01T23:00:00Z"})
            pong = websocket.receive_json()
            assert pong["type"] == "pong"

            websocket.send_json({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x00\x40" * 4800).decode(),
                "segment_id": "segment-stable-001",
                "sequence": 1,
            })
            websocket.send_json({"type": "input_audio_buffer.commit", "segment_id": "segment-stable-001", "sequence": 1})
            assert websocket.receive_json()["type"] == "input_audio_buffer.committed"
            assert websocket.receive_json()["type"] == "transcription.started"
            assert websocket.receive_json()["type"] == "conversation.item.input_audio_transcription.delta"
            completed = websocket.receive_json()
            assert completed["transcript"] == "Trecho confirmado único."

            websocket.send_json({"type": "input_audio_buffer.commit", "segment_id": "segment-stable-001", "sequence": 1})
            duplicate = websocket.receive_json()
            repeated = websocket.receive_json()
            assert duplicate["duplicate"] is True
            assert repeated["duplicate"] is True
            assert repeated["transcript"] == "Trecho confirmado único."

    assert len(calls) == 1


def test_speech_event_delete_is_idempotent_and_broadcasts(monkeypatch):
    rundown = load_rundown()
    with TestClient(main.app) as client:
        assert client.post("/api/sessions/delete-sync/rundown", json={"stories": rundown}).status_code == 200

        async def create_event() -> int:
            async with session_factory() as db:
                record = SpeechEventRecord(
                    session_id="delete-sync",
                    intent="improvisation",
                    confidence=0.82,
                    transcript="texto improvisado",
                    message="Trecho adicional reconhecido",
                    story_id=rundown[0]["id"],
                    page_id=rundown[0]["pages"][0]["id"],
                    metrics={"status": "saved", "spokenText": "texto improvisado"},
                )
                db.add(record)
                await db.commit()
                await db.refresh(record)
                return record.id

        event_id = asyncio.run(create_event())
        with client.websocket_connect("/ws/delete-sync") as monitor:
            monitor.receive_json()
            deleted = client.delete(f"/api/sessions/delete-sync/events/{event_id}")
            assert deleted.status_code == 200
            assert deleted.json()["deleted"] is True
            notification = monitor.receive_json()
            assert notification["type"] == "speech_event_deleted"
            assert notification["eventId"] == event_id

        assert client.get("/api/sessions/delete-sync/events").json()["events"] == []
        repeated = client.delete(f"/api/sessions/delete-sync/events/{event_id}")
        assert repeated.json()["duplicate"] is True


def test_manual_control_blocks_ai_and_requires_explicit_resume():
    rundown = load_rundown()
    story = rundown[0]
    page = story["pages"][0]
    spoken = " ".join(page["text"].split()[:10])
    with TestClient(main.app) as client:
        imported = client.post("/api/sessions/dr-test/rundown", json={"stories": rundown})
        assert imported.status_code == 200
        main.last_alignment_by_session["dr-test"] = {
            "storyIndex": 0,
            "pageIndex": 0,
            "cursorWord": 8,
            "confidenceLevel": "high",
        }
        with client.websocket_connect("/ws/dr-test") as websocket:
            websocket.receive_json()
            websocket.send_json(
                {
                    "type": "command",
                    "clientId": "operador",
                    "messageId": "take-1",
                    "seq": 1,
                    "baseRevision": imported.json()["state"]["revision"],
                    "command": "take_control",
                }
            )
            controlled = websocket.receive_json()["state"]
        assert controlled["operatorOverride"] is True
        assert "dr-test" not in main.last_alignment_by_session

        alignment = asyncio.run(
            main.apply_speech_alignment(
                "dr-test",
                spoken,
                duration_ms=5_000,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert alignment["applied"] is False
        assert alignment["manualHold"] is True
        assert alignment["metrics"]["words"] >= 8
        unchanged = client.get("/api/sessions/dr-test/state").json()["state"]
        assert unchanged["operatorOverride"] is True
        assert unchanged["scrollPosition"] == controlled["scrollPosition"]
        main.last_alignment_by_session["dr-test"] = {
            "storyIndex": 0,
            "pageIndex": 0,
            "cursorWord": 8,
            "confidenceLevel": "high",
        }

        resumed = client.post(
            "/api/sessions/dr-test/resume-ai",
            json={"baseRevision": unchanged["revision"]},
        )
        assert resumed.status_code == 200
        assert resumed.json()["ok"] is True
        assert resumed.json()["state"]["operatorOverride"] is False
        assert resumed.json()["state"]["paused"] is False
        assert "dr-test" not in main.last_alignment_by_session


def test_history_exposes_metrics_with_pagination():
    rundown = load_rundown()
    with TestClient(main.app) as client:
        assert client.post("/api/sessions/historico/rundown", json={"stories": rundown}).status_code == 200
        asyncio.run(
            main.apply_speech_alignment(
                "historico",
                " ".join(rundown[0]["pages"][0]["text"].split()[:8]),
                duration_ms=4_000,
                pause_ms=500,
                speech_detected=True,
            )
        )
        history = client.get("/api/sessions/historico/history?limit=1&offset=0").json()

    assert history["total"] >= 1
    assert history["limit"] == 1
    assert "ppm" in history["events"][0]["metrics"]


def test_reordering_keeps_stable_page_ids():
    rundown = load_rundown()
    with TestClient(main.app) as client:
        imported = client.post("/api/sessions/reorder-test/rundown", json={"stories": rundown})
        state = imported.json()["state"]
        story_id = state["editorialStories"][0]["id"]
        first_page = state["editorialStories"][0]["pages"][0]
        second_page = state["editorialStories"][0]["pages"][1]
        state["editorialStories"][0]["pages"] = [second_page, first_page]
        state["pageIndex"] = 0

        saved = client.post(
            "/api/sessions/reorder-test/state",
            json={"state": state, "baseRevision": state["revision"]},
        )
        assert saved.status_code == 200
        assert saved.json()["ok"] is True
        reloaded = client.get("/api/sessions/reorder-test/state").json()["state"]
        assert [page["id"] for page in reloaded["editorialStories"][0]["pages"]] == [
            second_page["id"],
            first_page["id"],
        ]
        assert reloaded["editorialStories"][0]["id"] == story_id
