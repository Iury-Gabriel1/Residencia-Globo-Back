import base64
import json
from pathlib import Path

import faster_whisper
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import main
from alignment import AlignmentResult, AlignmentTracker, align_transcript, normalize_words, page_words
from transcription.faster_whisper_engine import FasterWhisperEngine
from transcription.nemotron_engine import NemotronEngine


RUNDOWN_PATH = Path(__file__).parents[2] / "Residencia-Globo-Front/src/data/stories.json"


def load_rundown() -> list[dict]:
    stories = json.loads(RUNDOWN_PATH.read_text(encoding="utf-8"))
    return stories


def test_health_and_asr_status_are_observable_without_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-de-teste-nao-expor")

    with TestClient(main.app) as client:
        health = client.get("/api/health").json()
        status_response = client.get("/api/asr/status")
        status = status_response.json()

    assert health["status"] == "ok"
    assert health["database"] == "ok"
    assert health["asr"]["engine"]
    assert status_response.status_code == 200
    assert {engine["name"] for engine in status["engines"]} >= {"nemotron", "faster-whisper"}
    assert "secret-de-teste-nao-expor" not in status_response.text
    for engine in status["engines"]:
        assert isinstance(engine["model"], str)


def test_websocket_rejects_unexpected_origin(monkeypatch):
    monkeypatch.setattr(main, "allowed_origins", ["https://teleprompter.example"])

    with TestClient(main.app) as client:
        with pytest.raises(WebSocketDisconnect) as denial:
            with client.websocket_connect(
                "/ws/origin-test", headers={"origin": "https://site-hostil.example"}
            ):
                pass

    assert denial.value.code == 1008


def test_stale_revision_conflict_and_duplicate_messages():
    rundown = load_rundown()

    with TestClient(main.app) as client:
        imported = client.post("/api/sessions/conflito/rundown", json={"stories": rundown})
        assert imported.status_code == 200

        with client.websocket_connect("/ws/conflito") as websocket:
            welcome = websocket.receive_json()
            state = welcome["state"]
            assert state["revision"] > 0

            message = {
                "type": "sync",
                "state": state,
                "baseRevision": 0,
                "clientId": "cliente-antigo",
                "messageId": "mensagem-unica",
            }
            websocket.send_json(message)
            conflict = websocket.receive_json()
            assert conflict["type"] == "conflict"
            assert conflict["state"]["revision"] == state["revision"]

            websocket.send_json(
                {
                    **message,
                    "clientId": "cliente-atual",
                    "baseRevision": state["revision"],
                }
            )
            duplicate = websocket.receive_json()
            assert duplicate["type"] == "state"
            assert duplicate["duplicate"] is True


def test_transcription_persists_alignment_event_and_broadcasts_it(monkeypatch):
    rundown = load_rundown()
    words = page_words(rundown[0], rundown[0]["pages"][0])[:6]
    assert len(words) >= 4
    transcript = " ".join(words)

    monkeypatch.setattr(main, "transcribe_pcm16_bytes", lambda *_args: transcript)

    with TestClient(main.app) as client:
        assert client.post("/api/sessions/eventos-dedup-test/rundown", json={"stories": rundown}).status_code == 200
        with client.websocket_connect("/ws/eventos-dedup-test") as monitor:
            monitor.receive_json()
            with client.websocket_connect("/ws/eventos-dedup-test/transcription") as transcriber:
                ready = transcriber.receive_json()
                assert ready["type"] == "session.updated"
                audio = base64.b64encode(b"\x00\x00" * 1600).decode("ascii")
                transcriber.send_json({"type": "input_audio_buffer.append", "audio": audio})
                transcriber.send_json({"type": "input_audio_buffer.commit"})
                assert transcriber.receive_json()["type"] == "input_audio_buffer.committed"
                assert transcriber.receive_json()["type"] == "transcription.started"
                assert transcriber.receive_json()["type"] == "conversation.item.input_audio_transcription.delta"
                assert transcriber.receive_json()["type"] == "conversation.item.input_audio_transcription.completed"

                # O alinhamento é persistido mesmo se o microfone cair depois do commit.
                alignment = monitor.receive_json()
                assert alignment["type"] == "alignment"
            assert alignment["alignment"]["intent"] == "continuation"
            assert alignment["alignment"]["confidence"] >= 0.55

            events = client.get("/api/sessions/eventos-dedup-test/events?limit=5").json()["events"]
            assert events == []


def test_alignment_detects_continuity_omission_repetition_and_improvisation():
    stories = [
        {
            "id": "s1",
            "headline": "Primeira matéria",
            "pages": [
                {"id": "p1", "label": "Abertura", "title": "Abertura", "text": " ".join(f"palavra{i:02d}" for i in range(30)), "keywords": []},
                {"id": "p2", "label": "Desdobramento", "title": "Desdobramento", "text": " ".join(f"segunda{i:02d}" for i in range(30)), "keywords": []},
            ],
        },
        {
            "id": "s2",
            "headline": "Segunda matéria",
            "pages": [
                {"id": "p3", "label": "Outra", "title": "Outra", "text": " ".join(f"terceira{i:02d}" for i in range(30)), "keywords": []}
            ],
        },
    ]

    first_words = page_words(stories[0], stories[0]["pages"][0])
    continuation = align_transcript(stories, 0, 0, 0, " ".join(first_words[:6]))
    omission = align_transcript(stories, 0, 0, 0, " ".join(first_words[8:14]))
    repetition = align_transcript(stories, 0, 0, 24, " ".join(first_words[:6]))
    page_change = align_transcript(stories, 0, 0, 0, " ".join(page_words(stories[0], stories[0]["pages"][1])[:6]))
    story_change = align_transcript(stories, 0, 0, 0, " ".join(page_words(stories[1], stories[1]["pages"][0])[:6]))
    resumption = align_transcript(stories, 0, 1, 0, " ".join(first_words[:6]))
    improvisation = align_transcript(stories, 0, 0, 0, "assunto totalmente diverso sem relação alguma com o espelho")

    assert continuation.intent == "continuation"
    assert omission.intent == "omission"
    assert repetition.intent == "repetition"
    assert page_change.intent == "page_change"
    assert story_change.intent == "story_change"
    assert resumption.intent == "resumption"
    assert improvisation.intent == "waiting"
    assert normalize_words("Palavra, palavra!") == ["palavra", "palavra"]
    assert all(result.confidence >= 0 for result in (continuation, omission, repetition, page_change, story_change, resumption, improvisation))


def test_alignment_distinguishes_natural_variation_and_real_addition():
    stories = [{
        "id": "s1",
        "headline": "Tecnologia",
        "pages": [{
            "id": "p1",
            "label": "Abertura",
            "title": "Abertura",
            "text": "Hoje acontece a apresentação dos novos projetos de tecnologia",
            "keywords": [],
        }],
    }]

    natural = align_transcript(
        stories,
        0,
        0,
        0,
        "Hoje teremos a apresentação dos novos projetos de tecnologia",
    )
    addition = align_transcript(
        stories,
        0,
        0,
        0,
        "Hoje acontece a apresentação dos novos projetos de tecnologia e também teremos uma entrevista especial com os convidados",
    )

    assert natural.intent in {"continuation", "waiting"}
    assert addition.intent == "improvisation"
    assert addition.confidence >= 0.75


def test_alignment_tracker_requires_stability_for_jumps():
    tracker = AlignmentTracker(stability=2)
    candidate = AlignmentResult("page_change", 0.9, 0, 1, 0, 10, "próximas palavras", "Possível mudança de página.")

    tracker.feed(candidate)
    assert tracker.should_apply(candidate) is False
    tracker.feed(candidate)
    assert tracker.should_apply(candidate) is True

    tracker.reset()
    assert tracker.should_apply(candidate) is False


def test_fallback_engine_actually_loads_model_instance(monkeypatch):
    class FakeWhisperModel:
        def __init__(self, name: str, **_kwargs):
            self.name = name

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)

    engine = FasterWhisperEngine()
    engine.ensure_ready_sync()

    status = engine.status()
    assert status.state == "ready"
    assert status.available is True
    assert status.model == engine._model_id
    assert engine._model is not None
    assert not isinstance(engine._model, str)


def test_nemotron_status_is_json_serializable():
    engine = NemotronEngine()
    payload = engine.status().as_dict()

    assert payload["name"] == "nemotron"
    assert payload["model"] == engine._path
    assert isinstance(payload["model"], str)
    assert json.loads(json.dumps(payload)) == payload


def test_invalid_session_ids_payloads_and_commands_are_rejected():
    rundown = load_rundown()
    duplicated = json.loads(json.dumps(rundown))
    duplicated.append(json.loads(json.dumps(duplicated[0])))

    with TestClient(main.app) as client:
        assert client.get("/api/sessions/invalid%20id/state").status_code == 400
        assert client.post("/api/sessions/valid/rundown", json={"stories": duplicated}).status_code == 422
        assert client.post(
            "/api/transcriptions",
            data={"model": "modelo-inexistente"},
            files={"audio": ("voz.wav", b"RIFFfake", "audio/wav")},
        ).status_code == 400

        with client.websocket_connect("/ws/validacao") as websocket:
            websocket.receive_json()
            websocket.send_json({
                "type": "sync",
                "clientId": "cliente-invalido",
                "messageId": "estado-invalido",
                "state": {"fontSize": 5, "scrollPosition": 2},
            })
            response = websocket.receive_json()
            assert response["type"] == "error"
            assert "Mensagem inválida" in response["message"]

            websocket.send_json({
                "type": "command",
                "clientId": "cliente-invalido",
                "messageId": "comando-invalido",
                "command": "drop_database",
            })
            response = websocket.receive_json()
            assert response["type"] == "error"
            assert "Comando não reconhecido" in response["message"]
