import asyncio
import base64
from dataclasses import replace

from fastapi.testclient import TestClient

import main
from alignment import AlignmentResult


def _commit(websocket, audio: bytes = b"\x00\x40" * 4_800) -> dict:
    websocket.send_json(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}
    )
    websocket.send_json({"type": "input_audio_buffer.commit"})
    return websocket.receive_json()


def test_transcription_failure_is_isolated_and_capture_continues(monkeypatch):
    calls = {"count": 0}

    def fake_transcribe(_contents: bytes, _sample_rate: int, _model: str) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("falha simulada do Gemini")
        return "Segundo trecho reconhecido."

    monkeypatch.setattr(main, "transcribe_pcm16_bytes", fake_transcribe)
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/isolation/transcription") as websocket:
            assert websocket.receive_json()["type"] == "session.updated"

            committed = _commit(websocket)
            assert committed["type"] == "input_audio_buffer.committed"
            assert websocket.receive_json()["type"] == "transcription.started"
            failure = websocket.receive_json()
            assert failure["type"] == "error"
            assert failure["fatal"] is False
            assert failure["code"] == "transcription_failed"
            completed = websocket.receive_json()
            assert completed["type"] == "conversation.item.input_audio_transcription.completed"
            assert completed["transcript"] == ""

            # A mesma conexão continua aceitando o próximo trecho.
            committed = _commit(websocket)
            assert committed["type"] == "input_audio_buffer.committed"
            assert websocket.receive_json()["type"] == "transcription.started"
            delta = websocket.receive_json()
            assert delta["delta"] == "Segundo trecho reconhecido."
            completed = websocket.receive_json()
            assert completed["transcript"] == "Segundo trecho reconhecido."

    assert calls["count"] == 2


def test_auto_start_requires_strong_stable_match():
    strong = AlignmentResult(
        "continuation",
        0.92,
        0,
        0,
        8,
        100,
        "próximas palavras",
        "Leitura confirmada.",
        confidence_level="high",
        matched_words=8,
        matched_content_words=5,
    )
    assert main.should_auto_start_reading(
        strong, paused=True, manual_hold=False, should_apply=True
    )

    # Pausa manual, override do operador, baixa confiança, poucas palavras ou
    # intenção de improviso nunca liberam a rolagem automática.
    assert not main.should_auto_start_reading(
        strong, paused=False, manual_hold=False, should_apply=True
    )
    assert not main.should_auto_start_reading(
        strong, paused=True, manual_hold=True, should_apply=True
    )
    assert not main.should_auto_start_reading(
        replace(strong, confidence_level="medium"),
        paused=True,
        manual_hold=False,
        should_apply=True,
    )
    assert not main.should_auto_start_reading(
        replace(strong, matched_words=3),
        paused=True,
        manual_hold=False,
        should_apply=True,
    )
    assert not main.should_auto_start_reading(
        replace(strong, intent="improvisation"),
        paused=True,
        manual_hold=False,
        should_apply=True,
    )
    assert not main.should_auto_start_reading(
        replace(strong, confidence=0.6),
        paused=True,
        manual_hold=False,
        should_apply=True,
    )
    # Uma correspondência em outra matéria ou muito à frente do ponto
    # confirmado não dispara a leitura.
    assert not main.should_auto_start_reading(
        strong,
        paused=True,
        manual_hold=False,
        should_apply=True,
        current_story=1,
    )
    assert not main.should_auto_start_reading(
        replace(strong, cursor_word=80),
        paused=True,
        manual_hold=False,
        should_apply=True,
        current_cursor=0,
    )


def _auto_start_stories() -> list[dict]:
    return [
        {
            "id": "s1",
            "code": "A01",
            "headline": "Saúde Digital",
            "category": "Cidade",
            "tone": "Informativo",
            "guidance": "",
            "pages": [
                {
                    "id": "p1",
                    "title": "Abertura",
                    "label": "PÁGINA 1",
                    "text": (
                        "Bom dia a todos. Hoje vamos apresentar a nossa nova plataforma. "
                        "Nosso objetivo é facilitar o acesso dos pacientes aos profissionais de saúde. "
                        "Com o agendamento digital, cada cidadão pode escolher o melhor horário perto de casa."
                    ),
                    "secondary": (
                        "Além disso, as unidades básicas receberam novos equipamentos para atendimento rápido "
                        "e integração completa com o prontuário eletrônico municipal."
                    ),
                    "keywords": ["saúde", "plataforma"],
                }
            ],
        }
    ]


def test_confident_match_unpauses_session_and_marks_auto_started():
    with TestClient(main.app) as client:
        assert (
            client.post(
                "/api/sessions/auto-start/rundown", json={"stories": _auto_start_stories()}
            ).status_code
            == 200
        )
        initial = client.get("/api/sessions/auto-start/state").json()["state"]
        assert initial["paused"] is True

        event = asyncio.run(
            main.apply_speech_alignment(
                "auto-start",
                "Bom dia a todos. Hoje vamos apresentar a nossa nova plataforma.",
                duration_ms=4000,
                pause_ms=0,
                speech_detected=True,
            )
        )

        assert event is not None
        assert event["autoStarted"] is True, {
            key: event.get(key)
            for key in ("intent", "confidence", "confidenceLevel", "matchedWords", "applied")
        }
        assert event["manualHold"] is False
        resumed = client.get("/api/sessions/auto-start/state").json()["state"]
        assert resumed["paused"] is False


def test_noise_while_paused_does_not_start_reading():
    with TestClient(main.app) as client:
        assert (
            client.post(
                "/api/sessions/noise-start/rundown", json={"stories": _auto_start_stories()}
            ).status_code
            == 200
        )
        assert client.get("/api/sessions/noise-start/state").json()["state"]["paused"] is True

        event = asyncio.run(
            main.apply_speech_alignment(
                "noise-start",
                "eh entao bom",
                duration_ms=800,
                pause_ms=0,
                speech_detected=True,
            )
        )

        assert event is not None
        assert event["autoStarted"] is False
        assert client.get("/api/sessions/noise-start/state").json()["state"]["paused"] is True
