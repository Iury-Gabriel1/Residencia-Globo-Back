import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

import main
from alignment import SessionAlignmentEngine, align_transcript, page_body_offset, page_words


def _sample_stories() -> list[dict]:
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
                },
                {
                    "id": "p2",
                    "title": "Expansão",
                    "label": "PÁGINA 2",
                    "text": (
                        "Na segunda etapa do programa, mais vinte bairros serão atendidos ainda neste semestre. "
                        "As equipes passaram por treinamento intensivo para garantir agilidade."
                    ),
                    "keywords": ["expansão"],
                },
            ],
        },
        {
            "id": "s2",
            "code": "A02",
            "headline": "Mobilidade Urbana",
            "category": "Cidade",
            "tone": "Informativo",
            "guidance": "",
            "pages": [
                {
                    "id": "p3",
                    "title": "Corredor Expresso",
                    "label": "PÁGINA 1",
                    "text": (
                        "Na segunda etapa do programa, os corredores de ônibus terão prioridade semafórica "
                        "nos horários de maior movimento da manhã e da tarde."
                    ),
                    "keywords": ["ônibus"],
                }
            ],
        },
    ]


def test_paraphrase_matches_script_with_high_confidence_and_no_false_improvisation():
    stories = _sample_stories()
    res = align_transcript(
        stories,
        0,
        0,
        8,
        "A nossa intenção é tornar mais fácil o acesso dos pacientes aos profissionais da área da saúde.",
    )
    assert res.intent == "continuation"
    assert res.confidence >= 0.60
    assert res.confidence_level in {"high", "medium"}
    assert res.story_index == 0
    assert res.page_index == 0
    assert res.cursor_word > 15


def test_long_page_does_not_degrade_alignment_confidence():
    long_body = " ".join(f"termo{i:03d}" for i in range(180))
    stories = [
        {
            "id": "s_long",
            "code": "L01",
            "headline": "Reportagem Especial",
            "pages": [
                {
                    "id": "p_long",
                    "title": "Bloco Único",
                    "label": "TEXTO LONGO",
                    "text": long_body,
                    "keywords": [],
                }
            ],
        }
    ]
    spoken = " ".join(f"termo{i:03d}" for i in range(120, 128))
    res = align_transcript(stories, 0, 0, 118, spoken)
    assert res.intent == "continuation"
    assert res.confidence >= 0.80
    assert res.cursor_word >= 128


def test_isolated_single_word_or_ambiguous_phrase_never_jumps_pages():
    stories = _sample_stories()
    short = align_transcript(stories, 0, 0, 5, "saúde")
    assert short.intent == "waiting"
    assert short.page_index == 0

    ambiguous = align_transcript(stories, 0, 0, 5, "na segunda etapa do programa")
    assert ambiguous.intent == "waiting"
    assert ambiguous.confidence_level == "ambiguous"
    assert ambiguous.story_index == 0
    assert ambiguous.page_index == 0


def test_exact_short_phrase_advances_cursor_without_jumping_to_a_different_page():
    stories = _sample_stories()
    stories[0]["pages"][0]["text"] = "A prefeitura abriu novas unidades para atendimento."

    result, should_apply, _ = SessionAlignmentEngine().process(
        stories, 0, 0, 0, "A prefeitura"
    )

    expected_end = page_words(stories[0], stories[0]["pages"][0]).index("prefeitura") + 1
    assert result.intent == "continuation"
    assert should_apply is True
    assert result.confidence_level == "high"
    assert result.cursor_word == expected_end
    assert result.matched_words == 2


def test_short_phrase_outside_current_script_does_not_move_the_cursor():
    stories = _sample_stories()

    result = align_transcript(stories, 0, 0, 0, "A prefeitura")

    assert result.intent == "waiting"
    assert result.cursor_word == 0


def test_speaking_another_page_title_switches_immediately_and_starts_at_its_body():
    stories = _sample_stories()

    result, should_apply, _ = SessionAlignmentEngine().process(
        stories, 0, 0, 8, "Expansão"
    )

    assert result.intent == "page_change"
    assert result.page_title_match is True
    assert result.page_index == 1
    assert result.cursor_word == page_body_offset(stories[0], stories[0]["pages"][1])
    assert should_apply is True


def test_spoken_page_title_with_navigation_words_switches_to_unique_page():
    stories = _sample_stories()

    result, should_apply, _ = SessionAlignmentEngine().process(
        stories, 0, 0, 8, "Agora vamos para a página Expansão"
    )

    assert result.intent == "page_change"
    assert result.page_title_match is True
    assert result.page_index == 1
    assert should_apply is True


def test_page_title_alignment_updates_the_session_page_and_identifies_its_script():
    stories = _sample_stories()
    with TestClient(main.app) as client:
        imported = client.post(
            "/api/sessions/page-title-live/rundown",
            json={"stories": stories},
        )
        assert imported.status_code == 200

        event = asyncio.run(
            main.apply_speech_alignment(
                "page-title-live",
                "Agora vamos para a página Expansão",
                duration_ms=2_500,
                speech_detected=True,
            )
        )

        saved = client.get("/api/sessions/page-title-live/state").json()["state"]

    assert event is not None
    assert event["applied"] is True
    assert event["storyId"] == stories[0]["id"]
    assert event["pageId"] == stories[0]["pages"][1]["id"]
    assert saved["pageIndex"] == 1


def test_duplicate_page_titles_are_not_used_as_automatic_jump_targets():
    stories = _sample_stories()
    stories[1]["pages"][0]["title"] = "Expansão"

    result = align_transcript(stories, 0, 0, 8, "Expansão")

    assert result.intent == "waiting"
    assert result.page_index == 0


def test_fuzzy_page_title_match_requires_two_stable_observations():
    stories = _sample_stories()
    engine = SessionAlignmentEngine()

    first, first_applied, _ = engine.process(stories, 0, 0, 8, "Exansao")
    second, second_applied, _ = engine.process(stories, 0, 0, 8, "Exansao")

    assert first.page_title_match is True
    assert first.confidence < 0.94
    assert first_applied is False
    assert second_applied is True
    assert second.page_index == 1


def test_transcription_vocabulary_prioritizes_active_page_and_limits_to_one_hundred():
    stories = _sample_stories()
    stories[0]["pages"][0]["keywords"] = ["prontuário eletrônico"]
    stories[0]["pages"][1]["keywords"] = [f"termo {index}" for index in range(120)]

    vocabulary = main.transcription_vocabulary({
        "editorialStories": stories,
        "selectedStory": 0,
        "pageIndex": 1,
    })

    assert vocabulary[:3] == ["Saúde Digital", "Expansão", "segunda"]
    assert len(vocabulary) == 100
    assert len(vocabulary) == len(set(vocabulary))
    assert "treinamento" in vocabulary


def test_transcription_vocabulary_tracks_the_last_aligned_word(monkeypatch):
    body = " ".join(f"termo{index:03d}" for index in range(180))
    stories = [{
        "id": "s1",
        "headline": "Reportagem especial",
        "pages": [{
            "id": "p1",
            "title": "Bloco único",
            "label": "TEXTO",
            "text": body,
            "keywords": [],
        }],
    }]

    state = {
        "editorialStories": stories,
        "selectedStory": 0,
        "pageIndex": 0,
        "scrollPosition": 0,
    }
    monkeypatch.setitem(main.last_alignment_by_session, "vocabulary-cursor", {
        "storyIndex": 0,
        "pageIndex": 0,
        "cursorWord": 150,
        "confidenceLevel": "high",
    })

    vocabulary = main.session_transcription_vocabulary("vocabulary-cursor", state)

    assert "termo000" not in vocabulary
    assert "termo150" in vocabulary


def test_inline_improvisation_extracts_added_text_and_preserves_cursor():
    stories = _sample_stories()
    res = align_transcript(
        stories,
        0,
        0,
        0,
        (
            "Bom dia a todos. Antes de começar gostaria de agradecer a presença de cada um de vocês. "
            "Hoje vamos apresentar a nossa nova plataforma."
        ),
    )
    assert res.intent == "improvisation"
    assert res.confidence >= 0.70
    assert "agradecer" in res.improvised_text.lower()
    assert "plataforma" not in res.improvised_text.lower()
    assert res.cursor_word > 0


def test_session_engine_consolidates_long_improvisation_and_recovers_sync():
    stories = _sample_stories()
    with TestClient(main.app) as client:
        assert client.post("/api/sessions/improv-consolidation/rundown", json={"stories": stories}).status_code == 200
        client.post("/api/sessions/improv-consolidation/resume-ai", json={})

        # 1. Leitura inicial normal
        r1 = asyncio.run(
            main.apply_speech_alignment(
                "improv-consolidation",
                "Bom dia a todos. Hoje vamos apresentar a nossa nova plataforma.",
                duration_ms=4000,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert r1["intent"] == "continuation"

        # 2. Ruído / hesitação curta NÃO deve gerar improviso
        r_noise = asyncio.run(
            main.apply_speech_alignment(
                "improv-consolidation",
                "eh entao bom",
                duration_ms=800,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert r_noise["intent"] == "waiting"
        assert client.get("/api/sessions/improv-consolidation/events").json()["events"] == []

        # 3. Improviso longo em dois segmentos consecutivos -> consolida em UM único registro
        r_imp1 = asyncio.run(
            main.apply_speech_alignment(
                "improv-consolidation",
                "Quero aproveitar esse momento para explicar uma situação muito importante sobre o atendimento nos bairros",
                duration_ms=3000,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert r_imp1["intent"] == "improvisation"
        first_event_id = r_imp1.get("eventId")
        assert first_event_id is not None

        r_imp2 = asyncio.run(
            main.apply_speech_alignment(
                "improv-consolidation",
                "atendimento nos bairros que começou ontem com apoio das associações locais",
                duration_ms=3000,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert r_imp2["intent"] == "improvisation"
        assert r_imp2.get("eventId") == first_event_id

        # 4. Retorno ao roteiro pulando para trecho adiante -> finaliza improviso com nextText e avança posição
        r_return = asyncio.run(
            main.apply_speech_alignment(
                "improv-consolidation",
                "Com o agendamento digital, cada cidadão pode escolher o melhor horário perto de casa.",
                duration_ms=4000,
                pause_ms=400,
                speech_detected=True,
            )
        )
        assert r_return["intent"] in {"continuation", "omission"}
        assert r_return["applied"] is True

        events_resp = client.get("/api/sessions/improv-consolidation/events?order=asc").json()
        improv_events = [ev for ev in events_resp["events"] if ev["intent"] == "improvisation"]
        assert len(improv_events) == 1
        ev = improv_events[0]
        assert "explicar uma situação muito importante" in ev["improvisedText"]
        assert "associações locais" in ev["improvisedText"]
        assert ev["pageLabel"] == "PÁGINA 1"
        assert ev["previousText"]
        assert ev["nextText"]
        assert ev["chronologicalIndex"] == 1
        assert isinstance(ev["positionPercent"], (int, float))


def test_automatic_page_transition_waits_for_page_completion_then_advances():
    stories = _sample_stories()
    engine = SessionAlignmentEngine()
    p1_words = page_words(stories[0], stories[0]["pages"][0])

    # Início/meio da página 1 não muda para página 2
    res_mid, applied_mid, _ = engine.process(
        stories, 0, 0, 4, "Hoje vamos apresentar a nossa nova plataforma."
    )
    assert res_mid.intent == "continuation"
    assert res_mid.page_index == 0
    assert applied_mid is True

    # Avança pelo corpo da página
    res_body, _, _ = engine.process(
        stories, 0, 0, res_mid.cursor_word,
        "Com o agendamento digital, cada cidadão pode escolher o melhor horário perto de casa.",
    )
    assert res_body.page_index == 0

    # Ao concluir o último trecho da página 1, avança automaticamente para a página 2
    res_end, applied_end, _ = engine.process(
        stories, 0, 0, len(p1_words) - 8,
        "atendimento rápido e integração completa com o prontuário eletrônico municipal.",
    )
    assert applied_end is True
    assert res_end.intent == "page_change"
    assert res_end.story_index == 0
    assert res_end.page_index == 1
    assert res_end.cursor_word == 0


def test_vad_state_stops_and_resumes_scroll_without_overriding_operator():
    stories = _sample_stories()
    with TestClient(main.app) as client:
        assert client.post("/api/sessions/vad-sync/rundown", json={"stories": stories}).status_code == 200
        with client.websocket_connect("/ws/vad-sync") as monitor:
            monitor.receive_json()
            with client.websocket_connect("/ws/vad-sync/transcription") as transcriber:
                assert transcriber.receive_json()["type"] == "session.updated"
                main.latest_speech_metrics["vad-sync"] = {
                    "words": 10, "durationMs": 4000, "pauseMs": 0,
                    "ppm": 150.0, "articulationPpm": 160.0, "active": True, "source": "asr",
                }
                transcriber.send_json({"type": "vad_state", "active": False, "pauseMs": 1200})
                stopped = monitor.receive_json()
                assert stopped["type"] == "speech_metrics"
                assert stopped["source"] == "vad"
                assert stopped["metrics"]["active"] is False
                assert stopped["metrics"]["pauseMs"] == 1200

                # Retomar fala após pausa usa PPM real anterior (sem source=operator)
                main.latest_speech_metrics["vad-sync"] = {
                    "words": 10, "durationMs": 4000, "pauseMs": 1200,
                    "ppm": 145.0, "articulationPpm": 155.0, "active": False, "source": "vad",
                }
                transcriber.send_json({"type": "vad_state", "active": True, "pauseMs": 0})
                resumed = monitor.receive_json()
                assert resumed["type"] == "speech_metrics"
                assert resumed["source"] == "vad"
                assert resumed["metrics"]["active"] is True
                assert resumed["metrics"]["ppm"] == 145.0


def test_transient_storage_failure_recovers_buffered_improvisation(monkeypatch):
    stories = _sample_stories()
    with TestClient(main.app) as client:
        assert client.post("/api/sessions/recovery-test/rundown", json={"stories": stories}).status_code == 200
        client.post("/api/sessions/recovery-test/resume-ai", json={})

        original_save = main.save_session

        async def fail_once(*_args, **_kwargs):
            raise RuntimeError("Falha transitória de banco")

        monkeypatch.setattr(main, "save_session", fail_once)
        res = asyncio.run(
            main.apply_speech_alignment(
                "recovery-test",
                "Comentário totalmente espontâneo fora do roteiro original para testar recuperação segura",
                duration_ms=3000,
                pause_ms=0,
                speech_detected=True,
            )
        )
        assert res is None
        assert len(main.pending_event_recovery["recovery-test"]) == 1

        # Restaura o banco: a consulta seguinte drena e persiste o improviso sem perda
        monkeypatch.setattr(main, "save_session", original_save)
        events = client.get("/api/sessions/recovery-test/events").json()["events"]
        assert any(
            ev["intent"] == "improvisation" and "recuperação segura" in ev["improvisedText"]
            for ev in events
        )
        assert "recovery-test" not in main.pending_event_recovery
