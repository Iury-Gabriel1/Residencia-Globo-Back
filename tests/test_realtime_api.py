import json
from pathlib import Path

from fastapi.testclient import TestClient

from main import app


def test_rundown_persistence_and_websocket_commands():
    rundown = json.loads(
        (Path(__file__).parents[2] / "Residencia-Globo-Front/src/data/stories.json").read_text()
    )
    rundown[0]["sourceSlug"] = "RUNDOWN-001"
    rundown[0]["pages"][0]["durationSeconds"] = 15
    rundown[0]["pages"][0]["bodyHtml"] = "Texto <mark>destacado</mark> e <u data-kind=\"covered\">nota coberta</u>."
    try:
        with TestClient(app) as client:
            assert client.get("/api/health").json()["status"] == "ok"

            imported = client.post(
                "/api/sessions/integration-test/rundown",
                json={"stories": rundown},
            )
            assert imported.status_code == 200
            assert imported.json()["storiesImported"] == len(rundown)
            assert imported.json()["state"]["selectedStory"] == 0
            assert imported.json()["state"]["pageIndex"] == 0
            assert imported.json()["state"]["scrollPosition"] == 0.0
            assert imported.json()["pagesImported"] == sum(
                len(story["pages"]) for story in rundown
            )

            with (
                client.websocket_connect("/ws/integration-test") as operator,
                client.websocket_connect("/ws/integration-test") as presenter,
            ):
                welcome = operator.receive_json()
                presenter.receive_json()
                assert welcome["state"]["editorialStories"][0]["headline"] == rundown[0]["headline"]
                operator.send_json({"type": "command", "command": "next"})
                advanced = operator.receive_json()
                presenter_advanced = presenter.receive_json()
                assert advanced["type"] == "command"
                assert advanced["state"]["pageIndex"] == 1
                assert presenter_advanced["state"]["pageIndex"] == 1

                operator.send_json({"type": "command", "command": "pause"})
                paused = operator.receive_json()
                presenter_paused = presenter.receive_json()
                assert paused["state"]["paused"] is True
                assert presenter_paused["state"]["paused"] is True
                updated_state = {**paused["state"], "scrollPosition": 0.45}
                operator.send_json(
                    {"type": "sync", "state": updated_state, "clientId": "operator-test"}
                )
                presenter_synced = presenter.receive_json()
                assert presenter_synced["state"]["scrollPosition"] == 0.45

            persisted = client.get("/api/sessions/integration-test/state").json()["state"]
            assert persisted["pageIndex"] == 1
            assert persisted["paused"] is True
            assert persisted["scrollPosition"] == 0.45
            assert persisted["editorialStories"][1]["headline"] == rundown[1]["headline"]
            assert persisted["editorialStories"][0]["sourceSlug"] == "RUNDOWN-001"
            assert persisted["editorialStories"][0]["pages"][0]["durationSeconds"] == 15
            assert persisted["editorialStories"][0]["pages"][0]["bodyHtml"] == rundown[0]["pages"][0]["bodyHtml"]
    finally:
        pass


def test_two_clients_receive_live_edits_and_reconnect_at_latest_revision():
    rundown = json.loads(
        (Path(__file__).parents[2] / "Residencia-Globo-Front/src/data/stories.json").read_text()
    )
    try:
        with TestClient(app) as client:
            imported = client.post(
                "/api/sessions/two-clients/rundown", json={"stories": rundown}
            )
            assert imported.status_code == 200

            with (
                client.websocket_connect("/ws/two-clients") as operator,
                client.websocket_connect("/ws/two-clients") as presenter,
            ):
                operator_state = operator.receive_json()["state"]
                presenter_state = presenter.receive_json()["state"]
                initial_revision = operator_state["revision"]

                edited_stories = json.loads(json.dumps(rundown))
                edited_stories[0]["headline"] = "Chamada reescrita ao vivo pelo operador"
                edited_state = {
                    **operator_state,
                    "editorialStories": edited_stories,
                    "scrollPosition": 0.33,
                }
                operator.send_json({
                    "type": "sync",
                    "state": edited_state,
                    "clientId": "operator-live",
                    "messageId": "edit-live-1",
                    "baseRevision": initial_revision,
                })

                ack = operator.receive_json()
                assert ack["type"] == "ack"
                assert ack["revision"] > initial_revision
                live_update = presenter.receive_json()
                assert live_update["type"] == "state"
                assert live_update["state"]["editorialStories"][0]["headline"] == (
                    "Chamada reescrita ao vivo pelo operador"
                )
                assert live_update["state"]["scrollPosition"] == 0.33

                presenter.send_json({
                    "type": "command",
                    "command": "next",
                    "clientId": "presenter-live",
                    "messageId": "next-live-1",
                })
                operator_command = operator.receive_json()
                presenter_command = presenter.receive_json()
                assert operator_command["type"] == "command"
                assert presenter_command["type"] == "command"
                assert operator_command["state"]["pageIndex"] == 1
                assert presenter_command["state"]["pageIndex"] == 1

                # A troca de página zera a rolagem; o apresentador retoma a leitura
                # e o novo ponto volta a circular para os dois clientes.
                resumed_state = {**presenter_command["state"], "scrollPosition": 0.55}
                operator.send_json({
                    "type": "sync",
                    "state": resumed_state,
                    "clientId": "operator-live",
                    "messageId": "edit-live-2",
                    "baseRevision": presenter_command["state"]["revision"],
                })
                latest_ack = operator.receive_json()
                latest_broadcast = presenter.receive_json()
                assert latest_ack["type"] == "ack"
                assert latest_broadcast["state"]["scrollPosition"] == 0.55
                latest_revision = latest_ack["revision"]

            with client.websocket_connect("/ws/two-clients") as rejoined:
                welcome = rejoined.receive_json()
                restored = welcome["state"]
                assert restored["revision"] == latest_revision
                assert restored["editorialStories"][0]["headline"] == (
                    "Chamada reescrita ao vivo pelo operador"
                )
                assert restored["pageIndex"] == 1
                assert restored["scrollPosition"] == 0.55
    finally:
        pass
