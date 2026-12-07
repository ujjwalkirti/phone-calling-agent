from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from backend_orchestrator.main import app


def test_websocket_call_accepts_binary_and_barge_in():
    app.state.vad = MagicMock()
    app.state.vad.is_speech.return_value = False
    app.state.stt = MagicMock()
    app.state.llm = MagicMock()
    app.state.tts = MagicMock()

    client = TestClient(app)
    with client.websocket_connect("/ws/call") as ws:
        ws.send_bytes(b"\x00\x00" * 512)
        ws.send_json({"type": "barge_in"})
        ws.send_json({"type": "turn_end"})
