from fastapi.testclient import TestClient

from backend_orchestrator.main import app


def test_web_ui_index_is_served():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/ws/call" in response.text
    assert "/static/pcm-processor.js" in response.text


def test_web_ui_pcm_processor_is_served():
    client = TestClient(app)
    response = client.get("/static/pcm-processor.js")
    assert response.status_code == 200
    assert "AudioWorkletProcessor" in response.text
