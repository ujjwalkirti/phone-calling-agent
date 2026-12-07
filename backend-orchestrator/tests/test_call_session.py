import asyncio
from unittest.mock import MagicMock

import pytest

from backend_orchestrator.session.call_session import CallSession
from backend_orchestrator.session.history import ConversationHistory


def test_history_rollback_truncates_unheard_clauses():
    hist = ConversationHistory("sys")
    hist.add_user("What is 2 plus 2?")
    hist.add_assistant("Two plus two is four. Anything else?")
    hist.rollback_last_assistant(["Two plus two is four."])
    assert hist.messages[-1] == {"role": "assistant", "content": "Two plus two is four."}


@pytest.mark.asyncio
async def test_barge_in_cancels_active_turn_and_emits_event():
    sent_json: list[dict] = []
    sent_bytes: list[bytes] = []

    async def send_json(payload: dict) -> None:
        sent_json.append(payload)

    async def send_bytes(data: bytes) -> None:
        sent_bytes.append(data)

    vad = MagicMock()
    vad.is_speech.return_value = False
    stt = MagicMock()
    tts = MagicMock()
    tts.synthesize_pcm.return_value = iter([b"\x00\x01" * 320])

    async def slow_clauses(_msgs):
        yield "First clause."
        await asyncio.sleep(5)
        yield "Second clause."

    llm = MagicMock()
    llm.stream_clauses = slow_clauses

    session = CallSession(vad=vad, stt=stt, llm=llm, tts=tts, send_json=send_json, send_bytes=send_bytes)
    await session.start_ai_turn("hi")
    await asyncio.sleep(0.05)
    await session.handle_barge_in()

    assert any(e["type"] == "ai_speaking_start" and e["turn_id"] == 1 for e in sent_json)
    assert any(e["type"] == "ai_speaking_interrupted" and e["turn_id"] == 1 for e in sent_json)
    assert session.history.messages[-1]["content"] == "First clause."
