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


@pytest.mark.asyncio
async def test_barge_in_during_client_playback_after_task_finishes():
    sent_json: list[dict] = []

    async def send_json(payload: dict) -> None:
        sent_json.append(payload)

    async def send_bytes(_data: bytes) -> None:
        return None

    vad = MagicMock()
    vad.is_speech.return_value = False
    stt = MagicMock()
    tts = MagicMock()
    # 2 seconds of 16kHz 16-bit mono PCM = 64000 bytes
    tts.synthesize_pcm.return_value = iter([b"\x00\x01" * 32000])

    async def fast_clauses(_msgs):
        yield "The result is twelve point one seven."

    llm = MagicMock()
    llm.stream_clauses = fast_clauses

    session = CallSession(vad=vad, stt=stt, llm=llm, tts=tts, send_json=send_json, send_bytes=send_bytes)
    await session.start_ai_turn("divide 280 by 23")
    await session._active_task
    assert session._active_task.done()

    # Client is still playing the 2-second audio buffer; barge-in must still emit interrupted
    await session.handle_barge_in()
    interrupted = [e for e in sent_json if e["type"] == "ai_speaking_interrupted"]
    assert len(interrupted) == 1
    assert interrupted[0]["turn_id"] == 1


@pytest.mark.asyncio
async def test_single_vad_frame_during_llm_thinking_does_not_barge_in():
    sent_json: list[dict] = []

    async def send_json(payload: dict) -> None:
        sent_json.append(payload)

    async def send_bytes(_data: bytes) -> None:
        return None

    vad = MagicMock()
    vad.is_speech.side_effect = [True, False]
    stt = MagicMock()
    tts = MagicMock()
    tts.synthesize_pcm.return_value = iter([b"\x00\x01" * 320])

    async def thinking_clauses(_msgs):
        await asyncio.sleep(0.08)
        yield "The result is 280."

    llm = MagicMock()
    llm.stream_clauses = thinking_clauses

    session = CallSession(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        send_json=send_json,
        send_bytes=send_bytes,
        barge_in_speech_frames=4,
    )
    await session.start_ai_turn("28 times 10")
    await asyncio.sleep(0.01)

    # Single noisy speech frame while LLM is still thinking
    await session.handle_audio_frame(b"\x00\x00" * 512)
    await session._active_task

    assert not any(e["type"] == "ai_speaking_interrupted" for e in sent_json)
    assert any(e["type"] == "ai_reply_clause" and e["text"] == "The result is 280." for e in sent_json)


@pytest.mark.asyncio
async def test_partial_stt_does_not_block_audio_frame_ingestion():
    import time

    async def send_json(_payload: dict) -> None:
        return None

    async def send_bytes(_data: bytes) -> None:
        return None

    vad = MagicMock()
    vad.is_speech.return_value = True

    def slow_transcribe(_pcm: bytes) -> str:
        time.sleep(0.25)
        return "partial words"

    stt = MagicMock()
    stt.transcribe.side_effect = slow_transcribe
    tts = MagicMock()
    llm = MagicMock()

    session = CallSession(vad=vad, stt=stt, llm=llm, tts=tts, send_json=send_json, send_bytes=send_bytes)
    frame = b"\x00\x00" * 512  # 1024 bytes

    t0 = time.perf_counter()
    for _ in range(15):
        await session.handle_audio_frame(frame)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.15
    await session.close()
