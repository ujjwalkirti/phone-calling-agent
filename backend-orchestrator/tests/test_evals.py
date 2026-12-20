import asyncio
import logging
from unittest.mock import MagicMock

import pytest

from backend_orchestrator.session.call_session import CallSession


@pytest.mark.asyncio
async def test_call_session_emits_and_logs_turn_eval_metrics(caplog):
    sent_json: list[dict] = []
    sent_bytes: list[bytes] = []

    async def send_json(payload: dict) -> None:
        sent_json.append(payload)

    async def send_bytes(data: bytes) -> None:
        sent_bytes.append(data)

    vad = MagicMock()
    # 1 speech frame followed by 2 silence frames (frame_ms=32, long_silence_ms=50 -> turn_end)
    vad.is_speech.side_effect = [True, False, False]

    stt = MagicMock()
    stt.transcribe.return_value = "hello there"

    tts = MagicMock()
    tts.synthesize_pcm.side_effect = lambda _: iter([b"\x00\x01" * 320])

    async def fake_clauses(_msgs):
        yield "Hi."

    llm = MagicMock()
    llm.stream_clauses = fake_clauses

    session = CallSession(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        send_json=send_json,
        send_bytes=send_bytes,
        frame_ms=32,
        short_silence_ms=50,
        long_silence_ms=50,
        barge_in_speech_frames=1,
    )

    with caplog.at_level(logging.INFO, logger="backend_orchestrator.evals"):
        await session.handle_audio_frame(b"\x00\x00" * 512)
        await session.handle_audio_frame(b"\x00\x00" * 512)
        await session.handle_audio_frame(b"\x00\x00" * 512)
        if session._active_task:
            await session._active_task

    eval_events = [e for e in sent_json if e["type"] == "eval_metrics"]
    assert len(eval_events) == 1
    metrics = eval_events[0]
    for key in (
        "voice_start_to_ai_speak_ms",
        "speech_duration_ms",
        "endpoint_wait_ms",
        "stt_ms",
        "llm_ttft_ms",
        "tts_first_chunk_ms",
        "processing_ms",
    ):
        assert key in metrics
        assert metrics[key] >= 0

    assert any("[EVAL]" in r.message for r in caplog.records)
    assert any("[USER STT]" in r.message and "hello there" in r.message for r in caplog.records)
    assert any("[AI SPEAK]" in r.message and "Hi." in r.message for r in caplog.records)
    assert any(e["type"] == "ai_reply_clause" and e["text"] == "Hi." for e in sent_json)


@pytest.mark.asyncio
async def test_call_session_emits_barge_in_stop_and_recovery_timings(caplog):
    sent_json: list[dict] = []

    async def send_json(payload: dict) -> None:
        sent_json.append(payload)

    async def send_bytes(_data: bytes) -> None:
        return None

    vad = MagicMock()
    # Barge-in speech frame, then silence to trigger turn_end
    vad.is_speech.side_effect = [True, False, False]

    stt = MagicMock()
    stt.transcribe.return_value = "hold on wait"

    tts = MagicMock()
    tts.synthesize_pcm.side_effect = lambda _: iter([b"\x00\x01" * 320])

    call_count = 0

    async def slow_then_fast_clauses(_msgs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield "First long sentence."
            await asyncio.sleep(5)
            yield "Never reached."
        else:
            yield "Okay, listening."

    llm = MagicMock()
    llm.stream_clauses = slow_then_fast_clauses

    session = CallSession(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        send_json=send_json,
        send_bytes=send_bytes,
        frame_ms=32,
        short_silence_ms=50,
        long_silence_ms=50,
        barge_in_speech_frames=1,
    )

    with caplog.at_level(logging.INFO, logger="backend_orchestrator.evals"):
        await session.start_ai_turn("tell me a story")
        await asyncio.sleep(0.05)

        # User barges in with speech, then pauses
        await session.handle_audio_frame(b"\x00\x00" * 512)
        await session.handle_audio_frame(b"\x00\x00" * 512)
        await session.handle_audio_frame(b"\x00\x00" * 512)
        if session._active_task:
            await session._active_task

    interrupted = [e for e in sent_json if e["type"] == "ai_speaking_interrupted"]
    assert len(interrupted) == 1
    assert interrupted[0]["barge_in_stop_ms"] >= 0

    eval_events = [e for e in sent_json if e["type"] == "eval_metrics"]
    assert len(eval_events) == 2
    recovery_metrics = eval_events[1]
    assert recovery_metrics["barge_in_stop_ms"] >= 0
    assert recovery_metrics["barge_in_to_ai_speak_ms"] >= recovery_metrics["barge_in_stop_ms"]
    assert any("[EVAL BARGE-IN]" in r.message for r in caplog.records)
