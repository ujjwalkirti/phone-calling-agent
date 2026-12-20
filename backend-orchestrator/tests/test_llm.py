from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend_orchestrator.pipeline.llm import StreamingLLM, split_clauses


def test_split_clauses_buffers_until_punctuation():
    clauses, rem = split_clauses("Twelve times four is 48. Would you like")
    assert clauses == ["Twelve times four is 48."]
    assert rem == "Would you like"


@pytest.mark.asyncio
async def test_stream_clauses_executes_tool_call_then_streams_reply():
    # First LLM response requests calculate(mul, 12, 4)
    tc_delta = SimpleNamespace(
        index=0,
        id="call_1",
        function=SimpleNamespace(name="calculate", arguments='{"op":"mul","a":12,"b":4}'),
    )
    turn1_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc_delta]))])
    ]
    # Second LLM response streams spoken answer
    turn2_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Twelve times four ", tool_calls=None))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="is 48.", tool_calls=None))]),
    ]

    async def make_stream(chunks):
        for c in chunks:
            yield c

    mock_create = AsyncMock(side_effect=[make_stream(turn1_chunks), make_stream(turn2_chunks)])
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch("backend_orchestrator.pipeline.llm.AsyncOpenAI", return_value=mock_client):
        llm = StreamingLLM(base_url="http://localhost", api_key="test", model="test-model")
        messages = [{"role": "user", "content": "What is 12 times 4?"}]
        clauses = [c async for c in llm.stream_clauses(messages)]

    assert clauses == ["Twelve times four is 48."]
    assert any(m.get("role") == "tool" and '"48"' in m.get("content", "") for m in messages)
    assistant_tool_msg = next(m for m in messages if m.get("role") == "assistant" and "tool_calls" in m)
    assert isinstance(assistant_tool_msg["content"], str)


@pytest.mark.asyncio
async def test_stream_clauses_coerces_non_string_delta_content():
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Result is ", tool_calls=None))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=48, tool_calls=None))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=".", tool_calls=None))]),
    ]

    async def make_stream():
        for c in chunks:
            yield c

    mock_create = AsyncMock(return_value=make_stream())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch("backend_orchestrator.pipeline.llm.AsyncOpenAI", return_value=mock_client):
        llm = StreamingLLM(base_url="http://localhost", api_key="test", model="test-model")
        clauses = [c async for c in llm.stream_clauses([{"role": "user", "content": "test"}])]

    assert clauses == ["Result is 48."]


@pytest.mark.asyncio
async def test_stream_clauses_injects_current_datetime_in_system_prompt():
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Okay.", tool_calls=None))]),
    ]

    async def make_stream():
        for c in chunks:
            yield c

    mock_create = AsyncMock(return_value=make_stream())
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create

    with patch("backend_orchestrator.pipeline.llm.AsyncOpenAI", return_value=mock_client):
        llm = StreamingLLM(base_url="http://localhost", api_key="test", model="test-model")
        messages = [
            {"role": "system", "content": "Base prompt."},
            {"role": "user", "content": "Schedule 2 times 3 at 6pm today"},
        ]
        _ = [c async for c in llm.stream_clauses(messages)]

    sent_messages = mock_create.call_args.kwargs["messages"]
    assert "Current local time:" in sent_messages[0]["content"]
