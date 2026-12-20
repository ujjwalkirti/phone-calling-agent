"""Streaming OpenAI-compatible LLM client with tool calling and clause splitting."""

from collections.abc import AsyncIterator
from datetime import datetime
import re
from typing import Any, cast

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from backend_orchestrator.tools.registry import ALL_TOOLS, dispatch_tool

VOICE_SYSTEM_PROMPT = (
    "You are a fast, concise voice assistant acting as a calculator and scheduler. "
    "NEVER compute math yourself—always call the `calculate` tool for immediate math "
    "or `schedule_calculation` for future scheduled math with email delivery. "
    "Pass `precision` to `calculate` when the user asks for specific decimal places, and keep "
    "spoken numbers concise. When scheduling an email, NEVER invent or guess an email address—"
    "if the user has not given an email address, ask for it before calling `schedule_calculation`. "
    "Use the current local time below to resolve relative times like 'today' or '6pm'. "
    "Reply in short spoken sentences. No markdown, no bullet lists, no emojis."
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.?!,])\s+")


def split_clauses(buffer: str) -> tuple[list[str], str]:
    """Split completed clauses on punctuation and return (complete_clauses, remainder)."""
    parts = _CLAUSE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


class StreamingLLM:
    """Streams spoken clauses from an OpenAI-compatible chat completions endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self._model = model

    @staticmethod
    def _with_current_time(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        if messages and messages[0].get("role") == "system":
            sys_msg = {
                **messages[0],
                "content": f"{messages[0].get('content', '')}\nCurrent local time: {now_iso}",
            }
            return [sys_msg, *messages[1:]]
        return list(messages)

    async def stream_clauses(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """Run tool calls until a final spoken reply streams out clause-by-clause."""
        while True:
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=cast(list[ChatCompletionMessageParam], self._with_current_time(messages)),
                tools=cast(list[ChatCompletionToolParam], ALL_TOOLS),
                stream=True,
            )
            text_buffer = ""
            tool_calls_acc: dict[int, dict[str, str]] = {}

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        entry = tool_calls_acc.setdefault(
                            tc.index, {"id": tc.id or "", "name": "", "arguments": ""}
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function and tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function and tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

                if delta.content is not None:
                    text_buffer += str(delta.content)
                    clauses, text_buffer = split_clauses(text_buffer)
                    for clause in clauses:
                        yield clause

            if tool_calls_acc:
                ordered = [tool_calls_acc[idx] for idx in sorted(tool_calls_acc)]
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"]},
                            }
                            for tc in ordered
                        ],
                    }
                )
                for tc in ordered:
                    tool_output = await dispatch_tool(tc["name"], tc["arguments"])
                    messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": tool_output}
                    )
                continue

            if text_buffer.strip():
                yield text_buffer.strip()
            break
