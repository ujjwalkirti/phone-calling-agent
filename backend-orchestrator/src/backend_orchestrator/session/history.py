"""Bounded conversation history with barge-in rollback support."""

from typing import Any


class ConversationHistory:
    """Maintains system prompt + bounded recent turns."""

    def __init__(self, system_prompt: str, max_turns: int = 20) -> None:
        self._system = {"role": "system", "content": system_prompt}
        self._turns: list[dict[str, Any]] = []
        self._max_turns = max_turns

    @property
    def messages(self) -> list[dict[str, Any]]:
        return [self._system, *self._turns]

    def add_user(self, text: str) -> None:
        self._turns.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str) -> None:
        self._turns.append({"role": "assistant", "content": text})
        self._trim()

    def rollback_last_assistant(self, heard_clauses: list[str]) -> None:
        """Replace or remove the last assistant message based on what was actually played."""
        if not self._turns or self._turns[-1].get("role") != "assistant":
            return
        heard = " ".join(c.strip() for c in heard_clauses if c.strip()).strip()
        if heard:
            self._turns[-1]["content"] = heard
        else:
            self._turns.pop()

    def _trim(self) -> None:
        if len(self._turns) > self._max_turns * 2:
            self._turns = self._turns[-self._max_turns * 2 :]
