"""Two-layer turn-taking detector (audio VAD + semantic pause window)."""

import re
from typing import Literal

_INCOMPLETE_TAIL = re.compile(
    r"(\.\.\.|,|um|uh|and|or|plus|minus|times|divided by|wait|let me)\s*$",
    re.IGNORECASE,
)


def looks_complete(text: str) -> bool:
    """Heuristic check for whether a partial transcript is a complete thought."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if _INCOMPLETE_TAIL.search(cleaned):
        return False
    return cleaned.endswith((".", "?", "!")) or len(cleaned.split()) >= 3


class EndpointDetector:
    """Distinguishes mid-thought pauses from finished turns."""

    def __init__(
        self,
        frame_ms: int = 32,
        short_silence_ms: int = 350,
        long_silence_ms: int = 1300,
    ) -> None:
        self.frame_ms = frame_ms
        self.short_silence_ms = short_silence_ms
        self.long_silence_ms = long_silence_ms
        self._has_speech = False
        self._silence_ms = 0

    def reset(self) -> None:
        self._has_speech = False
        self._silence_ms = 0

    def process_frame(
        self, is_speech: bool, partial_text: str
    ) -> Literal["listening", "speech", "turn_end"]:
        if is_speech:
            self._has_speech = True
            self._silence_ms = 0
            return "speech"

        if not self._has_speech:
            return "listening"

        self._silence_ms += self.frame_ms
        threshold = self.short_silence_ms if looks_complete(partial_text) else self.long_silence_ms
        if self._silence_ms >= threshold:
            self.reset()
            return "turn_end"
        return "listening"
