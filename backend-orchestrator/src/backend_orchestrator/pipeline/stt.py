"""Faster-Whisper CPU STT wrapper."""

from faster_whisper import WhisperModel
import numpy as np


_STT_INITIAL_PROMPT = (
    "Arithmetic calculation, divided by, times, plus, minus, "
    "round off to decimal places, schedule email at PM or AM."
)


class WhisperSTT:
    """Transcribes 16 kHz 16-bit mono PCM bytes to text."""

    def __init__(self, model_size: str = "tiny.en", compute_type: str = "int8") -> None:
        self._model = WhisperModel(model_size, device="cpu", compute_type=compute_type)

    def transcribe(self, pcm_bytes: bytes) -> str:
        """Return transcribed text for a PCM buffer."""
        if not pcm_bytes:
            return ""
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=False,
            initial_prompt=_STT_INITIAL_PROMPT,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()
