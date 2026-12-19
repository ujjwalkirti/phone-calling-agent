"""Piper ONNX TTS wrapper outputting 16 kHz mono PCM."""

from collections.abc import Iterator

import numpy as np
from piper.voice import PiperVoice


def _resample_int16(pcm_bytes: bytes, src_rate: int, dst_rate: int = 16000) -> bytes:
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    src = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    dst_len = int(round(len(src) * dst_rate / src_rate))
    if dst_len <= 0:
        return b""
    x_old = np.linspace(0, 1, num=len(src), endpoint=False)
    x_new = np.linspace(0, 1, num=dst_len, endpoint=False)
    dst = np.interp(x_new, x_old, src)
    return np.clip(dst, -32768, 32767).astype(np.int16).tobytes()


class PiperTTS:
    """Streams raw 16 kHz 16-bit mono PCM chunks for a sentence/clause."""

    def __init__(self, model_path: str) -> None:
        self._voice = PiperVoice.load(model_path)
        self._src_rate = int(self._voice.config.sample_rate)

    def synthesize_pcm(self, text: str) -> Iterator[bytes]:
        """Yield 16 kHz PCM byte chunks for the given text."""
        cleaned = text.strip()
        if not cleaned:
            return
        for chunk in self._voice.synthesize(cleaned):
            yield _resample_int16(chunk.audio_int16_bytes, self._src_rate, 16000)
