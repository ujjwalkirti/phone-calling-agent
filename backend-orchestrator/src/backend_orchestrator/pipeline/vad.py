"""Silero VAD wrapper for 16 kHz PCM frames."""

import numpy as np
from silero_vad import load_silero_vad
import torch


class SileroVAD:
    """Runs frame-level speech detection on 16 kHz 16-bit mono PCM."""

    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000) -> None:
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._model = load_silero_vad(onnx=True)

    def is_speech(self, pcm_frame: bytes) -> bool:
        """Return True when the PCM frame contains speech."""
        if not pcm_frame:
            return False
        samples = np.frombuffer(pcm_frame, dtype=np.int16).astype(np.float32) / 32768.0
        tensor = torch.from_numpy(samples)
        prob = float(self._model(tensor, self.sample_rate).item())
        return prob >= self.threshold

    def reset(self) -> None:
        """Reset internal RNN state between calls."""
        self._model.reset_states()
