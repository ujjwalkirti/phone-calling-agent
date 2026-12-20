from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from backend_orchestrator.pipeline.stt import WhisperSTT
from backend_orchestrator.pipeline.tts import PiperTTS


def test_whisper_stt_transcribes_pcm():
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([SimpleNamespace(text=" twelve times four ")], None)

    with patch("backend_orchestrator.pipeline.stt.WhisperModel", return_value=mock_model):
        stt = WhisperSTT(model_size="tiny.en", compute_type="int8")
        pcm = (np.zeros(1600, dtype=np.int16)).tobytes()
        text = stt.transcribe(pcm)

    assert text == "twelve times four"
    assert "initial_prompt" in mock_model.transcribe.call_args.kwargs


def test_piper_tts_streams_16khz_pcm():
    mock_voice = MagicMock()
    mock_voice.config.sample_rate = 16000
    chunk = SimpleNamespace(audio_int16_bytes=b"\x01\x00" * 320)
    mock_voice.synthesize.return_value = iter([chunk])

    with patch("backend_orchestrator.pipeline.tts.PiperVoice.load", return_value=mock_voice):
        tts = PiperTTS("models/fake.onnx")
        frames = list(tts.synthesize_pcm("The answer is forty two."))

    assert frames == [b"\x01\x00" * 320]
