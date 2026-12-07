from backend_orchestrator.pipeline.endpointing import EndpointDetector


def test_complete_thought_triggers_short_silence():
    det = EndpointDetector(frame_ms=32, short_silence_ms=320, long_silence_ms=1280)
    assert det.process_frame(True, "What is twelve") == "speech"
    # 9 silent frames = 288 ms (< 320 ms)
    for _ in range(9):
        assert det.process_frame(False, "What is twelve times four?") == "listening"
    # 10th silent frame = 320 ms -> turn_end
    assert det.process_frame(False, "What is twelve times four?") == "turn_end"


def test_incomplete_thought_waits_longer():
    det = EndpointDetector(frame_ms=32, short_silence_ms=320, long_silence_ms=1280)
    det.process_frame(True, "I want to calculate")
    # 15 silent frames = 480 ms -> still listening because thought is incomplete
    for _ in range(15):
        state = det.process_frame(False, "I want to calculate um...")
        assert state == "listening"
