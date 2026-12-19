from backend_orchestrator.config import Settings


def test_settings_defaults():
    cfg = Settings(_env_file=None)
    assert cfg.sample_rate == 16000
    assert cfg.frame_ms == 32
    assert cfg.llm_base_url == "https://api.groq.com/openai/v1"
    assert cfg.llm_model == "llama-3.1-8b-instant"
    assert cfg.short_silence_ms == 350
    assert cfg.long_silence_ms == 1300
    assert cfg.scheduler_db_url == "sqlite:///./jobs.db"
