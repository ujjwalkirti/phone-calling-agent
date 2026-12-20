"""Backend orchestrator configuration."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # Audio format (16 kHz, 16-bit mono PCM)
    sample_rate: int = 16000
    frame_ms: int = 32  # 512 samples @ 16 kHz = 1024 bytes

    # Endpointing & barge-in thresholds
    vad_threshold: float = 0.5
    short_silence_ms: int = 350
    long_silence_ms: int = 1300
    barge_in_speech_frames: int = 4

    # Local models
    whisper_model: str = "base.en"
    whisper_compute_type: str = "int8"
    piper_model_path: str = "models/en_US-lessac-medium.onnx"

    # OpenAI-compatible LLM (Groq / Gemini / Ollama)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant"

    # Scheduler & Gmail SMTP
    scheduler_db_url: str = "sqlite:///./jobs.db"
    gmail_address: str = ""
    gmail_app_password: str = ""


settings = Settings()
