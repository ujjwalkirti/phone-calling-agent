"""FastAPI application entrypoint for the backend orchestrator."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from backend_orchestrator.config import settings
from backend_orchestrator.pipeline.llm import StreamingLLM
from backend_orchestrator.pipeline.stt import WhisperSTT
from backend_orchestrator.pipeline.tts import PiperTTS
from backend_orchestrator.pipeline.vad import SileroVAD
from backend_orchestrator.tools.scheduler import init_scheduler, shutdown_scheduler
from backend_orchestrator.ws.handler import router as ws_router


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    """Pre-load all AI models and start the persistent scheduler once at startup."""
    app_instance.state.vad = SileroVAD(
        threshold=settings.vad_threshold, sample_rate=settings.sample_rate
    )
    app_instance.state.stt = WhisperSTT(
        model_size=settings.whisper_model, compute_type=settings.whisper_compute_type
    )
    app_instance.state.tts = PiperTTS(model_path=settings.piper_model_path)
    app_instance.state.llm = StreamingLLM(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
    )
    init_scheduler(settings.scheduler_db_url)
    try:
        yield
    finally:
        shutdown_scheduler()


STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="AI Call Picker — Backend Orchestrator",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(ws_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    """Serve the minimal browser WebSocket test console."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """Basic liveness check."""
    return {"status": "ok"}


def main() -> None:
    """Run the ASGI server."""
    uvicorn.run(
        "backend_orchestrator.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )
