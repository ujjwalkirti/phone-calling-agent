"""FastAPI application entrypoint for the backend orchestrator."""

import uvicorn
from fastapi import FastAPI

from backend_orchestrator.config import settings

app = FastAPI(title="AI Call Picker — Backend Orchestrator", version="0.1.0")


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
