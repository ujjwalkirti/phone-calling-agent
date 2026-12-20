"""FastAPI WebSocket endpoint for full-duplex call streaming."""

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend_orchestrator.config import settings
from backend_orchestrator.session.call_session import CallSession
from backend_orchestrator.ws.protocol import ClientControlEvent

router = APIRouter()


@router.websocket("/ws/call")
async def call_websocket(websocket: WebSocket) -> None:
    """Handle one continuous full-duplex call session."""
    await websocket.accept()
    session = CallSession(
        vad=websocket.app.state.vad,
        stt=websocket.app.state.stt,
        llm=websocket.app.state.llm,
        tts=websocket.app.state.tts,
        send_json=websocket.send_json,
        send_bytes=websocket.send_bytes,
        frame_ms=settings.frame_ms,
        short_silence_ms=settings.short_silence_ms,
        long_silence_ms=settings.long_silence_ms,
        sample_rate=settings.sample_rate,
        barge_in_speech_frames=settings.barge_in_speech_frames,
    )
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await session.handle_audio_frame(message["bytes"])
            elif message.get("text") is not None:
                event = ClientControlEvent.model_validate(json.loads(message["text"]))
                if event.type == "barge_in":
                    await session.handle_barge_in()
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
