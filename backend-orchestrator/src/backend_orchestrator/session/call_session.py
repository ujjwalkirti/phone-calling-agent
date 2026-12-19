"""Per-call stateful orchestrator managing VAD, endpointing, streaming, and barge-in."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from backend_orchestrator.pipeline.endpointing import EndpointDetector
from backend_orchestrator.pipeline.llm import VOICE_SYSTEM_PROMPT, StreamingLLM
from backend_orchestrator.pipeline.stt import WhisperSTT
from backend_orchestrator.pipeline.tts import PiperTTS
from backend_orchestrator.pipeline.vad import SileroVAD
from backend_orchestrator.session.history import ConversationHistory


class CallSession:
    """Owns one live WebSocket call lifecycle."""

    def __init__(
        self,
        vad: SileroVAD,
        stt: WhisperSTT,
        llm: StreamingLLM,
        tts: PiperTTS,
        send_json: Callable[[dict[str, Any]], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        frame_ms: int = 32,
        short_silence_ms: int = 350,
        long_silence_ms: int = 1300,
    ) -> None:
        self._vad = vad
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._send_json = send_json
        self._send_bytes = send_bytes

        self._endpoint = EndpointDetector(
            frame_ms=frame_ms,
            short_silence_ms=short_silence_ms,
            long_silence_ms=long_silence_ms,
        )
        self.history = ConversationHistory(VOICE_SYSTEM_PROMPT)

        self._audio_buffer = bytearray()
        self._partial_counter = 0
        self._last_partial = ""
        self._turn_id = 0
        self._active_task: asyncio.Task[None] | None = None
        self._played_clauses: list[str] = []

    async def handle_audio_frame(self, pcm_frame: bytes) -> None:
        """Ingest one 16 kHz PCM frame, run VAD/endpointing, and trigger turns."""
        is_speech = self._vad.is_speech(pcm_frame)

        if is_speech and self._active_task and not self._active_task.done():
            await self.handle_barge_in()

        if is_speech or self._audio_buffer:
            self._audio_buffer.extend(pcm_frame)

        self._partial_counter += 1
        if is_speech and self._partial_counter % 15 == 0 and len(self._audio_buffer) >= 9600:
            self._last_partial = await asyncio.to_thread(
                self._stt.transcribe, bytes(self._audio_buffer)
            )
            if self._last_partial:
                await self._send_json({"type": "transcript_partial", "text": self._last_partial})

        state = self._endpoint.process_frame(is_speech, self._last_partial)
        if state == "turn_end" and self._audio_buffer:
            audio_snapshot = bytes(self._audio_buffer)
            self._audio_buffer.clear()
            self._last_partial = ""
            final_text = await asyncio.to_thread(self._stt.transcribe, audio_snapshot)
            if final_text:
                await self._send_json({"type": "transcript_final", "text": final_text})
                await self.start_ai_turn(final_text)

    async def start_ai_turn(self, user_text: str) -> None:
        """Start a cancellable streaming LLM -> TTS turn."""
        if self._active_task and not self._active_task.done():
            await self.handle_barge_in()

        self._turn_id += 1
        current_turn = self._turn_id
        self._played_clauses = []
        self.history.add_user(user_text)
        self._active_task = asyncio.create_task(self._run_ai_turn(current_turn))

    async def _run_ai_turn(self, turn_id: int) -> None:
        await self._send_json({"type": "ai_speaking_start", "turn_id": turn_id})
        messages = self.history.messages
        full_reply: list[str] = []
        try:
            async for clause in self._llm.stream_clauses(messages):
                full_reply.append(clause)
                pcm_chunks = await asyncio.to_thread(lambda c=clause: list(self._tts.synthesize_pcm(c)))
                for chunk in pcm_chunks:
                    await self._send_bytes(chunk)
                self._played_clauses.append(clause)

            self.history.add_assistant(" ".join(full_reply))
            await self._send_json({"type": "ai_speaking_end", "turn_id": turn_id})
        except asyncio.CancelledError:
            self.history.add_assistant(" ".join(full_reply))
            self.history.rollback_last_assistant(self._played_clauses)
            await self._send_json({"type": "ai_speaking_interrupted", "turn_id": turn_id})
            raise

    async def handle_barge_in(self) -> None:
        """Cancel the active AI turn immediately and roll back unplayed text."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
        self._active_task = None

    async def close(self) -> None:
        """Clean up active tasks and VAD state on disconnect."""
        await self.handle_barge_in()
        self._vad.reset()
