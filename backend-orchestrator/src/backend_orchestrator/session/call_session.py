"""Per-call stateful orchestrator managing VAD, endpointing, streaming, and barge-in."""

import asyncio
from collections.abc import Awaitable, Callable
import logging
import time
from typing import Any

from backend_orchestrator.pipeline.endpointing import EndpointDetector
from backend_orchestrator.pipeline.llm import VOICE_SYSTEM_PROMPT, StreamingLLM
from backend_orchestrator.pipeline.stt import WhisperSTT
from backend_orchestrator.pipeline.tts import PiperTTS
from backend_orchestrator.pipeline.vad import SileroVAD
from backend_orchestrator.session.history import ConversationHistory

eval_logger = logging.getLogger("backend_orchestrator.evals")
if not eval_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    eval_logger.addHandler(_handler)
    eval_logger.setLevel(logging.INFO)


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
        sample_rate: int = 16000,
        barge_in_speech_frames: int = 4,
    ) -> None:
        self._vad = vad
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._send_json = send_json
        self._send_bytes = send_bytes
        self._sample_rate = sample_rate
        self._barge_in_speech_frames = max(1, barge_in_speech_frames)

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
        self._partial_task: asyncio.Task[None] | None = None
        self._utterance_gen = 0
        self._played_clauses: list[str] = []
        self._ai_playback_until: float = 0.0
        self._barge_in_speech_streak = 0

        self._t_speech_start: float | None = None
        self._t_last_speech: float | None = None
        self._t_turn_end: float | None = None
        self._t_stt_done: float | None = None
        self._barge_in_start: float | None = None
        self._pending_barge_in_t: float | None = None
        self._pending_barge_in_stop_ms: float | None = None

    def _is_ai_active(self, now: float) -> bool:
        task_active = self._active_task is not None and not self._active_task.done()
        return task_active or now < self._ai_playback_until

    async def _run_partial_stt(self, pcm_snapshot: bytes, gen: int) -> None:
        text = await asyncio.to_thread(self._stt.transcribe, pcm_snapshot)
        if gen == self._utterance_gen and text:
            self._last_partial = text
            await self._send_json({"type": "transcript_partial", "text": text})

    async def handle_audio_frame(self, pcm_frame: bytes) -> None:
        """Ingest one 16 kHz PCM frame, run VAD/endpointing, and trigger turns."""
        now = time.perf_counter()
        is_speech = self._vad.is_speech(pcm_frame)

        self._barge_in_speech_streak = self._barge_in_speech_streak + 1 if is_speech else 0
        if self._barge_in_speech_streak >= self._barge_in_speech_frames and self._is_ai_active(now):
            self._barge_in_speech_streak = 0
            await self.handle_barge_in()

        if is_speech:
            if self._t_speech_start is None:
                self._t_speech_start = now
            self._t_last_speech = now

        if is_speech or self._audio_buffer:
            self._audio_buffer.extend(pcm_frame)

        self._partial_counter += 1
        if (
            is_speech
            and self._partial_counter % 15 == 0
            and len(self._audio_buffer) >= 9600
            and (self._partial_task is None or self._partial_task.done())
        ):
            self._partial_task = asyncio.create_task(
                self._run_partial_stt(bytes(self._audio_buffer), self._utterance_gen)
            )

        state = self._endpoint.process_frame(is_speech, self._last_partial)
        if state == "turn_end" and self._audio_buffer:
            self._t_turn_end = time.perf_counter()
            self._utterance_gen += 1
            audio_snapshot = bytes(self._audio_buffer)
            self._audio_buffer.clear()
            self._last_partial = ""
            final_text = await asyncio.to_thread(self._stt.transcribe, audio_snapshot)
            self._t_stt_done = time.perf_counter()
            if final_text:
                eval_logger.info("[USER STT] %s", final_text)
                await self._send_json({"type": "transcript_final", "text": final_text})
                await self.start_ai_turn(final_text)
            else:
                self._t_speech_start = None
                self._t_last_speech = None
                self._t_turn_end = None
                self._t_stt_done = None

    async def start_ai_turn(self, user_text: str) -> None:
        """Start a cancellable streaming LLM -> TTS turn."""
        if self._active_task and not self._active_task.done():
            await self.handle_barge_in()

        self._turn_id += 1
        current_turn = self._turn_id
        self._played_clauses = []
        timings: dict[str, float | None] = {
            "speech_start": self._t_speech_start,
            "last_speech": self._t_last_speech,
            "turn_end": self._t_turn_end,
            "stt_done": self._t_stt_done,
            "turn_start": time.perf_counter(),
            "barge_in_t": self._pending_barge_in_t,
            "barge_in_stop_ms": self._pending_barge_in_stop_ms,
        }
        self._t_speech_start = None
        self._t_last_speech = None
        self._t_turn_end = None
        self._t_stt_done = None
        self._pending_barge_in_t = None
        self._pending_barge_in_stop_ms = None

        self.history.add_user(user_text)
        self._active_task = asyncio.create_task(self._run_ai_turn(current_turn, timings))

    async def _run_ai_turn(self, turn_id: int, timings: dict[str, float | None]) -> None:
        await self._send_json({"type": "ai_speaking_start", "turn_id": turn_id})
        messages = self.history.messages
        full_reply: list[str] = []
        t_first_clause: float | None = None
        eval_sent = False

        try:
            async for clause in self._llm.stream_clauses(messages):
                if t_first_clause is None:
                    t_first_clause = time.perf_counter()
                eval_logger.info("[AI SPEAK] Turn %d: %s", turn_id, clause)
                await self._send_json({"type": "ai_reply_clause", "turn_id": turn_id, "text": clause})
                full_reply.append(clause)
                pcm_chunks = await asyncio.to_thread(lambda c=clause: list(self._tts.synthesize_pcm(c)))
                for chunk in pcm_chunks:
                    t_chunk = time.perf_counter()
                    base = max(t_chunk, self._ai_playback_until)
                    self._ai_playback_until = base + (len(chunk) / (self._sample_rate * 2))
                    await self._send_bytes(chunk)
                    if not eval_sent:
                        eval_sent = True
                        await self._emit_turn_evals(turn_id, timings, t_first_clause, time.perf_counter())
                self._played_clauses.append(clause)

            self.history.add_assistant(" ".join(full_reply))
            await self._send_json({"type": "ai_speaking_end", "turn_id": turn_id})
        except asyncio.CancelledError:
            self.history.add_assistant(" ".join(full_reply))
            self.history.rollback_last_assistant(self._played_clauses)
            stop_ms = (
                round((time.perf_counter() - self._barge_in_start) * 1000, 1)
                if self._barge_in_start is not None
                else 0.0
            )
            await self._send_json(
                {
                    "type": "ai_speaking_interrupted",
                    "turn_id": turn_id,
                    "barge_in_stop_ms": stop_ms,
                }
            )
            eval_logger.info(
                "[EVAL BARGE-IN] Turn %d stopped speaking and went silent in %.1f ms",
                turn_id,
                stop_ms,
            )
            raise

    async def _emit_turn_evals(
        self,
        turn_id: int,
        timings: dict[str, float | None],
        t_first_clause: float,
        t_first_audio: float,
    ) -> None:
        turn_start = timings["turn_start"] or t_first_audio
        speech_start = timings["speech_start"] or turn_start
        last_speech = timings["last_speech"] or speech_start
        turn_end = timings["turn_end"] or turn_start
        stt_done = timings["stt_done"] or turn_start

        payload: dict[str, Any] = {
            "type": "eval_metrics",
            "turn_id": turn_id,
            "voice_start_to_ai_speak_ms": round((t_first_audio - speech_start) * 1000, 1),
            "speech_duration_ms": round((last_speech - speech_start) * 1000, 1),
            "endpoint_wait_ms": round((turn_end - last_speech) * 1000, 1),
            "stt_ms": round((stt_done - turn_end) * 1000, 1),
            "llm_ttft_ms": round((t_first_clause - stt_done) * 1000, 1),
            "tts_first_chunk_ms": round((t_first_audio - t_first_clause) * 1000, 1),
            "processing_ms": round((t_first_audio - turn_end) * 1000, 1),
        }

        eval_logger.info(
            "[EVAL] Turn %d | voice_start->ai_speak=%.1fms (speech=%.1fms, endpoint_wait=%.1fms, stt=%.1fms, llm_ttft=%.1fms, tts=%.1fms | post_silence_processing=%.1fms)",
            turn_id,
            payload["voice_start_to_ai_speak_ms"],
            payload["speech_duration_ms"],
            payload["endpoint_wait_ms"],
            payload["stt_ms"],
            payload["llm_ttft_ms"],
            payload["tts_first_chunk_ms"],
            payload["processing_ms"],
        )

        barge_in_t = timings["barge_in_t"]
        if barge_in_t is not None:
            payload["barge_in_stop_ms"] = timings["barge_in_stop_ms"] or 0.0
            payload["barge_in_to_ai_speak_ms"] = round((t_first_audio - barge_in_t) * 1000, 1)
            eval_logger.info(
                "[EVAL BARGE-IN] Turn %d | stop_to_silent=%.1fms | barge_in->ai_speak=%.1fms",
                turn_id,
                payload["barge_in_stop_ms"],
                payload["barge_in_to_ai_speak_ms"],
            )

        await self._send_json(payload)

    async def handle_barge_in(self) -> None:
        """Cancel the active AI turn immediately and roll back unplayed text."""
        if self._active_task and not self._active_task.done():
            t_start = time.perf_counter()
            self._barge_in_start = t_start
            self._ai_playback_until = 0.0
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
            self._pending_barge_in_t = t_start
            self._pending_barge_in_stop_ms = round((time.perf_counter() - t_start) * 1000, 1)
            self._barge_in_start = None
        elif time.perf_counter() < self._ai_playback_until:
            t_start = time.perf_counter()
            self._ai_playback_until = 0.0
            self._pending_barge_in_t = t_start
            self._pending_barge_in_stop_ms = 0.0
            await self._send_json(
                {
                    "type": "ai_speaking_interrupted",
                    "turn_id": self._turn_id,
                    "barge_in_stop_ms": 0.0,
                }
            )
            eval_logger.info(
                "[EVAL BARGE-IN] Turn %d stopped playback and went silent in 0.0 ms",
                self._turn_id,
            )
        self._active_task = None

    async def close(self) -> None:
        """Clean up active tasks and VAD state on disconnect."""
        self._utterance_gen += 1
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
            try:
                await self._partial_task
            except asyncio.CancelledError:
                pass
        await self.handle_barge_in()
        self._vad.reset()
