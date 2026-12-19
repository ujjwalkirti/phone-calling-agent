# AGENTS.md — Project Rulebook

Read and follow these rules at the start of every session in `phone-calling-agent`.

## 1. Communication Style
- **Be short and crisp.** Never write long paragraphs.
- Use concise bullet points, exact commands, and clickable file links.

## 2. Skills-First Workflow (Mandatory)
Before starting any task—planning, implementing, debugging, reviewing, or finishing—**always read and follow the matching `SKILL.md` in `.agents/skills/` first**:
- **New feature / design:** `brainstorming` → `writing-plans`
- **Executing a plan:** `subagent-driven-development` or `executing-plans`
- **Writing code / bugfixes:** `test-driven-development` (TDD: failing test first)
- **Debugging failures:** `systematic-debugging`
- **Before claiming done:** `verification-before-completion` (run tests & observe output)
- **Code review / branch wrap-up:** `requesting-code-review`, `receiving-code-review`, `finishing-a-development-branch`

## 3. Project Architecture & Guardrails
- **Backend:** `backend-orchestrator/` — Python 3.12 managed with `uv` (`uv run ...`).
- **Wire Protocol:** Single `/ws/call` WebSocket carrying 16 kHz, 16-bit mono PCM binary frames + JSON control events (`barge_in`, `turn_end`, `ai_speaking_start`, etc.) tracked by `turn_id`.
- **Zero LLM Math:** All arithmetic must run deterministically in Python tools, never computed by the LLM.
- **Zero Cold-Start:** Pre-load `silero-vad`, `faster-whisper`, and `piper-tts` once in FastAPI `lifespan`.
- **Clause-Level TTS:** Stream TTS on sentence/clause boundaries; never wait for full LLM completion.
