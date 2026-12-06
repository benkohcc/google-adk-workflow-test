# Google ADK Workflow — Human-in-the-Loop Proof of Concept

A lightweight proof-of-concept demonstrating how to use **Google ADK (Agent Development Kit)** in Python as a deterministic workflow orchestrator that passes shared context sequentially between **AI sub-agents and a human-in-the-loop (HITL) approval & editing gate**.

---

## Purpose

Multi-step agent workflows often need a human to review, approve, or directly edit an AI-generated artifact before downstream agents act on it. This project demonstrates a clean, reusable ADK pattern for:

- **Deterministic multi-step orchestration** using ADK's `SequentialAgent` (no LLM guessing what step runs next).
- **Native pause & resume** using ADK's `ResumabilityConfig(is_resumable=True)` and `long_running_tool_ids` interrupts.
- **Sequential shared context passing** from **Agent 1 → Human → Agent 2** via `session.state`, preserving human edits verbatim without unintended LLM rewriting.
- **Interactive inspection** via a lightweight FastAPI + single-page HTML/JS web UI with a live ADK Session State & Event Inspector.

---

## How It Works

### Workflow Architecture

```mermaid
flowchart LR
    Start["User enters topic<br/>POST /api/workflow/start"] --> S1["Step 1: writer_agent<br/>(LlmAgent)"]
    S1 -- "output_key='draft_document'<br/>→ session.state" --> S2["Step 2: human_review_agent<br/>(Custom BaseAgent)"]
    S2 -- "Emits long_running_tool_ids<br/>Pauses SequentialAgent" --> UI{"Human Gate UI"}
    UI -- "Approve & Continue" --> Resume["POST /api/workflow/resume<br/>Resumes same invocation_id"]
    UI -- "Edit Document → Done" --> Resume
    Resume -- "EventActions(state_delta)<br/>→ session.state['final_document']" --> S3["Step 3: webpage_agent<br/>(LlmAgent)"]
    S3 -- "Injects {final_document}<br/>output_key='webpage_html'" --> Out["Live Preview +<br/>output/latest.html"]
```

### Step-by-Step Lifecycle

1. **Step 1 — `writer_agent` (`LlmAgent`)**
   - Takes the topic entered in the UI (defaults to *"Why Roger Federer is the greatest tennis player in history"*).
   - Calls Gemini (`gemini-3.5-flash-lite` by default) to write a ~200-word essay.
   - Automatically writes its output into shared session state via `output_key="draft_document"`.

2. **Step 2 — `human_review_agent` (`HumanReviewGateAgent`, a custom `BaseAgent`)**
   - Because the ADK `App` is configured with `ResumabilityConfig(is_resumable=True)`, `SequentialAgent` writes a checkpoint before entering `human_review_agent`.
   - On initial entry, `human_review_agent` reads `draft_document` from `session.state` and emits an ADK `Event` with `long_running_tool_ids={call_id}` and a matching `FunctionCall`.
   - `SequentialAgent` detects the interrupt (`ctx.should_pause_invocation(event) == True`) and **pauses immediately**—`webpage_agent` does not run yet.
   - The web UI displays the draft with two choices:
     - **Approve & Continue** — forwards the draft unchanged.
     - **Edit Document → Done** — opens a document editor so the human can modify the text before sending it onward.
   - When the human submits, the backend calls `runner.run_async(..., invocation_id=paused_invocation_id, new_message=FunctionResponse(...))`.
   - ADK reloads its checkpoint (skipping `writer_agent`), completes `human_review_agent`, and commits the human's exact text verbatim into `session.state["final_document"]` via `EventActions(state_delta=...)`.

3. **Step 3 — `webpage_agent` (`LlmAgent`)**
   - `SequentialAgent` automatically advances to `webpage_agent`.
   - ADK injects `{final_document}` directly from `session.state` into `webpage_agent`'s prompt template.
   - Gemini converts the exact approved/edited document into a styled, standalone HTML5 page (`output_key="webpage_html"`).
   - The server saves the result to `output/page_<session_id>.html` (and `output/latest.html`) and renders a live preview in the browser alongside the raw HTML source and ADK event trace.

---

## Where Does the Document Live?

In this POC, `server.py` uses ADK's `InMemorySessionService()`, so `draft_document`, `final_document`, and workflow checkpoints live in Python memory while a run is active, and the final HTML is written to disk in `output/` upon completion.

For production apps where humans may approve hours or days later, swap `InMemorySessionService()` for:
- **`DatabaseSessionService`** (SQLite / PostgreSQL) or **`VertexAiSessionService`** to persist `session.state` and checkpoints across restarts with zero changes to `agent/workflow.py`.
- **ADK `ArtifactService`** (e.g., `GcsArtifactService`) for large or versioned binary/text files.

For a deeper dive into ADK shared context, pause/resume internals, and reusable blueprints (`LoopAgent` reject/revise loops, `ParallelAgent` pre-review fan-out, multi-gate pipelines), see [`ADK_WORKFLOW_GUIDE.md`](./ADK_WORKFLOW_GUIDE.md).

---

## Project Structure

```text
.
├── agent/
│   ├── __init__.py
│   └── workflow.py          # SequentialAgent, writer_agent, HumanReviewGateAgent, webpage_agent, App
├── server.py                # FastAPI server wrapping ADK Runner (/start, /resume, /health, /output)
├── static/
│   └── index.html           # Single-page UI: topic input, 3-step tracker, Approve/Edit editor, live preview, state inspector
├── test_workflow.py         # Offline smoke tests verifying ADK pause/resume for both Approve and Edit paths
├── ADK_WORKFLOW_GUIDE.md    # Detailed architectural guide & patterns for future ADK projects
├── pyproject.toml           # Python dependencies (google-adk, fastapi, uvicorn, python-dotenv)
└── .env.example             # Environment variable template (GEMINI_API_KEY, GEMINI_MODEL)
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Install Dependencies
```bash
uv sync
```

### 2. Configure Your Environment
```bash
cp .env.example .env
```
Open `.env` and add your Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Run the App
```bash
uv run uvicorn server:app --reload
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser:
1. Enter any topic (or keep the Roger Federer default) and click **Start Workflow**.
2. Review the generated draft at Step 2—click **Approve & Continue** or **Edit Document** → **Done & Send to Next Step**.
3. Inspect the live generated webpage and expand the **ADK Session State & Event Inspector** to see `session_id`, `invocation_id`, and event transitions.

---

## Offline Verification (No API Key Required)

Run the included smoke test to verify `SequentialAgent` pause/resume mechanics and verbatim state passing offline using deterministic stub agents:

```bash
uv run python test_workflow.py
```
