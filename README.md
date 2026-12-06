# Google ADK Workflow — Parallel & Multi-Gate Human-in-the-Loop POC

A lightweight proof-of-concept demonstrating how to use **Google ADK (Agent Development Kit)** in Python as a deterministic workflow orchestrator that combines **sequential execution**, **parallel fan-out**, **multiple human-in-the-loop (HITL) gates**, **shared `session.state` context**, and **step rewind with state overwriting**.

---

## Purpose

Multi-step agentic workflows often need humans to review, edit, and sign off at multiple checkpoints while running independent AI tasks in parallel—and occasionally rewinding to an earlier step to revise and overwrite downstream outputs. This project demonstrates a clean, reusable ADK pattern for:

- **Deterministic orchestration** using ADK's `SequentialAgent` + `ParallelAgent` (no LLM guessing what runs next).
- **Multi-gate pause & resume** using `ResumabilityConfig(is_resumable=True)` and `long_running_tool_ids` interrupts (pausing twice on the same `invocation_id`).
- **Parallel multilingual generation** running 3 `LlmAgent`s concurrently (English, French, Spanish) that all read from shared `session.state`.
- **Verbatim shared context passing** from **Agent 1 → Human Gate 1 → 3 Parallel Agents → Human Gate 2**.
- **Step rewind** allowing the user to jump back to Step 1, Step 2, or Step 3, clearing downstream state and forcing all subsequent phases to re-run and overwrite prior outputs.

---

## How It Works

### Workflow Architecture

```mermaid
flowchart LR
    W["1. writer_agent"] -->|draft_document| G1(["2. human_review_agent (Gate 1)"])
    G1 -->|final_document| EN["3a. webpage_agent_en (English)"]
    G1 -->|final_document| FR["3b. webpage_agent_fr (French)"]
    G1 -->|final_document| ES["3c. webpage_agent_es (Spanish)"]
    EN --> G2(["4. final_approval_agent (Gate 2)"])
    FR --> G2
    ES --> G2
    G2 -->|Approved| Done(["Saved to output/"])
```

*(Users can also rewind to Step 1, Step 2, or Step 3 at any time to overwrite downstream outputs and re-run later steps.)*

### Step-by-Step Lifecycle

1. **Step 1 — `writer_agent` (`LlmAgent`)**
   - Takes any topic entered in the UI (defaults to *"Why Roger Federer is the greatest tennis player in history"*).
   - Calls Gemini (`gemini-3.5-flash-lite` by default) to draft a ~200-word essay and writes it to `session.state["draft_document"]` via `output_key`.

2. **Step 2 — `human_review_agent` (Gate 1 — `HumanReviewGateAgent`)**
   - Pauses the `SequentialAgent` invocation via `long_running_tool_ids` (`human_review_gate`).
   - In the UI, the human can **Approve** the draft as-is or click **Edit Document** to modify it and click **Done**.
   - Resuming the paused `invocation_id` writes the verbatim text into `session.state["final_document"]` via `EventActions(state_delta=...)`.

3. **Step 3 — `multilingual_webpage_agents` (`ParallelAgent`)**
   - Runs three `LlmAgent`s **concurrently**, each reading `{final_document}` from `session.state`:
     - `webpage_agent_en` → English HTML5 page (`webpage_html_en`)
     - `webpage_agent_fr` → French HTML5 page (`webpage_html_fr`)
     - `webpage_agent_es` → Spanish HTML5 page (`webpage_html_es`)
   - Saves all 3 HTML artifacts to `output/page_<session_id>_{en,fr,es}.html` and `output/latest_{en,fr,es}.html`.

4. **Step 4 — `final_approval_agent` (Gate 2 — `FinalApprovalGateAgent`)**
   - Pauses a second time on the same `invocation_id` via `long_running_tool_ids` (`final_html_approval_gate`) after all 3 parallel agents finish.
   - The UI displays language tabs (**English**, **Français**, **Español**) with live `<iframe>` previews and raw HTML source.
   - Clicking **Approve All 3 HTML Artifacts** resumes Gate 2 (`POST /api/workflow/approve-final`), commits `final_approval_status="approved"` and `approved_languages=["en", "fr", "es"]`, and completes the workflow.

### Going Back to an Earlier Step (Rewind & Overwrite)

At any point after Step 1—including after all 3 HTML artifacts have been approved—you can rewind to an earlier step by clicking any completed step card in the 4-step stepper or using the **← Back to Step 1**, **← Back to Step 2 (Edit Draft)**, and **↻ Re-run Step 3 (3 Pages)** buttons.

Rewinding calls `POST /api/workflow/rewind` (`{ session_id, target_step }`), clears all downstream state on the same `session_id`, and forces you to progress through every subsequent phase again so prior outputs are overwritten:

| Rewind Target | What Is Preserved | What Is Cleared & Overwritten | Phases Re-Run |
| :--- | :--- | :--- | :--- |
| **Step 1 (Writer)** | `session_id`, prior topic pre-filled | `draft_document`, `final_document`, `webpage_html_{en,fr,es}`, `final_approval_status`, `approved_languages` | Steps 1 → 2 → 3 → 4 |
| **Step 2 (Gate 1)** | `session_id`, last submitted `final_document` (pre-populated in Gate 1, falling back to `draft_document`) | `webpage_html_{en,fr,es}`, `final_approval_status`, `approved_languages` | Steps 2 → 3 → 4 |
| **Step 3 (Parallel Pages)** | `session_id`, `draft_document`, `final_document` | `webpage_html_{en,fr,es}` (and `output/` HTML files), `final_approval_status`, `approved_languages` | Steps 3 → 4 |

Under the hood, ADK's `invocation_id` only advances forward, so `server.py` keeps three `Runner` instances (`create_workflow_app(start_step=1|2|3)`) sharing the same `session_service`. Rewinding starts a fresh `invocation_id` at `target_step` on the **same `session_id`** while clearing downstream keys via `state_delta`, preserving the full history in the Event Inspector.

---

## UI Screenshots

### 1. Start Screen & 4-Step Pipeline Stepper
![Start Screen — Topic input and 4-step pipeline with 3 stacked parallel agents](./docs/images/01-start-screen.png)

### 2. Step 2 — Human Gate 1 (Draft Review, Edit & Rewind)
![Human Gate 1 — Generated essay with Approve, Edit Document, and Back to Step 1 controls](./docs/images/02-human-gate-1.png)

### 3. Step 4 — Human Gate 2 (3 Parallel EN/FR/ES HTML Pages & Final Approval)
![Human Gate 2 — Live preview of generated HTML pages across English, French, and Spanish with final approval gate](./docs/images/03-human-gate-2-preview.png)

---

## Where Do the Documents Live?

In this POC, `server.py` uses ADK's `InMemorySessionService()`, so `draft_document`, `final_document`, `webpage_html_{en,fr,es}`, and checkpoints live in Python memory while the server is running, and the 3 HTML files are written to `output/`.

For production apps where humans approve asynchronously (hours/days later), swap `InMemorySessionService()` for **`DatabaseSessionService`** (SQLite / PostgreSQL) or **`VertexAiSessionService`**—zero changes needed in `agent/workflow.py`.

For a deeper architectural walkthrough and blueprints for other projects, see [`ADK_WORKFLOW_GUIDE.md`](./ADK_WORKFLOW_GUIDE.md).

---

## Project Structure

```text
.
├── agent/
│   ├── __init__.py
│   └── workflow.py          # SequentialAgent, ParallelAgent (EN/FR/ES), HumanReviewGateAgent, FinalApprovalGateAgent, App
├── server.py                # FastAPI server wrapping ADK Runners (/start, /resume, /approve-final, /rewind, /health, /output)
├── static/
│   └── index.html           # Single-page UI: topic input, clickable 4-step stepper, editor, EN/FR/ES preview, Gate 2, state inspector
├── test_workflow.py         # Offline smoke tests verifying Gate 1, 3 parallel agents, Gate 2, and rewind state overwriting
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
1. Enter a topic and click **Start Workflow**.
2. At **Gate 1**, approve the draft or click **Edit Document** → **Done**.
3. Wait for the **3 parallel webpage agents (EN, FR, ES)** to finish, then inspect all 3 language tabs at **Gate 2** and click **Approve All 3 HTML Artifacts**.
4. Try clicking an earlier step in the 4-step stepper to rewind, overwrite downstream outputs, and progress through the phases again.

---

## Offline Verification (No API Key Required)

Run the included smoke tests to verify Gate 1 pause/resume, 3-agent parallel execution, Gate 2 final approval, and Step 2 rewind/overwriting offline:

```bash
uv run python test_workflow.py
```

---

## Next Steps: Process Recovery & Production Hardening

Right now, this POC stores ADK sessions (`InMemorySessionService`) and run metadata (`workflow_runs`) in Python memory, so a server crash or restart clears active and paused workflows. Because `ResumabilityConfig(is_resumable=True)` is already enabled on the ADK `App`, making the workflow crash-resilient requires four focused upgrades:

1. **Durable Session Storage**: Replace `InMemorySessionService()` in `server.py` with `DatabaseSessionService` (SQLite / PostgreSQL) or `VertexAiSessionService`. ADK automatically persists `session.state`, events, and per-agent checkpoints (including per-branch completion inside `ParallelAgent`, so a crash after EN and FR finish only re-runs ES on resume).
2. **Persist Run Metadata**: Move `workflow_runs` (`session_id`, `invocation_id`, `call_id`, `runner_step`, `status`) into a database table so paused gates survive restarts.
3. **Mid-Flight Crash Recovery**: Add a startup recovery sweep or background worker queue (e.g., Cloud Tasks, Celery, or a DB job poller) that detects runs left in `status = "running"` after an unexpected crash and resumes their saved `invocation_id` via `runner.run_async(...)`—or expose a `/api/workflow/{session_id}` status endpoint so the UI can offer a **Resume** action.
4. **Async Human Notifications (Optional)**: Pair the durable database with single-use review tokens sent via email or Slack (`https://yourapp.com/review/<token>`) so reviewers can approve or edit hours or days later.

