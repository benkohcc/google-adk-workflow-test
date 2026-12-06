# ADK v1 vs. ADK 2.x Workflow vs. LangGraph — Parallel & Multi-Gate HITL POC

A lightweight proof-of-concept running **three workflow engines side-by-side** in the **same web UI** with a live engine toggle—**Google ADK v1 (`SequentialAgent`/`ParallelAgent`)**, **Google ADK 2.x (`google.adk.workflow.Workflow`)**, and **LangGraph (`StateGraph`)**—so you can directly compare how each handles sequential execution, parallel fan-out, multiple human-in-the-loop (HITL) gates, shared state, and step rewind / time-travel.

---

## Purpose

Multi-step agentic workflows often need humans to review, edit, and sign off at multiple checkpoints while running independent AI tasks in parallel—and occasionally rewinding to an earlier step to revise and overwrite downstream outputs. This project demonstrates a clean, reusable ADK pattern for:

- **Deterministic orchestration** using ADK's `SequentialAgent` + `ParallelAgent` (no LLM guessing what runs next).
- **Multi-gate pause & resume** using `ResumabilityConfig(is_resumable=True)` and `long_running_tool_ids` interrupts (pausing twice on the same `invocation_id`).
- **Parallel multilingual generation** running 3 `LlmAgent`s concurrently (English, French, Spanish) that all read from shared `session.state`.
- **Verbatim shared context passing** from **Agent 1 → Human Gate 1 → 3 Parallel Agents → Human Gate 2**.
- **Interactive 3-Engine UI & Live Activity Log**: Toggle between **ADK v1**, **ADK 2.x Workflow**, and **LangGraph** in the header while watching a **real-time Running Activity Log** (streamed via SSE and persisted to `output/workflow_audit.jsonl`) in a full-height right sidebar showing **Step**, **Actor**, **Content** (expandable text / versioned HTML links), and **Timestamp** for every generation, approval, and rewind.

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

Under the hood, the three engines handle **state and rewind** very differently:

- **ADK v1 (`agent/workflow.py`)**: Uses an append-only `Event` log + mutable `session.state` dict. Because `SequentialAgent` only moves forward, `server.py` keeps three sliced `Runner`s (`start_step=1|2|3`) and passes an explicit `clear_delta` to reset downstream keys on the same `session_id`.
- **ADK 2.x Workflow (`agent/adk2_workflow.py`)**: Uses `google.adk.workflow.Workflow`, `Edge(..., route=...)`, `JoinNode`, and `RequestInput`. Rewinding to Step 1, Step 2, or Step 3 **while paused at a gate** uses **native in-graph back-edges** (`route="rewind_step1" | "rewind_step2" | "rerun_step3"`) on **one single `invocation_id`**—zero sliced sub-pipelines needed. Once the workflow completes, that `invocation_id` terminates (post-completion rewind requires starting a new invocation and routing/seeding state in the application layer).
- **LangGraph (`agent/langgraph_workflow.py`)**: Uses a typed `WorkflowState` and a Git-like **immutable checkpoint tree** (`MemorySaver`) saved after every node. Rewinding uses **native checkpoint time-travel** (`aget_state_history()` + `aupdate_state()` on a past `checkpoint_id`) to fork a new branch—works both mid-run and post-completion.

---

## 3-Engine Comparison: ADK v1 vs. ADK 2.x Workflow vs. LangGraph

Toggle between **ADK v1**, **ADK 2.x Workflow**, and **LangGraph** in the top-right header of the UI to run the identical 4-step workflow on any engine and inspect the live trace in the bottom drawer.

| Dimension | ADK v1 (`agent/workflow.py`) | ADK 2.x Workflow (`agent/adk2_workflow.py`) | LangGraph (`agent/langgraph_workflow.py`) |
| :--- | :--- | :--- | :--- |
| **Orchestration Model** | Nested `SequentialAgent` + `ParallelAgent` *(deprecated in ADK 2.x)* | Graph-based `Workflow` with `START`, `Edge(..., route=...)`, and `JoinNode` | `StateGraph` with explicit nodes, edges, and conditional routing |
| **Shared State** | Untyped `session.state` dict (`output_key`, `state_delta`, `{key}` templating) | `ctx.state` + `output_key` + optional `state_schema` / `input_schema` / `output_schema` | Typed `WorkflowState(TypedDict)` merged per node |
| **HITL Pause / Resume** | `ResumabilityConfig` + `long_running_tool_ids` → `FunctionResponse` | Native `RequestInput` + `@node(rerun_on_resume=True)` + `ctx.resume_inputs` | `MemorySaver` + `interrupt(payload)` → `Command(resume=...)` |
| **Parallel Fan-Out / Join** | `ParallelAgent(sub_agents=[en, fr, es])` | Parallel `Edge`s + `JoinNode` (natively supports loop re-runs!) | Parallel edges converging on `final_approval_agent` |
| **Rewind / Time-Travel** | Application-layer: `start_step` sub-pipelines + manual `clear_delta` | **Native in-graph back-edges** (`route="rewind_step2"` / `"rerun_step3"`) on 1 `invocation_id` | **Native Git-like checkpoint tree**: fork from any past `checkpoint_id` (even post-completion) |
| **Agent Harness** | Full ADK harness (callbacks, `ArtifactService`, `CredentialService`, `adk web`/`eval`, MCP/A2A, Vertex AI) | Full ADK harness + per-node `RetryConfig` & `timeout` | Lean workflow engine (pair with LangSmith / custom harness) |

---

## UI Screenshots

### 1. Start Screen — 3-Engine Toggle, 4-Step Stepper & Full-Height Activity Log
![Start Screen — 3-engine toggle, topic input, 4-step stepper with 3 stacked parallel agents, and Running Activity Log sidebar](./docs/images/01-start-screen.png)

### 2. Step 2 — Human Gate 1 (Draft Review, Edit & Real-Time Activity Log)
![Human Gate 1 — Generated essay with Approve, Edit Document, Back to Step 1, and live Step 1 log entry](./docs/images/02-human-gate-1.png)

### 3. Step 4 — Human Gate 2 (3 Parallel EN/FR/ES HTML Pages & Per-Agent Log Entries)
![Human Gate 2 — Live preview of generated HTML pages across English, French, and Spanish with per-agent activity log links](./docs/images/03-human-gate-2-preview.png)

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
│   ├── workflow.py            # ADK v1: SequentialAgent, ParallelAgent (EN/FR/ES), Gate 1 & Gate 2 BaseAgents
│   ├── adk2_workflow.py       # ADK 2.x: google.adk.workflow.Workflow, JoinNode, RequestInput, native routed rewind loops
│   └── langgraph_workflow.py  # LangGraph: StateGraph, TypedDict state, interrupt(), MemorySaver time-travel
├── docs/
│   └── images/                # UI screenshots embedded in this README
├── server.py                  # 3-engine FastAPI server (/start, /resume, /approve-final, /rewind, /health, /output)
├── static/
│   └── index.html             # Single-page UI: 3-engine toggle, clickable 4-step stepper, editor, EN/FR/ES preview, inspector
├── test_workflow.py           # Offline smoke tests verifying ADK v1, ADK 2.x Workflow, and LangGraph
├── ADK_WORKFLOW_GUIDE.md      # Detailed architectural guide comparing ADK v1, ADK 2.x Workflow & LangGraph
├── pyproject.toml             # Python dependencies (google-adk, langgraph, fastapi, uvicorn, python-dotenv)
└── .env.example               # Environment variable template (GEMINI_API_KEY, GEMINI_MODEL)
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

