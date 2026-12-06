# ADK v1 vs. ADK 2.x Workflow vs. LangGraph — Parallel & Multi-Gate HITL POC

A lightweight proof-of-concept running **three workflow engines side-by-side** in the **same web UI** with a live engine toggle—**Google ADK v1 (`SequentialAgent`/`ParallelAgent`)**, **Google ADK 2.x (`google.adk.workflow.Workflow`)**, and **LangGraph (`StateGraph`)**—so you can directly compare how each handles sequential execution, parallel fan-out, multiple human-in-the-loop (HITL) gates, shared state, and step rewind / time-travel.

---

## Purpose

Multi-step agentic workflows often need humans to review, edit, and sign off at multiple checkpoints while running independent AI tasks in parallel—and occasionally rewinding to an earlier step to revise and overwrite downstream outputs. This project demonstrates a clean, reusable ADK pattern for:

- **Deterministic orchestration** using ADK's `SequentialAgent` + `ParallelAgent` (no LLM guessing what runs next).
- **Multi-gate pause & resume** using `ResumabilityConfig(is_resumable=True)` and `long_running_tool_ids` interrupts (pausing twice on the same `invocation_id`).
- **Parallel multilingual generation** running 3 `LlmAgent`s concurrently (English, French, Spanish) that all read from shared `session.state`.
- **Verbatim shared context passing** from **Agent 1 → Human Gate 1 → 3 Parallel Agents → Human Gate 2**.
- **Interactive 3-Engine UI, Live Activity Log & Versioned Artifacts**: Toggle between **ADK v1**, **ADK 2.x Workflow**, and **LangGraph** in the header while using the full-height tabbed right sidebar:
  - **Activity Log** tab — real-time SSE stream (`/api/audit-log/stream`, persisted to `output/workflow_audit.jsonl`) showing **Step**, **Actor**, **Content** (expandable text / HTML links), and **Timestamp** immediately on every step transition.
  - **Artifacts** tab — lists each generated file (`draft_essay.txt`, `approved_document.txt`, `webpage_{en,fr,es}.html`) once without duplicating rows, increments versions (`v1`, `v2`, ...) on rewind/regeneration, defaults to opening the latest version, provides a version pulldown for older versions, and displays the latest update timestamp.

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
   - Pauses the workflow for human review.
   - In the UI, the human can **Approve** the draft as-is, **edit manually** via **Edit Document**, or **converse with the ADK Draft Editor Agent** (`agent/chat_editor.py`, equipped with `google_search` grounding) right inside Gate 1 to look up facts and revise the draft iteratively (each AI edit increments `draft_essay.txt` in the **Artifacts** tab and streams to the **Activity Log**).
   - Resuming commits the verbatim text into shared state (`final_document`).

3. **Step 3 — `multilingual_webpage_agents` (`ParallelAgent`)**
   - Runs three `LlmAgent`s **concurrently**, each reading `{final_document}` from `session.state`:
     - `webpage_agent_en` → English HTML5 page (`webpage_html_en`)
     - `webpage_agent_fr` → French HTML5 page (`webpage_html_fr`)
     - `webpage_agent_es` → Spanish HTML5 page (`webpage_html_es`)
   - Saves all 3 HTML artifacts to `output/page_<session_id>_{en,fr,es}.html` and `output/latest_{en,fr,es}.html`.

4. **Step 4 — `final_approval_agent` (Gate 2 — `FinalApprovalGateAgent`)**
   - Pauses a second time after all 3 parallel agents finish.
   - The UI displays language tabs (**English**, **Français**, **Español**) with live `<iframe>` previews, raw HTML source, and a **Chat with AI Web Designer** panel (`agent/chat_editor.py`, ADK `LlmAgent` with `google_search`) that lets you converse with AI to refine styling, layout, or factual details on the **current language tab** or **all 3 languages** in parallel (incrementing `webpage_{en,fr,es}.html` versions in the **Artifacts** tab).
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

| Category | ADK 1.x (`agent/workflow.py`) | ADK 2.x (`agent/adk2_workflow.py`) | LangGraph (`agent/langgraph_workflow.py`) | Winner & Why |
| :--- | :--- | :--- | :--- | :--- |
| **Workflow Control Flow** *(branching, loops, parallel fan-in)* | Rigid tree (`SequentialAgent` / `ParallelAgent`); no conditional routing; deprecated in 2.16+ | Explicit graph with `Edge(..., route=...)`, cycles, and loop-aware `JoinNode` | Explicit graph with conditional edges, `Send()` dynamic fan-out, and arbitrary cycles | **Tie: ADK 2.x & LangGraph** — both support native graphs, loops, and parallel fan-in; LangGraph has a slight edge for mature dynamic fan-out (`Send()`). |
| **HITL Pause & Resume** | Works via `ResumabilityConfig` + custom `BaseAgent` emitting `long_running_tool_ids` (verbose) | Clean `RequestInput(response_schema=...)`, `@node(rerun_on_resume=True)`, plus built-in `require_confirmation` & OAuth gates | Cleanest Python API: 1-line `interrupt(payload)` + `Command(resume=...)` | **Tie: ADK 2.x & LangGraph** — LangGraph has a terser Python API (only `thread_id` needed to resume); ADK 2.x adds typed `response_schema`, built-in confirmation/OAuth gates, and `adk web` rendering. |
| **Shared Context & State Typing** | Untyped `session.state` dict; convenient `output_key` + `{key}` prompt templating | `ctx.state` + `output_key` + optional `state_schema` / `input_schema` / `output_schema` | Strongly typed `TypedDict` / Pydantic `State` + reducers; explicit Python reads | **Tie: ADK 2.x & LangGraph** — ADK 2.x wins on zero-boilerplate `{key}` prompt templating; LangGraph wins on strict state typing and reducers. |
| **Mid-Run Rewind** *(while paused at Gate 1/2)* | Application-layer: 3 sliced `start_step` runners + manual `clear_delta` | **Native** in-graph back-edges (`route="rewind_step2"` / `"rerun_step3"`) on 1 `invocation_id` | **Native** checkpoint time-travel (`aget_state_history` + `aupdate_state`) | **Tie: ADK 2.x & LangGraph** — both eliminate manual `start_step` slicing and `clear_delta` maintenance while a run is active. |
| **Post-Completion Rewind & Time-Travel** | Application-layer: new invocation + `start_step` + manual `clear_delta` | Application-layer: `invocation_id` terminates on completion (needs `entry_router` + `state_delta`) | **Native**: every past `checkpoint_id` stays addressable forever; supports Git-like branching | **LangGraph** — the only option where past checkpoints stay reopenable and forkable after reaching `END` with zero extra routing code. |
| **Email HITL & "Decline" Routing** | Clunky: `SequentialAgent` has no native Decline branch | Clean: `route="decline"` ends or loops back to auto-revise | Cleanest: conditional edge or `Command(goto=...)`, plus only `thread_id` needed in DB | **LangGraph** — only `thread_id` needs to be stored per approval token, and Decline routes cleanly even with post-end reopenability. |
| **Session & Mid-Flight Crash Recovery** | Good with `DatabaseSessionService` (tracks per-branch `end_of_agents`) | Good with `DatabaseSessionService` + per-node `RetryConfig` & `timeout` | Excellent with `PostgresSaver` (every super-step is an atomic checkpoint) | **Tie: ADK 2.x & LangGraph** — both persist checkpoints to Postgres and skip completed work on resume; ADK 2.x adds built-in per-node retries/timeouts. |
| **Agent Harness Batteries** *(guardrails, artifacts, OAuth, evals, Dev UI, Live audio/video, MCP/A2A)* | Full open-source ADK harness + Vertex AI Agent Engine | Full open-source ADK harness + per-node retries/timeouts + Vertex AI | Lean workflow engine only (harness requires custom code or LangSmith / LangGraph Platform) | **ADK 2.x** — ships guardrails, versioned artifacts, OAuth credentials, `adk web`/`eval`, Gemini Live, and MCP/A2A out of the box in OSS. |
| **Multi-Model & Cloud Portability** | Gemini/GCP-first (other models via LiteLLM) | Gemini/GCP-first (other models via LiteLLM) | First-class across OpenAI, Anthropic, Gemini, Bedrock, and local models | **LangGraph** — vendor-neutral by design with first-class integrations across all major LLM providers and clouds. |
| **Future-Proofness** | Deprecated in `google-adk 2.16+` | Active future of Google ADK *(still maturing—e.g. cannot yet nest inside `LlmAgent`)* | Mature, battle-tested in production | **LangGraph** *(today)* / **ADK 2.x** *(on GCP)* — LangGraph is production-hardened today; ADK 2.x is the forward-looking path for GCP/Gemini shops. |

### Summary Pros & Cons

- **ADK 1.x (`SequentialAgent` + `ParallelAgent`)**
  - **Pros:** Easy to read for simple linear/parallel pipelines; effortless `output_key` + `{key}` templating; full ADK harness.
  - **Cons:** Deprecated in ADK 2.x; no conditional routing (awkward for Decline); mid-workflow rewind requires application-layer `start_step` slicing and manual `clear_delta` lists.
  - **Verdict:** Avoid for new complex workflows—use ADK 2.x `Workflow` instead.
- **ADK 2.x (`google.adk.workflow.Workflow`)**
  - **Pros:** Combines graph orchestration (`Edge` routes, `JoinNode`, loops, `RequestInput`, `RetryConfig`) with the full open-source ADK agent harness (guardrails, `ArtifactService`, `CredentialService`, `adk web`/`eval`, Gemini Live, MCP/A2A, Vertex AI). Native mid-run rewind on 1 `invocation_id`.
  - **Cons:** Linear session history (no Git-like checkpoint branching); post-completion rewind requires application-layer routing; newer API still maturing.
  - **Verdict:** Best choice for **Gemini / Google Cloud** apps that want one unified open-source agent harness + graph workflows.
- **LangGraph (`StateGraph`)**
  - **Pros:** Best-in-class workflow engine—cleanest HITL (`interrupt()`), native per-node checkpointing, effortless mid-run *and* post-completion time-travel/branching across any number of complex processes with zero `clear_delta` code, and multi-vendor LLM portability.
  - **Cons:** Workflow engine only, not a full open-source agent harness—you build your own OAuth/artifact/guardrail plumbing (or adopt LangSmith / LangGraph Platform).
  - **Verdict:** Best choice for platforms running **many diverse, complex business workflows** where arbitrary branching, multi-model flexibility, and universal rewind/time-travel are top priorities.

### What "Agent Harness Batteries" Actually Mean (ADK 2.x vs. LangGraph + LangSmith)

| ADK 2.x Feature | What It Means in Practice | What You Do in LangGraph Instead | Does LangSmith Cover It? |
| :--- | :--- | :--- | :--- |
| **Guardrails** *(lifecycle callbacks & plugins)* | Standardized hook points (`before_model`, `before_tool`, `Runner` plugins) to enforce PII redaction, policy checks, or tool blocks globally across every agent. *(You still write or call the check logic itself.)* | Centralize LLM/tool calls in a shared Python wrapper, or add explicit `guardrail_node`s in the graph (which also lets failures route to a human or revision loop). | **No** — LangSmith flags issues in traces/evals after the fact rather than blocking inline at runtime. |
| **Versioned Artifacts** *(`ArtifactService`)* | Built-in `ctx.save_artifact()` / `load_artifact()` with automatic `v0`/`v1`/`v2` versioning in GCS (like the Artifacts panel we built manually in `server.py`). | Build a thin S3/GCS + DB version table (similar to `_record_artifact` in `server.py`). | **No** — LangSmith stores debug traces, not user-facing versioned files. |
| **Tool OAuth / User Credentials** *(`CredentialService`)* | Pause mid-tool to run an end-user OAuth consent flow (e.g., user's Google Drive or Salesforce), store/refresh tokens, and resume. | Build your own OAuth redirect/token vault or use a tool-auth provider (Arcade, Composio, Auth0). | **No** — LangGraph Platform handles auth *into* your API, not end-user OAuth for downstream tools. |
| **Dev UI & Evals** *(`adk web` / `adk eval`)* | Visual local trace/state inspector and golden-dataset regression evals bundled free in OSS. | Use **LangSmith + LangGraph Studio**. | **Yes (and better)** — LangSmith + LangGraph Studio are more polished, with SaaS pricing at team scale. |
| **Live Audio / Video** *(Gemini Live API)* | Real-time bidirectional voice/video streaming on the same agent code. | Wire a separate realtime stack (LiveKit, Pipecat, or Gemini Live SDK). | **No.** |
| **MCP & A2A** | Plug in external MCP tool servers and expose/call agents via the Agent-to-Agent (A2A) protocol. | MCP is equally easy (`langchain-mcp-adapters`); A2A requires adding a wrapper. | **No** — LangGraph Platform exposes its own Threads/Assistants API rather than A2A. |
| **Managed Deployment** | One-command deploy to **Vertex AI Agent Engine** with managed sessions/memory/Cloud Trace. | Self-host FastAPI + Postgres, or deploy to **LangGraph Platform**. | **Yes** *(via paid LangGraph Platform)*. |

#### The Honest Bottom Line

If you choose **LangGraph + LangSmith** for **business/document workflows like this POC** (drafting, human review/email gates, parallel generation, rewinding, DB/Asana integrations):

- **What LangSmith completely solves (and improves on):** Observability, debugging, visual graph stepping, and evals.
- **What you "lose" that is actually trivial to build yourself:** Versioned artifacts (similar to `_record_artifact` in `server.py`) and basic PII/policy guardrails.
- **What you would genuinely miss (only if you actually need them):**
  1. Zero-cost self-hosted OSS observability/evals (if you don't want to pay for LangSmith at scale)
  2. Real-time voice/video (Gemini Live)
  3. Turnkey per-user OAuth tool flows or enterprise A2A interop on Google Cloud / Vertex AI

If your roadmap is **many complex document/approval workflows with rewind and multi-model flexibility**, you aren't losing anything painful by choosing **LangGraph + LangSmith**. If your roadmap is **GCP/Vertex AI-native enterprise agents with voice, OAuth tools, and free OSS tooling**, **ADK 2.x** saves you real plumbing.

---

## UI Screenshots

### 1. Start Screen — 3-Engine Toggle, 4-Step Stepper & Tabbed Right Sidebar
![Start Screen — 3-engine toggle, topic input, 4-step stepper with 3 stacked parallel agents, and tabbed Activity Log / Artifacts sidebar](./docs/images/01-start-screen.png)

### 2. Step 2 — Human Gate 1 (Manual Editor + Conversational AI Editor Chat)
![Human Gate 1 — Generated essay with Approve, Edit Document, Back to Step 1, Chat with AI Editor, and live Activity Log](./docs/images/02-human-gate-1.png)

### 3. Step 4 — Human Gate 2 (3 Parallel HTML Pages + Conversational AI Web Designer)
![Human Gate 2 — Live HTML preview across English, French, and Spanish with Chat with AI Web Designer and per-agent activity log links](./docs/images/03-human-gate-2-preview.png)

### 4. Artifacts Tab — Versioned Files (`v1`, `v2`, ...) with Version Pulldown
![Artifacts Tab — Versioned files with clickable links, version selector pulldowns showing v2 latest and v1 history, and latest update timestamps](./docs/images/04-artifacts-panel.png)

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
│   ├── langgraph_workflow.py  # LangGraph: StateGraph, TypedDict state, interrupt(), MemorySaver time-travel
│   └── chat_editor.py         # Standalone ADK LlmAgent wrappers (with google_search) for Gate 1 & Gate 2 AI chat editing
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

## Next Steps: Session Recovery & Email HITL Gateway (All 3 Engines)

Right now, this POC keeps workflow sessions (`InMemorySessionService` / `MemorySaver`) and `workflow_runs` in Python memory, so a server crash or restart clears active and paused workflows. Moving to durable session recovery and email-based approvals follows the same production blueprint across all three engines, with only a few engine-specific differences:

### 1. Session & Crash Recovery Strategy

| Layer | ADK v1 (`SequentialAgent`) | ADK 2.x (`Workflow`) | LangGraph (`StateGraph`) |
| :--- | :--- | :--- | :--- |
| **Durable State Store** | `DatabaseSessionService` (SQLite/Postgres) or `VertexAiSessionService` | `DatabaseSessionService` (SQLite/Postgres) or `VertexAiSessionService` | `PostgresSaver` / `SqliteSaver` checkpointer |
| **Run Metadata Table** | Persist `session_id`, `invocation_id`, `call_id`, `tool_name`, `runner_step`, `status` | Persist `session_id`, `invocation_id`, `interrupt_id`, `status` | Persist `thread_id`, `checkpoint_id`, `status` |
| **Crash While Paused at Gate** | 100% resumable via saved `invocation_id` + `call_id` | 100% resumable via saved `invocation_id` + `interrupt_id` | 100% resumable via `thread_id` |
| **Crash Mid-Parallel Step** | ADK tracks per-branch completion (`end_of_agents`); resume skips finished branches | `Workflow` + `JoinNode` tracks completed nodes and resumes unfinished ones | Checkpointer resumes from last completed super-step |
| **Mid-Flight Auto-Recovery** | Startup sweep / worker queue finds DB rows stuck in `status="running"` and calls `run_async(..., invocation_id=...)` | Same startup sweep / worker queue calling `adk2_runner.run_async(..., invocation_id=...)` | Same startup sweep / worker queue calling `graph.ainvoke(None, config={"configurable": {"thread_id": ...}})` |

### 2. Email Approval Gateway (Quick Links + Full Review Page)

To let reviewers approve/decline via email links **or** navigate to a web page to review and edit:

1. **`hitl_approvals` DB Table**: When any gate pauses, generate a random single-use token (`secrets.token_urlsafe(32)`), store its **SHA-256 hash** alongside the engine's resume IDs, `assignee_email`, `status` (`pending` → `processing` → `approved` / `declined` / `expired`), and `expires_at`.
2. **Email With Both Paths**: Send an email (via Resend, SES, Postmark, or Gmail SMTP) with 3 links:
   - **Approve**: `https://yourapp.com/hitl/{token}?intent=approve`
   - **Decline**: `https://yourapp.com/hitl/{token}?intent=decline`
   - **Review & Edit**: `https://yourapp.com/hitl/{token}`
3. **Never Mutate on `GET`**: Enterprise email scanners pre-fetch `GET` links. `?intent=approve|decline` opens a lightweight 1-click confirmation card requiring a `POST` click; `/hitl/{token}` opens the full review/editor UI loaded from durable storage.
4. **Atomic, Async `POST /hitl/{token}/decision`**: Atomically lock the token (`UPDATE hitl_approvals SET status='processing' WHERE token_hash=$1 AND status='pending' AND expires_at > NOW()`), return `200 OK` immediately, and resume the workflow in a background worker:
   - **ADK v1**: `runners[runner_step].run_async(..., invocation_id=..., new_message=FunctionResponse(id=call_id, name=tool_name, response=decision))` *(Note: `SequentialAgent` lacks native Decline branching—requires escalating or checking a `declined` flag.)*
   - **ADK 2.x**: `adk2_runner.run_async(..., invocation_id=..., new_message=FunctionResponse(id=interrupt_id, name="adk_request_input", response=decision))` *(Cleanly routes `route="approve"` vs. `route="decline"` / `"rewind_step2"`.)*
   - **LangGraph**: `lg_graph.ainvoke(Command(resume=decision), config={"configurable": {"thread_id": thread_id}})` *(Cleanly routes Decline via conditional edge or `Command(goto=...)`, and keeps checkpoints reopenable even after ending.)*

See [`ADK_WORKFLOW_GUIDE.md`](./ADK_WORKFLOW_GUIDE.md) for the full sequence diagram and implementation details.

