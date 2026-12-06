# Workflow Orchestration POC — Evaluation & Comparison Summary

> **Purpose:** Self-contained summary of the tests, architectural experiments, and framework comparisons conducted in this repository so you can reproduce the analysis or pick up the evaluation in another session without losing context.

---

## 1. What Was Built & Tested

We implemented the **exact same 4-step, multi-gate, parallel Human-in-the-Loop (HITL) workflow** across **three orchestration engines** behind a single FastAPI backend ([server.py](./server.py)) and single-page web UI ([static/index.html](./static/index.html)) with a live engine toggle:

1. **Step 1 — Writer Sub-Agent (`writer_agent`)**: Drafts a ~200-word essay on any user-provided topic (default: *Roger Federer*).
2. **Step 2 — Human Gate 1 (`human_review_agent`)**: Pauses the workflow so a human can:
   - **Approve** as-is,
   - **Manually edit** the plain text,
   - **Converse with an AI Editor Agent** (`agent/chat_editor.py`, ADK `LlmAgent` with `google_search`), or
   - **Rewind to Step 1** to redraft.
3. **Step 3 — 3 Parallel Webpage Agents (`webpage_agent_en`, `webpage_agent_fr`, `webpage_agent_es`)**: Concurrently convert the verbatim approved/edited text into standalone HTML5 pages in **English**, **French**, and **Spanish**.
4. **Step 4 — Human Gate 2 (`final_approval_agent`)**: Pauses a second time after all 3 parallel agents finish so a human can:
   - Preview all 3 language HTML pages live in an `<iframe>` or inspect raw HTML,
   - **Converse with an AI Web Designer Agent** (`agent/chat_editor.py`, ADK `LlmAgent` with `google_search`) to refine either the current language tab or all 3 languages in parallel,
   - **Rewind to Step 2** (pre-populating the user's last submitted text) or **Re-run Step 3** (overwriting all 3 HTML pages), or
   - **Approve All 3 HTML Artifacts** to complete the workflow.

### Supporting POC Features Tested
- **Real-Time Running Activity Log (SSE)**: Streamed via `GET /api/audit-log/stream` and persisted to `output/workflow_audit.jsonl`, logging **Step**, **Actor**, **Content** (expandable text or direct HTML links), and **Timestamp** immediately on every step transition (with separate entries for each parallel language agent).
- **Versioned Artifacts Panel**: Immutable versioned files (`output/artifacts/<session_id>/<name>_v<N>.<ext>`) displayed as single non-duplicated rows (`draft_essay.txt`, `approved_document.txt`, `webpage_{en,fr,es}.html`) with version pulldowns (`v2 (latest)`, `v1`), default-to-latest opening, and latest update timestamps.

---

## 2. Engines Evaluated & Code Map

| Engine | Module | Core Primitives Used | Runtime Version Tested |
| :--- | :--- | :--- | :--- |
| **Google ADK 1.x** | [`agent/workflow.py`](./agent/workflow.py) | `SequentialAgent`, `ParallelAgent`, custom `BaseAgent` gates, `ResumabilityConfig(is_resumable=True)`, `long_running_tool_ids`, `EventActions(state_delta=...)` | `google-adk==2.16.0` |
| **Google ADK 2.x** | [`agent/adk2_workflow.py`](./agent/adk2_workflow.py) | `google.adk.workflow.Workflow`, `START`, `Edge(..., route=...)`, `JoinNode`, `@node(rerun_on_resume=True)`, `RequestInput`, `ctx.resume_inputs` | `google-adk==2.16.0` |
| **LangGraph** | [`agent/langgraph_workflow.py`](./agent/langgraph_workflow.py) | `StateGraph`, `WorkflowState(TypedDict)`, `interrupt()`, `Command(resume=...)`, `MemorySaver`, `aget_state_history()`, `aupdate_state()` | `langgraph==1.2.25` |
| **Chat Editors (Side-Channel)** | [`agent/chat_editor.py`](./agent/chat_editor.py) | Standalone ADK `LlmAgent` wrappers (`run_draft_editor_chat`, `run_html_editor_chat`) with `google_search` grounding | `google-adk==2.16.0`, `gemini-3.5-flash-lite` |

---

## 3. Tests Executed & Verified

### A. Automated Offline Smoke Tests (`uv run python test_workflow.py`)
All 6 deterministic offline test suites passed without requiring live LLM calls:
1. **ADK 1.x Approve path**: Pauses at Gate 1 before parallel agents run → resumes `invocation_id` without re-running Step 1 → runs EN/FR/ES in parallel → pauses at Gate 2 → finalizes approval without re-running Steps 1–3.
2. **ADK 1.x Edit path**: Preserves human edits verbatim in `session.state["final_document"]` and propagates them to all 3 parallel HTML pages.
3. **ADK 1.x Rewind to Step 2**: Clears `webpage_html_{en,fr,es}` and `final_approval_status` via `state_delta`, re-pauses at Gate 1, overwrites all 3 HTML pages with new text, and requires Gate 2 re-approval.
4. **ADK 2.x Workflow + Native Rewind Loops**: Runs Steps 1 → 4, executes `route="rewind_step2"` (carrying forward last submitted text) and `route="rerun_step3"` (via loop-aware `JoinNode`) **all on ONE single `invocation_id`**, then finalizes approval.
5. **LangGraph 4-Step + Native Checkpoint Time-Travel**: Runs Steps 1 → 4 to `END`, then time-travels to the historical checkpoint before Step 2 (confirming downstream HTML keys are automatically absent), forks with `aupdate_state()`, overwrites all 3 pages, and time-travels to Step 3 without re-running `writer_agent`.
6. **FastAPI Server Import**: Verifies all 3 engines, routes, SSE stream, and artifact endpoints load cleanly.

### B. Live End-to-End UI Tests (`http://127.0.0.1:8000` with `gemini-3.5-flash-lite`)
- Verified topic drafting, Gate 1 manual editing, and Gate 1 conversational AI editing (*"Make the title shorter and punchier"* → updated draft + `draft_essay.txt` `v2` + immediate SSE log entry).
- Verified 3 parallel EN/FR/ES HTML generations and Gate 2 conversational AI web design (*"Make the header dark Wimbledon green with gold text"* → live `<iframe>` update + `webpage_en.html` `v2`).
- Verified Step 3 rewind incrementing `webpage_{en,fr,es}.html` to `v2` in the **Artifacts** tab while keeping `v1` accessible via the version pulldown.
- Confirmed ADK 2.x post-completion behavior: native in-graph rewind routes work while paused at Gate 2, whereas once Gate 2 completes, the `invocation_id` terminates (re-entering post-completion requires a new invocation + application-layer routing).

---

## 4. Head-to-Head Evaluation Matrix

*(ADK 1.x, ADK 2.x, and LangGraph were implemented and tested in this POC; Claude Agent SDK is included as a theoretical comparison for follow-up evaluation.)*

| Category | ADK 1.x (`SequentialAgent`) | ADK 2.x (`Workflow`) | LangGraph (`StateGraph`) | Claude Agent SDK *(Theoretical)* | Winner & Why |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Workflow Control Flow** *(branching, loops, parallel fan-in)* | Rigid tree; no conditional routing; deprecated in 2.16+ | Explicit graph (`Edge(..., route=...)`, cycles, loop-aware `JoinNode`) | Explicit graph (conditional edges, `Send()` dynamic fan-out, cycles) | No built-in workflow graph; prompt-driven subagents or app-layer Python + `asyncio.gather()` | **Tie: ADK 2.x & LangGraph** — both provide native deterministic graphs/loops/fan-in; LangGraph has a slight edge for mature dynamic fan-out (`Send()`). |
| **HITL Pause & Resume** | Verbose (`ResumabilityConfig` + custom `BaseAgent` + `long_running_tool_ids`) | Clean (`RequestInput(response_schema=...)`, `@node(rerun_on_resume=True)`, built-in `require_confirmation` & OAuth gates) | Cleanest Python API (1-line `interrupt()` + `Command(resume=...)`) | In-process `canUseTool` / `PreToolUse` hooks for live sessions; async pauses require stopping between `query()` turns & saving `session_id` | **Tie: ADK 2.x & LangGraph** — LangGraph has a terser Python API (only `thread_id` needed to resume); ADK 2.x adds typed `response_schema`, built-in confirmation/OAuth gates, and `adk web` rendering. |
| **Shared Context & State** | Untyped `session.state` dict; effortless `{key}` prompt templating | `ctx.state` + `output_key` + optional `state_schema` | Strongly typed `TypedDict`/Pydantic `State` + reducers | Transcript-first (JSONL session + filesystem files); structured state passing is app-managed | **Tie: ADK 2.x & LangGraph** — ADK 2.x wins on prompt templating; LangGraph wins on strict typing/reducers. *(Claude SDK excels on repo/file-heavy tasks.)* |
| **Mid-Run Rewind** *(paused at a gate)* | Application-layer: sliced `start_step` runners + manual `clear_delta` | **Native** in-graph back-edges (`route="rewind_step2"` / `"rerun_step3"`) on 1 `invocation_id` | **Native** checkpoint time-travel (`aget_state_history` + `aupdate_state`) | Session `resume` / `fork_session=True` for transcripts; no per-workflow-step state rollback | **Tie: ADK 2.x & LangGraph** — both eliminate manual `start_step` slicing and `clear_delta` maintenance while active. |
| **Post-Completion Rewind & Branching** | Application-layer (`start_step` + `clear_delta`) | Application-layer (`invocation_id` terminates; needs `entry_router` + `state_delta`) | **Native**: past `checkpoint_id`s stay addressable after `END`; Git-like branching | Session `fork_session=True` forks conversation history, but structured step/state replay is app-managed | **LangGraph** — only option supporting arbitrary post-completion step rewind & v1/v2 state branching out of the box. |
| **Email HITL & "Decline" Routing** | Clunky (no native Decline branch in `SequentialAgent`) | Clean (`route="decline"` ends or loops back to revise) | Cleanest (conditional edge / `Command(goto=...)`; only `thread_id` needed in DB) | App-layer routing between `query(resume=session_id)` turns | **LangGraph** — minimal DB state (`thread_id`), native Decline routing, and reopenable checkpoints. |
| **Session & Mid-Flight Crash Recovery** | Good (`DatabaseSessionService`; tracks per-branch `end_of_agents`) | Good (`DatabaseSessionService` + per-node `RetryConfig` & `timeout`) | Excellent (`PostgresSaver`; atomic per-super-step checkpoints) | Persisted JSONL session transcripts (`resume=session_id`); subprocess/CLI runtime requires careful multi-tenant container management | **Tie: ADK 2.x & LangGraph** — both persist structured checkpoints and skip completed work; ADK 2.x adds per-node retries/timeouts. |
| **Autonomous Reasoning & Agent Harness** | Full open-source ADK harness + Vertex AI | Full open-source ADK harness + per-node retries/timeouts + Vertex AI | Lean workflow engine only (pair with DIY code or paid LangSmith / LangGraph Platform) | Best-in-class autonomous Claude Code loop (Read/Write/Edit/Bash, context compaction, subagents, `PreToolUse` hooks, MCP) | **ADK 2.x** *(enterprise harness batteries: OAuth, artifacts, evals, Live audio/video, A2A)* / **Claude Agent SDK** *(deep autonomous coding/file reasoning)*. |
| **Multi-Model & Cloud Portability** | Gemini/GCP-first (others via LiteLLM) | Gemini/GCP-first (others via LiteLLM) | First-class across OpenAI, Anthropic, Gemini, Bedrock, local | Claude-only (Anthropic API, Bedrock, Vertex AI); bundled CLI/subprocess runtime | **LangGraph** — vendor-neutral across all major LLM providers with lightweight Python execution. |
| **Future-Proofness** | Deprecated in `google-adk 2.16+` | Active future of Google ADK *(cannot yet nest inside `LlmAgent.sub_agents`; works via `tools=[workflow]` or as root)* | Mature, battle-tested in production | Actively evolving Anthropic flagship agent SDK (best paired inside a workflow engine for structured business processes) | **LangGraph** *(workflow stability today)* / **ADK 2.x** *(on GCP)*. |

---

## 5. Key Architectural Findings

1. **ADK 1.x Rewind Does Not Scale**: Slicing `SequentialAgent`s via `start_step` + maintaining manual `clear_delta` dictionaries is application-layer code that breaks on branching workflows and risks stale-state bugs whenever new keys are added. *(Alternative: 1 `invocation_id` per step + `Runner.rewind_async`, which pushes outer orchestration to the app layer.)*
2. **ADK 2.x `Workflow` Closes Most of the Gap**: `google.adk.workflow.Workflow` + `JoinNode` + `Edge(..., route=...)` + `RequestInput` eliminates `start_step` hacks for **in-run** rewind/revision loops while preserving the full Google ADK harness. Only **post-completion** rewind still requires starting a new invocation + routing.
3. **LangGraph Is Still the Strongest Pure Workflow Engine**: Typed state, `interrupt()`, and Git-like immutable checkpoint trees (`checkpoint_id` + `parent_checkpoint_id`) make universal rewind/time-travel scale cleanly across arbitrary numbers of complex processes with zero per-process `clear_delta` maintenance.
4. **What "Agent Harness Batteries" Really Mean (and What LangSmith Covers)**:
   - **LangSmith + LangGraph Studio** fully replaces (and improves on) `adk web` and `adk eval`, at SaaS cost.
   - **Guardrails** (`before_model`/`before_tool` callbacks & `Runner` plugins) and **Versioned Artifacts** (`ArtifactService`) are nice governance/convenience hooks in ADK, though straightforward to build yourself in LangGraph (you still write/call the actual PII/policy check logic either way).
   - **Genuinely unique to ADK 2.x in OSS**: Gemini Live bidirectional audio/video, built-in end-user OAuth tool flows (`CredentialService`), native A2A protocol, free OSS observability/evals, and 1-command Vertex AI Agent Engine deployment.
5. **Parallel Branches Each Containing Loops**: Supported in both ADK 2.x `Workflow` and LangGraph—best implemented as **nested sub-workflows / compiled subgraphs** with isolated state keys per branch and explicit `max_iterations` guards.
6. **Email HITL Gateway & External Tools (e.g., Asana)**:
   - Keep **ADK 2.x / LangGraph + Postgres** as the execution & state engine; use **Asana** only as the human work queue/visibility layer if your team already lives there.
   - For Email HITL (both quick Approve/Decline links and full Review/Edit page): store `SHA-256(token)` + resume IDs in a `hitl_approvals` table, **never mutate on `GET`** (defeats enterprise email link scanners), lock atomically on `POST`, and resume the engine in a background worker.
7. **Side-Channel Conversational Editing vs. In-Graph**:
   - In this POC, Gate 1 & Gate 2 AI chat editing runs via standalone ADK `LlmAgent`s ([`agent/chat_editor.py`](./agent/chat_editor.py)) equipped with `google_search`, keeping chat fast and engine-agnostic. Moving it inside the workflow graph (`route="ai_revise"`) is preferable when you want every chat turn tracked inside `adk web` / LangSmith checkpoints.

---

## 6. How to Reproduce or Continue Analysis in Another Session

```bash
# 1. Install dependencies (Python 3.11+ with uv)
uv sync

# 2. Configure .env with GEMINI_API_KEY and GEMINI_MODEL=gemini-3.5-flash-lite
cp .env.example .env

# 3. Run offline automated verification across all 3 engines
uv run python test_workflow.py

# 4. Launch the interactive 3-engine web app (http://127.0.0.1:8000)
uv run uvicorn server:app --reload
```

### Suggested Next Experiments for Follow-Up Sessions
- **Add Claude Agent SDK (`claude-agent-sdk`) as a 4th Engine**: Wire `agent/claude_sdk_workflow.py` into the UI toggle and test:
  1. *Orchestration determinism*: Enforcing Step 1 → Gate 1 → 3 parallel EN/FR/ES pages → Gate 2 without skipping gates (comparing prompt-driven subagents vs. Python-driven `query()` + `asyncio.gather()`).
  2. *Async pause & crash survival*: Stopping at Gate 1, restarting `uvicorn`, and resuming via `query(resume=session_id)`.
  3. *Rewind & overwrite*: Measuring how much custom app glue is needed vs. LangGraph's `aget_state_history()` and ADK 2.x's `route="rewind_step2"`.
  4. *Heavy autonomous step quality*: Testing a complex multi-tool/multi-file task (and evaluating the hybrid combo of **LangGraph outer orchestrator + Claude Agent SDK inner autonomous node**).
- **Durable Crash Recovery Test**: Swap `InMemorySessionService` → `DatabaseSessionService("sqlite+aiosqlite:///./adk.db")` and `MemorySaver` → `SqliteSaver`, kill `uvicorn` mid-pause at Gate 1/2, restart, and verify seamless resume.
- **Parallel Looping Branches POC**: Implement two parallel sub-workflows (e.g., Marketing Copy loop + Legal Review loop) converging on a `JoinNode` / outer join in both ADK 2.x and LangGraph.
- **Email HITL Gateway Prototype**: Wire `hitl_approvals` + Resend/Mailpit + `/hitl/{token}?intent=approve|decline` to test asynchronous email approval end-to-end.
- **Declarative YAML Workflow Loader**: Compile a YAML workflow definition into ADK 2.x `Workflow` and LangGraph `StateGraph` at runtime to test multi-process configurability.
