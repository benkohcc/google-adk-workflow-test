# How Google ADK Workflows, Shared Context, Parallel Agents, and Multi-Gate HITL Work

This guide explains the architecture behind this proof-of-concept and how you can adapt **Google ADK (Agent Development Kit)** workflow orchestration, parallel execution, shared context, multiple human-in-the-loop (HITL) gates, and step rewinding to your own projects.

---

## 1. The Core Mental Model

In Google ADK, an agentic application is built from four cleanly separated layers:

| Layer | Class in Our POC | Responsibility |
| :--- | :--- | :--- |
| **Sub-Agents** | `LlmAgent`, `BaseAgent` | Perform work (call Gemini, run deterministic Python logic, or pause for human input). |
| **Workflow Orchestrators** | `SequentialAgent`, `ParallelAgent` | Control *execution order* and *concurrency* deterministically without relying on an LLM to route steps. |
| **Resumable App** | `App(..., resumability_config=ResumabilityConfig(is_resumable=True))` | Records execution checkpoints so a multi-step workflow can pause mid-run and resume later. |
| **Runtime & Storage** | `Runner` + `InMemorySessionService` | Executes the workflow, streams `Event`s, and stores conversation history + shared `session.state`. |

A key insight in ADK: **Workflow agents (`SequentialAgent`, `ParallelAgent`, `LoopAgent`) do not call an LLM to orchestrate.** They are deterministic state machines that coordinate sub-agents—making multi-step, parallel, and human-gated pipelines predictable, debuggable, and cost-efficient.

---

## 2. How Shared Context Works (`session.state`)

Every run belongs to a **Session** (`session_id`) holding:
1. **`session.events`** — The append-only log of all user messages, LLM outputs, tool calls/responses, parallel branch events, and workflow checkpoints.
2. **`session.state`** — A shared key-value dictionary (`dict[str, Any]`) accessible to **every sub-agent in the workflow** (including parallel branches).

### Three Ways Context Moves Between Agents and Humans

In [agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py):

1. **Agent → State via `output_key`** (Steps 1 & 3):
   - `writer_agent` sets `output_key="draft_document"`.
   - Each parallel webpage agent sets its own distinct key (`output_key="webpage_html_en"`, `webpage_html_fr`, `webpage_html_es`) so parallel branches never collide when writing to `session.state`.
2. **Human / Deterministic Python → State via `EventActions(state_delta=...)`** (Gates 1 & 2):
   - `HumanReviewGateAgent` writes `final_document`, `human_edited`, and `review_status` verbatim into `session.state`.
   - `FinalApprovalGateAgent` writes `final_approval_status`, `approved_languages`, and `final_approval_note`.
3. **State → Downstream Agents via `{key}` Template Injection** (Step 3):
   - All 3 parallel webpage agents reference `{final_document}` in their instruction templates. ADK injects the exact human-approved/edited text into all 3 prompts before running them concurrently.

### State Snapshot Across the 4-Step Lifecycle

| Stage | `draft_document` | `final_document` | `webpage_html_{en,fr,es}` | `final_approval_status` |
| :--- | :--- | :--- | :--- | :--- |
| After Step 1 (`writer_agent`) | Essay text | *(unset)* | *(unset)* | *(unset)* |
| Paused at Gate 1 (`human_review_agent`) | Essay text | *(unset)* | *(unset)* | *(unset)* |
| After Gate 1 resume + Step 3 (`ParallelAgent`) | Essay text | Verbatim human text | All 3 HTML5 pages | `"awaiting_final_approval"` |
| After Gate 2 resume (`final_approval_agent`) | Essay text | Verbatim human text | All 3 HTML5 pages | `"approved"` |
| After Rewind to Step 2 | Essay text | `None` *(cleared)* | `None` *(cleared)* | `None` *(cleared)* |

---

## 3. How Multi-Gate Pause/Resume & Parallel Fan-Out Work Together

```mermaid
sequenceDiagram
    participant UI as Browser UI
    participant API as FastAPI (server.py)
    participant Runner as ADK Runner (Sequential + Parallel)
    participant State as ADK Session (session.state)

    UI->>API: POST /api/workflow/start { topic }
    API->>Runner: run_async(session_id, topic)
    Runner->>Runner: Step 1: writer_agent calls Gemini
    Runner->>State: Save draft_document
    Runner->>Runner: Step 2 (Gate 1): emit long_running_tool_ids (human_review_gate)
    Note over Runner: SequentialAgent PAUSES (Step 3 skipped!)
    Runner-->>UI: { session_id, invocation_id, draft_document }

    UI->>API: POST /api/workflow/resume { final_document, edited }
    API->>Runner: run_async(invocation_id, FunctionResponse(human_review_gate))
    Runner->>State: Save final_document verbatim
    par Step 3: ParallelAgent (3 concurrent branches)
        Runner->>Runner: webpage_agent_en reads {final_document}
        Runner->>Runner: webpage_agent_fr reads {final_document}
        Runner->>Runner: webpage_agent_es reads {final_document}
    end
    Runner->>State: Save webpage_html_en, webpage_html_fr, webpage_html_es
    Runner->>Runner: Step 4 (Gate 2): emit long_running_tool_ids (final_html_approval_gate)
    Note over Runner: SequentialAgent PAUSES a 2nd time!
    Runner-->>UI: { pages: {en, fr, es}, status: "awaiting_final_approval" }

    UI->>API: POST /api/workflow/approve-final { approved: true }
    API->>Runner: run_async(invocation_id, FunctionResponse(final_html_approval_gate))
    Note over Runner: Steps 1–3 are NOT re-run!
    Runner->>State: Save final_approval_status = "approved"
    Runner-->>UI: { status: "completed", approved_languages: ["en","fr","es"] }
```

### Why Multiple Gates Work Cleanly on the Same `invocation_id`
1. Each gate uses a **distinct tool name** (`human_review_gate` vs `final_html_approval_gate`) and unique `call_id`.
2. When Gate 1 resumes, `ctx.user_content` contains the `FunctionResponse` for `human_review_gate`. After `ParallelAgent` finishes all 3 language branches, `FinalApprovalGateAgent` checks specifically for `final_html_approval_gate`, sees none yet, and pauses cleanly.
3. When Gate 2 resumes with `FunctionResponse(name="final_html_approval_gate")`, `SequentialAgent` reloads its checkpoint at `final_approval_agent`—skipping `writer_agent`, `human_review_agent`, and all 3 parallel agents—and completes the workflow.

---

## 4. How Step Rewind & State Overwriting Work

In Google ADK, a paused `invocation_id` only moves **forward** through its saved `SequentialAgentState` checkpoints (unlike graph engines with built-in checkpoint time-travel). To let a user go back to an earlier step, overwrite downstream data, and progress through all later phases again—while keeping the same `session_id` and audit trail—this POC uses a three-part pattern:

1. **Composable Sub-Pipelines (`create_workflow_app(start_step=1|2|3)`)**:
   - `runners[1]` → `[writer_agent, human_review_agent, multilingual_webpage_agents, final_approval_agent]`
   - `runners[2]` → `[human_review_agent, multilingual_webpage_agents, final_approval_agent]`
   - `runners[3]` → `[multilingual_webpage_agents, final_approval_agent]`
   All three `Runner`s share the exact same `APP_NAME` and `session_service` (each builds its own sub-agent instances because ADK enforces a single `parent_agent` per agent instance).

2. **Clearing Downstream State via `state_delta` on the Same `session_id`**:
   When `POST /api/workflow/rewind` is called with `target_step`, `server.py` starts a **new `invocation_id`** on the **existing `session_id`** using `runners[target_step]` and passes a `state_delta` that resets every downstream key to `None`:

   ```python
   # Example: Rewinding to Step 2 (Human Gate 1)
   # Carry forward the user's last submitted document so their edits aren't lost.
   prepopulated_doc = prior_state.get("final_document") or prior_state.get("draft_document")
   clear_delta = {
       "draft_document": prepopulated_doc,
       "final_document": None,
       "human_edited": False,
       "review_status": "awaiting_human",
       "webpage_html_en": None,
       "webpage_html_fr": None,
       "webpage_html_es": None,
       "final_approval_status": None,
       "final_approval_note": None,
       "approved_languages": [],
   }
   async for event in runners[2].run_async(
       user_id=user_id,
       session_id=session_id,
       new_message=rewind_msg,
       state_delta=clear_delta,
   ):
       ...  # Pauses immediately at Gate 1 with a fresh invocation_id and call_id
   ```

3. **Routing Subsequent Resumes to the Active Runner (`runner_step`)**:
   `workflow_runs[session_id]` records `runner_step = target_step` alongside the new `invocation_id` and `call_id`. When the user progresses forward again (`/api/workflow/resume` and `/api/workflow/approve-final`), `server.py` resumes with `runners[runner_step]`, ensuring all downstream steps re-run, overwrite `session.state` and `output/` files, and require Gate 2 approval again.

| Rewind Target | Preserved State | Cleared & Overwritten State | Mandatory Re-Run Path |
| :--- | :--- | :--- | :--- |
| **Step 1** | `session_id`, prior topic | `draft_document`, `final_document`, `webpage_html_{en,fr,es}`, `final_approval_*` | Steps 1 → 2 → 3 → 4 |
| **Step 2** | `session_id`, last submitted `final_document` (pre-populated in Gate 1) | `webpage_html_{en,fr,es}`, `final_approval_*` | Steps 2 → 3 → 4 |
| **Step 3** | `session_id`, `draft_document`, `final_document` | `webpage_html_{en,fr,es}`, `output/` HTML files, `final_approval_*` | Steps 3 → 4 |

> **Alternative ADK Pattern (1 `invocation_id` per step):** Google ADK 2.x also provides `Runner.rewind_async(rewind_before_invocation_id=...)`, which automatically computes the inverse `state_delta` to roll back an entire invocation. If your application backend owns the outer step-to-step orchestration and runs each phase as its own `invocation_id` on the same `session_id`, `rewind_async` works natively between steps without custom `start_step` runners.

---

## 5. Comparing All 3 Engines Side-by-Side (ADK v1 vs. ADK 2.x Workflow vs. LangGraph)

This project implements the exact same 4-step parallel + 2-gate HITL workflow across **three engines** selectable via the top-right UI toggle:
1. **ADK v1** ([agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py)) — `SequentialAgent` + `ParallelAgent` + custom `BaseAgent` gates.
2. **ADK 2.x Workflow** ([agent/adk2_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/adk2_workflow.py)) — `google.adk.workflow.Workflow` + `Edge(..., route=...)` + `JoinNode` + `RequestInput`.
3. **LangGraph** ([agent/langgraph_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/langgraph_workflow.py)) — `StateGraph` + `WorkflowState(TypedDict)` + `interrupt()` + `MemorySaver`.

### A. Why ADK 2.x `Workflow` Is a Major Upgrade Over ADK v1
In `google-adk 2.16+`, `SequentialAgent` and `ParallelAgent` are deprecated in favor of `google.adk.workflow.Workflow`, which brings graph-based orchestration directly into ADK's full agent harness:
- **Native HITL via `RequestInput`**: `@node(rerun_on_resume=True)` functions simply return `RequestInput(interrupt_id=...)` to pause and read `ctx.resume_inputs[interrupt_id]` on resume.
- **Native in-graph rewind routes**: Gate 2 emits `EventActions(route="rewind_step2")` or `route="rerun_step3"`, routing directly back to earlier nodes on **one single `invocation_id`**—no `start_step` sub-pipelines or manual `clear_delta` lists needed!
- **Loop-aware `JoinNode`**: When Gate 2 routes back to Step 2 or Step 3, `JoinNode` automatically waits for all 3 parallel language agents to run again before re-entering Gate 2.
- **Keeps the full ADK harness**: Unified `adk web` / `adk eval`, callbacks/guardrails, `ArtifactService`, `CredentialService`, per-node `RetryConfig`/`timeout`, MCP/A2A, and Vertex AI deployment.

### B. Session State & Rewind Across All Three Engines

| Aspect | ADK v1 (`SequentialAgent`) | ADK 2.x (`Workflow`) | LangGraph (`StateGraph`) |
| :--- | :--- | :--- | :--- |
| **State Shape** | Untyped `session.state` dict | `ctx.state` dict + optional `state_schema` | Typed `WorkflowState(TypedDict)` / Pydantic |
| **How Rewind Works** | Application-layer: 3 sliced `start_step` runners + manual `clear_delta` | **Native in-graph back-edges** (`route="rewind_step2"` / `"rerun_step3"`) on 1 `invocation_id` | **Native Git-like checkpoint tree**: `aget_state_history()` + `aupdate_state()` forks from any past `checkpoint_id` |
| **Post-Completion Rewind** | Application-layer: new invocation + `start_step` runner + `clear_delta` | Application-layer: invocation terminates on completion (requires a new invocation + manual routing/state seeding); native back-edges work while paused at a gate | **Supported natively** via historical `checkpoint_id` (both v1 and v2 branches remain addressable) |
| **Best Fit** | Legacy ADK 1.x apps | New Google ADK / Gemini / GCP projects wanting one unified agent harness + graph control flow | Workflow-heavy, multi-vendor LLM platforms needing arbitrary checkpoint time-travel & branching |

```python
# LangGraph native time-travel to Step 2 (fork from historical checkpoint_id)
history = [s async for s in graph.aget_state_history(base_config)]
step2_snap = next(s for s in history if tuple(s.next or ()) == ("human_review_agent",))
forked_config = await graph.aupdate_state(step2_snap.config, {"draft_document": prepopulated})
await graph.ainvoke(None, config=forked_config)
```

---

## 6. Choosing a Human Gate Pattern in Your Own Projects

| Approach | How It Works | Best For |
| :--- | :--- | :--- |
| **Custom `BaseAgent` Gate (used in this POC)** | Deterministic Python class emits `long_running_tool_ids` on entry and writes `state_delta` on resume. | **Mandatory gates** (editors, multi-step sign-offs, compliance approvals) needing zero extra LLM calls and verbatim human input. |
| **`LlmAgent` + `LongRunningFunctionTool`** | An LLM decides *whether* to call a tool wrapped in `LongRunningFunctionTool` (e.g., `if amount > $500`). | **Conditional / dynamic gates** where the agent uses judgment to decide when to involve a human. |

---

## 7. Production Implementation Strategy: Session Recovery & Email HITL Gateway

### A. Session & Mid-Flight Crash Recovery (ADK v1, ADK 2.x, LangGraph)

In this POC, `InMemorySessionService` (ADK v1 & ADK 2.x), `MemorySaver` (LangGraph), and `workflow_runs` live in Python RAM, so a server crash loses active runs. To make all three engines crash-resilient:

| Recovery Layer | ADK v1 (`SequentialAgent`) | ADK 2.x (`Workflow`) | LangGraph (`StateGraph`) |
| :--- | :--- | :--- | :--- |
| **Swap Session / Checkpoint Store** | `DatabaseSessionService(db_url=...)` or `VertexAiSessionService` | `DatabaseSessionService(db_url=...)` or `VertexAiSessionService` | `PostgresSaver` / `SqliteSaver` |
| **Persist Run Pointer Table** | `session_id`, `invocation_id`, `call_id`, `tool_name`, `runner_step`, `status` | `session_id`, `invocation_id`, `interrupt_id`, `status` | `thread_id`, `checkpoint_id`, `status` |
| **Crash While Paused at Gate** | 100% resumable from DB checkpoint with zero re-work | 100% resumable from DB checkpoint with zero re-work | 100% resumable from DB checkpoint with zero re-work |
| **Crash Mid-Parallel Step** | `ParallelAgent` tracks `end_of_agents`; resume skips finished language branches | `Workflow` + `JoinNode` skips already-completed nodes on resume | Resumes from the last committed super-step checkpoint |
| **Auto-Recover Interrupted LLM Calls** | Startup sweep or worker queue (Cloud Tasks / Celery) finds DB rows in `status="running"` and resumes `invocation_id` | Same startup sweep / worker queue resuming `invocation_id` via `adk2_runner` | Same startup sweep / worker queue calling `graph.ainvoke(None, config)` |

---

### B. Email HITL Gateway (Quick Approve/Decline Links + Full Web Review)

About **90% of an Email HITL Gateway is identical** across ADK v1, ADK 2.x, and LangGraph:

```mermaid
sequenceDiagram
    participant WF as Workflow (ADK v1 / ADK 2.x / LangGraph)
    participant GW as HITL Gateway (FastAPI + DB)
    participant Mail as Email Provider (Resend / SES / Gmail)
    participant User as Reviewer

    WF->>GW: Pauses at Gate
    GW->>GW: Store SHA-256(token) + resume IDs in hitl_approvals
    GW->>Mail: Send email: Approve | Decline | Review & Edit
    Mail-->>User: Email arrives

    alt Quick Approve / Decline link in email
        User->>GW: GET /hitl/{token}?intent=approve
        Note over GW: Never mutate on GET (defeats email link scanners)
        GW-->>User: Lightweight 1-click confirmation card
        User->>GW: POST /hitl/{token}/decision { decision: "approve" }
    else Full Review & Edit web page
        User->>GW: GET /hitl/{token}
        GW-->>User: Full editor / HTML preview UI loaded from durable store
        User->>GW: POST /hitl/{token}/decision { decision, final_document, note }
    end

    GW->>GW: Atomic SQL lock: status 'pending' → 'processing'
    GW-->>User: Instant 200 OK ("Decision recorded")
    GW->>WF: Background worker resumes workflow
```

#### Shared Gateway Steps
1. **`hitl_approvals` table**: Store `token_hash` (SHA-256 of `secrets.token_urlsafe(32)`), `engine`, engine resume IDs, `assignee_email`, `expires_at`, `status` (`pending` | `processing` | `approved` | `declined` | `expired`), and `decision_payload`.
2. **Safe `GET /hitl/{token}`**: Never resume a workflow on `GET` (enterprise security scanners pre-fetch links). If `?intent=approve|decline` is present, show a 1-click confirmation button; otherwise load the paused content from durable storage and show the full editor/preview UI.
3. **Atomic, Async `POST /hitl/{token}/decision`**:
   - Atomically lock: `UPDATE hitl_approvals SET status='processing', decision_payload=$2 WHERE token_hash=$1 AND status='pending' AND expires_at > NOW() RETURNING *`.
   - Return `200 OK` immediately and enqueue a background worker to run the engine resume (avoiding HTTP timeouts while downstream LLM agents execute).
   - For high-sensitivity approvals, require SSO login on `/hitl/{token}` and verify `current_user.email == row.assignee_email`.

#### Engine-Specific Resume & "Decline" Handling Inside the Worker

| Engine | Worker Resume Call | Handling "Decline" |
| :--- | :--- | :--- |
| **ADK v1** | `runners[row.runner_step].run_async(user_id=..., session_id=row.session_id, invocation_id=row.invocation_id, new_message=FunctionResponse(id=row.call_id, name=row.tool_name, response=decision))` | `SequentialAgent` lacks native conditional branching—set `EventActions(escalate=True)` or a `declined=True` flag checked by downstream steps. |
| **ADK 2.x** | `adk2_runner.run_async(user_id=..., session_id=row.session_id, invocation_id=row.invocation_id, new_message=FunctionResponse(id=row.interrupt_id, name="adk_request_input", response=decision))` | Native routing: Gate emits `EventActions(route="decline")` to terminate cleanly or loop back to `writer_agent` with `{decline_reason}` to email a `v2` draft. |
| **LangGraph** | `lg_graph.ainvoke(Command(resume=decision), config={"configurable": {"thread_id": row.session_id}})` | Native conditional edge (or `Command(goto="writer_agent")`) routes Decline anywhere, and historical `checkpoint_id`s remain reopenable even after ending. |

---

### C. Other Production Extensions
- **Declarative Config**: Compile a YAML/JSON list of typed steps (`llm`, `human_gate`, `parallel`, `loop`) into ADK 2.x `Workflow` or LangGraph `StateGraph` at runtime.
- **External Work Queues (e.g., Asana)**: Keep ADK / LangGraph + Postgres as the execution & state engine, and sync paused gates to Asana tasks for team visibility, assignment, and SLA reminders.

---

## 8. Quick Code Map

- [agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py) — **ADK v1** implementation (`SequentialAgent`, `ParallelAgent` EN/FR/ES, `HumanReviewGateAgent`, `FinalApprovalGateAgent`, `create_workflow_app(start_step=...)`).
- [agent/adk2_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/adk2_workflow.py) — **ADK 2.x** graph-based `Workflow` implementation (`Workflow`, `Edge(..., route=...)`, `JoinNode`, `RequestInput`, native rewind routes).
- [agent/langgraph_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/langgraph_workflow.py) — **LangGraph** implementation (`StateGraph`, `WorkflowState`, `interrupt()`, `MemorySaver`, and checkpoint history trace).
- [agent/chat_editor.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/chat_editor.py) — Standalone Google ADK `LlmAgent` wrappers (`run_draft_editor_chat`, `run_html_editor_chat`) equipped with `google_search` grounding (and ready for custom Python tools or `McpToolset`) powering the decoupled Gate 1 & Gate 2 conversational revision panels across all 3 engines.
- [server.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/server.py) — 3-engine FastAPI backend (`/start`, `/resume`, `/approve-final`, `/rewind`, `/chat-edit`), versioned artifact store (`output/artifacts/`, `/api/artifacts/{session_id}`), persistent JSONL audit log (`output/workflow_audit.jsonl`), and real-time SSE stream (`/api/audit-log/stream`).
- [static/index.html](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/static/index.html) — 3-engine toggle (`ADK v1` | `ADK 2.x Workflow` | `LangGraph`), clickable 4-step stepper with 3 stacked parallel boxes, manual editor + conversational AI Editor at Gate 1, EN/FR/ES preview + conversational AI Web Designer at Gate 2, tabbed full-height right sidebar (**Activity Log** + versioned **Artifacts**), and Event/Route/Checkpoint Inspector.
- [test_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/test_workflow.py) — Offline smoke tests covering all 3 engines (parallel execution, two HITL gates, and rewind/time-travel).
