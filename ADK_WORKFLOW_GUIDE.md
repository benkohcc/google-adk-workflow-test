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

---

## 5. Choosing a Human Gate Pattern in Your Own Projects

| Approach | How It Works | Best For |
| :--- | :--- | :--- |
| **Custom `BaseAgent` Gate (used in this POC)** | Deterministic Python class emits `long_running_tool_ids` on entry and writes `state_delta` on resume. | **Mandatory gates** (editors, multi-step sign-offs, compliance approvals) needing zero extra LLM calls and verbatim human input. |
| **`LlmAgent` + `LongRunningFunctionTool`** | An LLM decides *whether* to call a tool wrapped in `LongRunningFunctionTool` (e.g., `if amount > $500`). | **Conditional / dynamic gates** where the agent uses judgment to decide when to involve a human. |

---

## 6. Extending This Pattern to Production Projects

- **Durable Persistence**: Swap `InMemorySessionService()` in [server.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/server.py) for `DatabaseSessionService(db_url=...)` (SQLite/PostgreSQL) or `VertexAiSessionService` so paused workflows survive server restarts and async approvals hours or days later.
- **Email / Slack Approval Links**: When a gate pauses, store a single-use random `token` mapped to `(session_id, invocation_id, call_id)` in a database and email a link to `https://yourapp.com/review/<token>` (always require a `POST` button click on the page so email link scanners don't auto-approve).
- **Reject & Revise Loops (`LoopAgent`)**: Wrap `[writer_agent, human_review_agent]` in a `LoopAgent(max_iterations=5)` where rejecting writes `{human_feedback}` to state and approving sets `EventActions(escalate=True)`.
- **Declarative Config**: Compile a YAML/JSON list of typed steps (`llm`, `human_gate`, `parallel`, `loop`) into ADK agents at runtime so non-code changes can reorder steps or add new gates.
- **Note on ADK 2.x `Workflow` API**: In `google-adk 2.16+`, `SequentialAgent` and `ParallelAgent` log a deprecation notice in favor of ADK 2.x's newer `Workflow` API. The core concepts here—shared `session.state`, `output_key` / `{state}` templating, `invocation_id` checkpoints, and `long_running_tool_ids` interrupts—carry directly forward.

---

## 7. Quick Code Map

- [agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py) — `writer_agent`, `HumanReviewGateAgent`, `ParallelAgent` (EN/FR/ES), `FinalApprovalGateAgent`, and `create_workflow_app(start_step=...)`.
- [server.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/server.py) — `Runner`s, `InMemorySessionService`, `/start`, `/resume`, `/approve-final`, and `/rewind`.
- [static/index.html](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/static/index.html) — Clickable 4-step stepper, topic input, Gate 1 editor, EN/FR/ES tabbed preview, Gate 2 approval panel, and Event Inspector.
- [test_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/test_workflow.py) — Offline tests covering Gate 1, parallel EN/FR/ES execution, Gate 2, and Step 2 rewind overwriting.
