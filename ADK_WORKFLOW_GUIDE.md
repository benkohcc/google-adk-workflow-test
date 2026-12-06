# How Google ADK Workflows, Shared Context, and Human-in-the-Loop Work

This guide explains the architecture behind this proof-of-concept and how you can adapt **Google ADK (Agent Development Kit)** workflow orchestration, shared context, and human-in-the-loop (HITL) gates to your own projects.

---

## 1. The Core Mental Model

In Google ADK, an agentic application is built from four cleanly separated layers:

| Layer | Class in Our POC | Responsibility |
| :--- | :--- | :--- |
| **Sub-Agents** | `LlmAgent`, `BaseAgent` | Do the actual work (call an LLM, run deterministic Python logic, or pause for a human). |
| **Workflow Orchestrator** | `SequentialAgent` | Controls *execution order* deterministically without relying on an LLM to decide what runs next. |
| **Resumable App** | `App(..., resumability_config=ResumabilityConfig(is_resumable=True))` | Enables execution checkpoints so a multi-step workflow can pause mid-run and resume later. |
| **Runtime & Storage** | `Runner` + `InMemorySessionService` | Executes the workflow, streams `Event`s, and stores conversation history + shared `session.state`. |

A key insight in ADK: **Workflow agents (`SequentialAgent`, `ParallelAgent`, `LoopAgent`) do not call an LLM to orchestrate.** They are deterministic state machines that coordinate sub-agents, making multi-step pipelines predictable, debuggable, and cheaper than prompt-based routing.

---

## 2. How Shared Context Works (`session.state`)

In ADK, every run belongs to a **Session** (`session_id`). A session holds two things:
1. **`session.events`** — The append-only log of everything that happened (user messages, LLM replies, tool calls, tool responses, and workflow checkpoints).
2. **`session.state`** — A shared key-value dictionary (`dict[str, Any]`) accessible to **every sub-agent in the workflow**.

### Three Ways Context Moves Between Agents and Humans

In this POC ([agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py)), you can see all three primary ADK context-passing mechanisms in action:

1. **Agent writes to state via `output_key`** (Step 1 → State):
   ```python
   writer = LlmAgent(
       name="writer_agent",
       ...,
       output_key="draft_document",
   )
   ```
   When `writer_agent` finishes, ADK automatically stores its final text response in `session.state["draft_document"]`.

2. **Deterministic Python / Human writes to state via `EventActions(state_delta=...)`** (Step 2 → State):
   ```python
   yield Event(
       ...,
       actions=EventActions(
           state_delta={
               "final_document": final_document,
               "human_edited": edited,
               "review_status": review_status,
           }
       ),
   )
   ```
   ADK applies `state_delta` atomically to `session.state`. Because this happens in Python (not through an LLM), the human's edited text is stored **verbatim**—zero risk of an LLM accidentally rephrasing or dropping edits.

3. **Downstream Agent reads state via `{key}` template injection** (State → Step 3):
   ```python
   webpage_builder = LlmAgent(
       name="webpage_agent",
       instruction=(
           "...Convert the following approved document into HTML...\n\n"
           "APPROVED DOCUMENT:\n"
           "{final_document}"
       ),
       output_key="webpage_html",
   )
   ```
   Before calling Gemini for Step 3, ADK automatically substitutes `{final_document}` with the current value of `session.state["final_document"]`.

### State Snapshot Across the Lifecycle

| Moment in Workflow | `draft_document` | `review_status` | `final_document` | `human_edited` | `webpage_html` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| After Step 1 (`writer_agent`) | Essay text | *(unset)* | *(unset)* | *(unset)* | *(unset)* |
| Paused at Step 2 (`human_review_agent`) | Essay text | `"awaiting_human"` | *(unset)* | *(unset)* | *(unset)* |
| Resumed after Approve / Edit → Done | Essay text | `"approved"` or `"edited"` | Verbatim approved/edited text | `False` or `True` | *(unset)* |
| After Step 3 (`webpage_agent`) | Essay text | `"approved"` or `"edited"` | Verbatim approved/edited text | `False` or `True` | Full HTML5 page |

---

## 3. How Pause & Resume (Human-in-the-Loop) Works Under the Hood

Without resumability, a `SequentialAgent` would run `writer_agent`, `human_review_agent`, and `webpage_agent` all in one uninterrupted pass. Here is how ADK pauses mid-workflow and resumes cleanly:

```mermaid
sequenceDiagram
    participant UI as Browser UI
    participant API as FastAPI (server.py)
    participant Runner as ADK Runner + SequentialAgent
    participant State as ADK Session (session.state)

    UI->>API: POST /api/workflow/start { topic }
    API->>Runner: run_async(session_id, new_message=topic)
    Runner->>Runner: Step 1: writer_agent calls Gemini
    Runner->>State: Save draft_document
    Runner->>Runner: Checkpoint: current_sub_agent = human_review_agent
    Runner->>Runner: Step 2: emit Event(long_running_tool_ids={call_id})
    Note over Runner: ctx.should_pause_invocation(event) == True<br/>SequentialAgent returns early (Step 3 skipped!)
    Runner-->>API: Yields events + invocation_id + call_id
    API-->>UI: { session_id, invocation_id, draft_document }

    Note over UI: Human reads draft.<br/>Clicks Approve OR Edit → Done.

    UI->>API: POST /api/workflow/resume { session_id, final_document, edited }
    API->>Runner: run_async(session_id, invocation_id, FunctionResponse(call_id))
    Runner->>State: Load checkpoint (current_sub_agent = human_review_agent)
    Note over Runner: Step 1 is NOT re-run!
    Runner->>Runner: Step 2 finishes & emits state_delta(final_document)
    Runner->>State: Save final_document, human_edited, review_status
    Runner->>Runner: Step 3: webpage_agent reads {final_document} & calls Gemini
    Runner->>State: Save webpage_html
    Runner-->>API: Yields completion events
    API-->>UI: { webpage_html, output_url, state, events }
```

### The Four Pieces That Make Pause & Resume Work

1. **`ResumabilityConfig(is_resumable=True)` on `App`**:
   Tells `SequentialAgent` to write checkpoint events (recording which `current_sub_agent` is running) into the session.
2. **Interrupt Event (`long_running_tool_ids`)**:
   In `HumanReviewGateAgent._run_async_impl()`, emitting an `Event` containing a `FunctionCall` whose `id` is listed in `long_running_tool_ids` tells ADK's `SequentialAgent` (`ctx.should_pause_invocation(event)`) to **halt immediately** without advancing to `webpage_agent`.
3. **Capturing `invocation_id` and `call_id`**:
   Your application backend ([server.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/server.py)) saves the paused `invocation_id` and `call_id` alongside the `session_id`.
4. **Resuming with `FunctionResponse` + `invocation_id`**:
   When the human clicks **Approve** or **Done**, `server.py` calls `runner.run_async(..., invocation_id=paused_invocation_id, new_message=...)` passing a `FunctionResponse` matching `call_id`. ADK reloads the checkpoint, skips `writer_agent`, finishes `human_review_agent`, and automatically advances to `webpage_agent`.

---

## 4. Two Ways to Build a Human Gate in ADK

When building your own projects, you have two main options for implementing a HITL step:

| Approach | How It Works | Best For |
| :--- | :--- | :--- |
| **Custom `BaseAgent` (used in this POC)** | Deterministic Python class emits the `long_running_tool_ids` `FunctionCall` on entry and writes `state_delta` on resume. | **Mandatory gates** (approvals, form inputs, document editors) where you want 100% reliability, zero extra LLM latency/cost, and verbatim human input. |
| **`LlmAgent` + `LongRunningFunctionTool`** | An LLM decides *whether* to call a tool wrapped in `LongRunningFunctionTool` (e.g., `if amount > $500: request_approval()`). | **Conditional / dynamic gates** where the agent uses judgment to decide when a human needs to step in. |

---

## 5. Adapting This Pattern to Other Projects

Here are common real-world extensions you can build using the exact same foundation:

### A. Reject & Revise Loops (`LoopAgent`)
Instead of only Approve / Edit, let the human click **Request Revisions** with feedback notes:
- Store `review_status = "needs_revision"` and `human_feedback = "..."` in `session.state`.
- Wrap `[writer_agent, human_review_agent]` inside a **`LoopAgent(max_iterations=5)`**.
- Have `writer_agent` check `{human_feedback}` when revising, and have `human_review_agent` set `EventActions(escalate=True)` when the human approves to exit the loop and proceed to Step 3.

### B. Multiple Sequential Gates
Because `SequentialAgent` tracks `current_sub_agent` by checkpoint, you can place **multiple** `HumanReviewGateAgent` instances in the same pipeline:
```text
ResearchAgent → HumanGate("Approve Outline") → DraftAgent → HumanGate("Edit Copy") → PublishAgent
```
Each gate pauses with its own `call_id`, and your UI can render a different review component depending on which gate paused.

### C. Parallel Sub-Agents Before a Human Gate (`ParallelAgent`)
Use a **`ParallelAgent`** to run independent agents concurrently (e.g., `FactCheckAgent`, `SeoAgent`, `ToneAgent`), each writing to its own `output_key` in `session.state`, and then display all three outputs side-by-side at a single Human Review Gate.

### D. Persisting Workflows Across Server Restarts (Production)
This POC uses `InMemorySessionService`, which clears paused workflows if the server restarts. For production (where a human might approve hours or days later):
- Swap `InMemorySessionService()` for **`DatabaseSessionService`** (SQLite / PostgreSQL) or **Vertex AI Session Service**.
- Store the paused `(session_id, invocation_id, call_id)` in your app database (e.g., an "Approvals Inbox" table) and send an email/Slack link to the reviewer.
- Your `agent/workflow.py` code doesn't need to change at all—only the session service passed to `Runner`.

### E. Note on ADK 2.x `Workflow` API
You may notice a deprecation notice in `google-adk 2.16+` mentioning that `SequentialAgent` is gradually being succeeded by ADK 2.x's newer `Workflow` API. The core concepts you learned here—**shared `session.state`**, **`output_key` / `{state}` templating**, **resumable `invocation_id` checkpoints**, and **interrupt/resume via `long_running_tool_ids`**—carry directly forward across ADK workflows.

---

## 6. Quick Code Map of This POC

- [agent/workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/agent/workflow.py) — `writer_agent`, `HumanReviewGateAgent`, `webpage_agent`, `SequentialAgent`, and `App(resumability_config=...)`.
- [server.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/server.py) — `Runner`, `InMemorySessionService`, `/api/workflow/start` (pause), and `/api/workflow/resume` (resume `invocation_id`).
- [static/index.html](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/static/index.html) — Frontend stepper, document editor, webpage preview, and live ADK Event/State Inspector.
- [test_workflow.py](file:///Users/benjaminkoh/Documents/Antigravity%20Projects/Google%20ADK%20Workflow%20Test/test_workflow.py) — Offline unit test demonstrating how to test ADK pause/resume logic deterministically without hitting live LLM APIs.
