"""FastAPI server wrapping the Google ADK resumable SequentialAgent + ParallelAgent workflow."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from google import genai
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

# Load .env before creating the ADK workflow so GEMINI_API_KEY and GEMINI_MODEL are available.
load_dotenv()

from agent.adk2_workflow import (  # noqa: E402
    ADK2_APP_NAME,
    GATE1_INTERRUPT_ID,
    GATE2_INTERRUPT_ID,
    create_adk2_workflow,
)
from agent.langgraph_workflow import (  # noqa: E402
    Command,
    create_langgraph_workflow,
    get_langgraph_checkpoint_trace,
)
from agent.workflow import (  # noqa: E402
    APP_NAME,
    FINAL_APPROVAL_TOOL_NAME,
    HUMAN_GATE_TOOL_NAME,
    LANGUAGES,
    create_workflow_app,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)
AUDIT_LOG_PATH = OUTPUT_DIR / "workflow_audit.jsonl"


def _load_audit_log() -> list[dict[str, Any]]:
    if not AUDIT_LOG_PATH.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


audit_log: list[dict[str, Any]] = _load_audit_log()
audit_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

# Per-session versioned artifacts:
# artifacts_store[session_id][artifact_key] = {
#   "key": ..., "filename": ..., "media_type": ..., "latest_version": int,
#   "updated_at": iso_str, "versions": [{"version": int, "timestamp": iso_str, "url": str, "size": int, "actor": str}, ...]
# }
artifacts_store: dict[str, dict[str, dict[str, Any]]] = {}


def _broadcast_sse(payload: dict[str, Any]) -> None:
    for q in list(audit_subscribers):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass


def _record_artifact(
    *,
    session_id: str,
    key: str,
    filename: str,
    content: str,
    actor: str,
    media_type: str = "text/plain",
) -> dict[str, Any]:
    """Save a new immutable version (v1, v2, ...) of an artifact and broadcast over SSE."""
    session_bucket = artifacts_store.setdefault(session_id, {})
    now_iso = datetime.now(timezone.utc).isoformat()

    existing = session_bucket.get(key)
    next_version = (existing["latest_version"] + 1) if existing else 1

    stem = Path(filename).stem
    suffix = Path(filename).suffix or ".txt"
    session_dir = ARTIFACTS_DIR / Path(session_id).name
    session_dir.mkdir(parents=True, exist_ok=True)
    disk_name = f"{stem}_v{next_version}{suffix}"
    disk_path = session_dir / disk_name
    disk_path.write_text(content, encoding="utf-8")

    url = f"/output/artifacts/{Path(session_id).name}/{disk_name}"
    version_entry = {
        "version": next_version,
        "timestamp": now_iso,
        "url": url,
        "size": len(content),
        "actor": actor,
    }

    if existing is None:
        record: dict[str, Any] = {
            "key": key,
            "filename": filename,
            "media_type": media_type,
            "latest_version": next_version,
            "updated_at": now_iso,
            "versions": [version_entry],
        }
        session_bucket[key] = record
    else:
        existing["latest_version"] = next_version
        existing["updated_at"] = now_iso
        existing["versions"].append(version_entry)
        record = existing

    _broadcast_sse(
        {
            "event_type": "artifact_updated",
            "session_id": session_id,
            "artifact": record,
        }
    )
    return version_entry


def _record_audit(
    *,
    engine: str,
    session_id: str,
    step: str,
    actor: str,
    action: str,
    summary: str,
    duration_ms: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "event_type": "audit",
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine": engine,
        "session_id": session_id,
        "step": step,
        "actor": actor,
        "action": action,
        "summary": summary,
        "duration_ms": duration_ms,
        "metadata": metadata or {},
    }
    audit_log.append(entry)
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    _broadcast_sse(entry)
    return entry

session_service = InMemorySessionService()

# Runners starting at Step 1, Step 2, or Step 3 all share the same session_service
# so rewinding keeps the same session_id while overwriting all downstream state.
adk_app_1, _, writer_agent_instance, _, _, _ = create_workflow_app(start_step=1)
adk_app_2, _, _, _, _, _ = create_workflow_app(start_step=2)
adk_app_3, _, _, _, _, _ = create_workflow_app(start_step=3)

runners: dict[int, Runner] = {
    1: Runner(app=adk_app_1, session_service=session_service),
    2: Runner(app=adk_app_2, session_service=session_service),
    3: Runner(app=adk_app_3, session_service=session_service),
}

# ADK 2.x graph-based Workflow runner (uses native Edge routes + JoinNode + RequestInput).
adk2_workflow, _ = create_adk2_workflow()
adk2_runner = Runner(
    node=adk2_workflow,
    app_name=ADK2_APP_NAME,
    session_service=session_service,
)

# LangGraph compiled StateGraph + MemorySaver checkpointer (runs side-by-side with ADK).
lg_graph, lg_checkpointer, _ = create_langgraph_workflow()

# Tracks paused/completed workflow metadata keyed by session_id.
workflow_runs: dict[str, dict[str, Any]] = {}

api = FastAPI(title="ADK v1 vs. ADK 2.x Workflow vs. LangGraph — HITL POC")


class StartWorkflowRequest(BaseModel):
    topic: str = "Why Roger Federer is the greatest tennis player in history"
    session_id: str | None = None
    engine: Literal["adk", "adk2", "langgraph"] = "adk"


class ResumeDraftGateRequest(BaseModel):
    session_id: str
    final_document: str
    edited: bool = False


class FinalApprovalRequest(BaseModel):
    session_id: str
    approved: bool = True
    note: str = ""


class RewindWorkflowRequest(BaseModel):
    session_id: str
    target_step: int  # 1, 2, or 3


class ChatEditRequest(BaseModel):
    session_id: str
    gate: Literal["gate1", "gate2"]
    message: str
    current_content: str = ""
    language: Literal["en", "fr", "es", "all"] = "en"
    current_pages: dict[str, str] = {}
    history: list[dict[str, str]] = []


def _strip_html_fences(raw_html: str) -> str:
    """Remove accidental markdown code fences if the LLM wrapped its HTML output."""
    text = raw_html.strip()
    match = re.match(
        r"^```(?:html)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return text


def _serialize_event(event: Any) -> dict[str, Any]:
    """Extract a concise, human-readable summary of an ADK Event for the UI inspector."""
    node_info = getattr(event, "node_info", None)
    actions = getattr(event, "actions", None)
    summary: dict[str, Any] = {
        "author": getattr(event, "author", "unknown"),
        "node": getattr(node_info, "node_path", None) if node_info else None,
        "invocation_id": getattr(event, "invocation_id", None),
        "branch": getattr(event, "branch", None),
        "route": getattr(actions, "route", None) if actions else None,
        "long_running_tool_ids": list(getattr(event, "long_running_tool_ids", None) or []),
        "state_delta_keys": list((actions.state_delta or {}).keys()) if actions else [],
    }

    content = getattr(event, "content", None)
    if content and content.parts:
        part_summaries = []
        for part in content.parts:
            if getattr(part, "function_call", None):
                fc = part.function_call
                part_summaries.append(f"FunctionCall({fc.name}, id={fc.id})")
            elif getattr(part, "function_response", None):
                fr = part.function_response
                part_summaries.append(f"FunctionResponse({fr.name}, id={fr.id})")
            elif getattr(part, "text", None):
                snippet = part.text.strip().replace("\n", " ")
                if len(snippet) > 110:
                    snippet = snippet[:107] + "..."
                part_summaries.append(f'Text("{snippet}")')
        summary["parts"] = part_summaries
    else:
        summary["parts"] = ["(agent state checkpoint)"]

    return summary


def _require_api_key() -> None:
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail=(
                "GEMINI_API_KEY is not set. Copy .env.example to .env, add your "
                "Gemini API key, and restart the server."
            ),
        )


@api.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@api.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "app_name": APP_NAME,
        "model": writer_agent_instance.model,
        "engines": ["adk", "adk2", "langgraph"],
        "has_api_key": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
    }


@api.get("/api/audit-log")
async def get_audit_log(session_id: str | None = None, limit: int = 100) -> dict[str, Any]:
    entries = audit_log
    if session_id:
        entries = [e for e in entries if e.get("session_id") == session_id]
    return {
        "entries": list(reversed(entries[-limit:])),
        "total": len(entries),
        "log_file": str(AUDIT_LOG_PATH.relative_to(BASE_DIR)),
    }


@api.get("/api/audit-log/stream")
async def stream_audit_log() -> StreamingResponse:
    """Server-Sent Events stream pushing every new activity log entry immediately."""
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
    audit_subscribers.add(queue)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            yield ": connected\n\n"
            while True:
                try:
                    entry = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(entry)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            audit_subscribers.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api.get("/api/artifacts/{session_id}")
async def get_session_artifacts(session_id: str) -> dict[str, Any]:
    bucket = artifacts_store.get(session_id, {})
    order = ["draft_essay", "approved_document", "webpage_en", "webpage_fr", "webpage_es"]
    ordered_list = [bucket[k] for k in order if k in bucket]
    for k, v in bucket.items():
        if k not in order:
            ordered_list.append(v)
    return {"session_id": session_id, "artifacts": ordered_list}


@api.delete("/api/audit-log")
async def clear_audit_log() -> dict[str, Any]:
    audit_log.clear()
    if AUDIT_LOG_PATH.exists():
        AUDIT_LOG_PATH.unlink()
    return {"ok": True, "entries": []}


def _save_language_pages(session_id: str, values: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Save versioned HTML artifacts (v1, v2, ...) + latest pointers."""
    pages: dict[str, dict[str, str]] = {}
    for code, lang_name, _ in LANGUAGES:
        raw_html = str(values.get(f"webpage_html_{code}", ""))
        clean_html = _strip_html_fences(raw_html)
        (OUTPUT_DIR / f"latest_{code}.html").write_text(clean_html, encoding="utf-8")
        ver = _record_artifact(
            session_id=session_id,
            key=f"webpage_{code}",
            filename=f"webpage_{code}.html",
            content=clean_html,
            actor=f"webpage_agent_{code}",
            media_type="text/html",
        )
        pages[code] = {
            "language": lang_name,
            "html": clean_html,
            "output_url": ver["url"],
            "version": str(ver["version"]),
        }
    return pages


def _page_links(pages: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"label": code.upper(), "language": pages[code]["language"], "url": pages[code]["output_url"]}
        for code, _, _ in LANGUAGES
        if code in pages
    ]


def _record_language_page_audits(
    *,
    engine: str,
    session_id: str,
    pages: dict[str, dict[str, str]],
    total_ms: int,
    per_lang_ms: dict[str, int] | None = None,
    regenerated: bool = False,
) -> None:
    """Create one individual activity log entry for each parallel language agent (EN, FR, ES)."""
    verb = "regenerated" if regenerated else "generated"
    ordered = sorted(
        LANGUAGES,
        key=lambda item: (per_lang_ms or {}).get(item[0], total_ms),
    )
    step_map = {
        "en": "Step 3a: English Agent",
        "fr": "Step 3b: French Agent",
        "es": "Step 3c: Spanish Agent",
    }
    for code, lang_name, _ in ordered:
        if code not in pages:
            continue
        html_len = len(pages[code]["html"])
        _record_audit(
            engine=engine,
            session_id=session_id,
            step=step_map.get(code, f"Step 3: {lang_name} Agent"),
            actor=f"webpage_agent_{code}",
            action=f"page_generated_{code}",
            summary=f"{verb.capitalize()} {lang_name} HTML page ({html_len:,} chars)",
            duration_ms=(per_lang_ms or {}).get(code, total_ms),
            metadata={
                "agent": f"webpage_agent_{code}",
                "language": lang_name,
                "lang_code": code,
                "links": [{"label": f"Open {lang_name} HTML", "url": pages[code]["output_url"]}],
            },
        )


@api.post("/api/workflow/start")
async def start_workflow(req: StartWorkflowRequest) -> dict[str, Any]:
    """Step 1: Run writer_agent and pause at Gate 1 (human_review_agent)."""
    _require_api_key()

    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")

    t0 = time.perf_counter()

    # ---------------- ADK 2.x Graph Workflow Engine ----------------
    if req.engine == "adk2":
        user_id = "demo_user"
        existing_run = workflow_runs.get(req.session_id) if req.session_id else None
        if (
            existing_run
            and req.session_id
            and existing_run.get("engine") == "adk2"
            and existing_run.get("paused_interrupt_id")
        ):
            session_id = req.session_id
            inv_id = existing_run["invocation_id"]
            interrupt_id = existing_run["paused_interrupt_id"]
            events_log = list(existing_run["events"])
            try:
                async for event in adk2_runner.run_async(
                    user_id=user_id,
                    session_id=session_id,
                    invocation_id=inv_id,
                    new_message=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=interrupt_id,
                                    name="adk_request_input",
                                    response={"action": "rewind_step1", "topic": topic},
                                )
                            )
                        ],
                    ),
                ):
                    events_log.append(_serialize_event(event))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"ADK 2.x rewind error: {exc}") from exc
        else:
            session_id = f"adk2-{uuid.uuid4().hex[:8]}"
            events_log = []
            inv_id = None
            await session_service.create_session(
                app_name=ADK2_APP_NAME,
                user_id=user_id,
                session_id=session_id,
            )
            try:
                async for event in adk2_runner.run_async(
                    user_id=user_id,
                    session_id=session_id,
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part(text=f"Write a ~200-word essay on: {topic}")],
                    ),
                    state_delta={"topic": topic},
                ):
                    inv_id = event.invocation_id or inv_id
                    events_log.append(_serialize_event(event))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"ADK 2.x workflow error: {exc}") from exc

        session = await session_service.get_session(
            app_name=ADK2_APP_NAME, user_id=user_id, session_id=session_id
        )
        if session is None or not inv_id:
            raise HTTPException(status_code=500, detail="ADK 2.x session not found after start.")

        draft_document = str(session.state.get("draft_document", "")).strip()
        duration_ms = int((time.perf_counter() - t0) * 1000)
        draft_ver = _record_artifact(
            session_id=session_id,
            key="draft_essay",
            filename="draft_essay.txt",
            content=draft_document,
            actor="writer_agent",
            media_type="text/plain",
        )
        _record_audit(
            engine="adk2",
            session_id=session_id,
            step="Step 1: Writer Sub-Agent",
            actor="writer_agent",
            action="draft_generated",
            summary=f"Generated {len(draft_document.split())}-word draft (v{draft_ver['version']}) on '{topic}'",
            duration_ms=duration_ms,
            metadata={"topic": topic, "word_count": len(draft_document.split()), "content": draft_document},
        )
        workflow_runs[session_id] = {
            "engine": "adk2",
            "user_id": user_id,
            "invocation_id": inv_id,
            "paused_interrupt_id": GATE1_INTERRUPT_ID,
            "topic": topic,
            "status": "awaiting_draft_review",
            "events": events_log,
        }
        return {
            "engine": "adk2",
            "session_id": session_id,
            "invocation_id": inv_id,
            "topic": topic,
            "status": "awaiting_draft_review",
            "draft_document": draft_document,
            "state": {
                "draft_document": draft_document,
                "review_status": session.state.get("review_status"),
                "pending_gate": session.state.get("pending_gate"),
            },
            "events": events_log,
        }

    # ---------------- LangGraph Engine ----------------
    if req.engine == "langgraph":
        session_id = f"lg-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": session_id}}
        try:
            await lg_graph.ainvoke({"topic": topic}, config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"LangGraph workflow error: {exc}") from exc

        snap = await lg_graph.aget_state(config)
        checkpoint_id = snap.config["configurable"]["checkpoint_id"]
        draft_document = str(snap.values.get("draft_document", "")).strip()
        duration_ms = int((time.perf_counter() - t0) * 1000)
        draft_ver = _record_artifact(
            session_id=session_id,
            key="draft_essay",
            filename="draft_essay.txt",
            content=draft_document,
            actor="writer_agent",
            media_type="text/plain",
        )
        _record_audit(
            engine="langgraph",
            session_id=session_id,
            step="Step 1: Writer Sub-Agent",
            actor="writer_agent",
            action="draft_generated",
            summary=f"Generated {len(draft_document.split())}-word draft (v{draft_ver['version']}) on '{topic}'",
            duration_ms=duration_ms,
            metadata={"topic": topic, "word_count": len(draft_document.split()), "content": draft_document},
        )
        trace = await get_langgraph_checkpoint_trace(lg_graph, session_id)

        workflow_runs[session_id] = {
            "engine": "langgraph",
            "user_id": "demo_user",
            "invocation_id": checkpoint_id,
            "topic": topic,
            "status": "awaiting_draft_review",
            "events": trace,
        }

        return {
            "engine": "langgraph",
            "session_id": session_id,
            "invocation_id": checkpoint_id,
            "topic": topic,
            "status": "awaiting_draft_review",
            "draft_document": draft_document,
            "state": {
                "draft_document": draft_document,
                "next_nodes": list(snap.next or []),
            },
            "events": trace,
        }

    # ---------------- Google ADK Engine ----------------
    user_id = "demo_user"
    existing_run = workflow_runs.get(req.session_id) if req.session_id else None
    if existing_run and req.session_id and existing_run.get("engine", "adk") == "adk":
        session_id = req.session_id
        events_log: list[dict[str, Any]] = list(existing_run["events"])
    else:
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        events_log = []
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )

    paused_invocation_id: str | None = None
    paused_call_id: str | None = None

    # Clear any prior downstream state so restarting Step 1 overwrites everything.
    clear_state_delta = {
        "draft_document": None,
        "final_document": None,
        "human_edited": False,
        "review_status": None,
        "webpage_html_en": None,
        "webpage_html_fr": None,
        "webpage_html_es": None,
        "final_approval_status": None,
        "final_approval_note": None,
        "approved_languages": [],
        "pending_gate": None,
    }

    user_message = types.Content(
        role="user",
        parts=[
            types.Part(
                text=f"Write a ~200-word essay on the following topic: {topic}"
            )
        ],
    )

    try:
        async for event in runners[1].run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_message,
            state_delta=clear_state_delta,
        ):
            events_log.append(_serialize_event(event))
            if event.long_running_tool_ids:
                paused_invocation_id = event.invocation_id
                for fc in event.get_function_calls():
                    if fc.id in event.long_running_tool_ids:
                        paused_call_id = fc.id
                        break
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ADK workflow error: {exc}") from exc

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )
    if session is None:
        raise HTTPException(status_code=500, detail="ADK session not found after start.")

    draft_document = str(session.state.get("draft_document", "")).strip()
    if not paused_invocation_id or not paused_call_id:
        raise HTTPException(
            status_code=500,
            detail="Workflow did not pause at Gate 1 (human_review_agent) as expected.",
        )

    duration_ms = int((time.perf_counter() - t0) * 1000)
    draft_ver = _record_artifact(
        session_id=session_id,
        key="draft_essay",
        filename="draft_essay.txt",
        content=draft_document,
        actor="writer_agent",
        media_type="text/plain",
    )
    _record_audit(
        engine="adk",
        session_id=session_id,
        step="Step 1: Writer Sub-Agent",
        actor="writer_agent",
        action="draft_generated",
        summary=f"Generated {len(draft_document.split())}-word draft (v{draft_ver['version']}) on '{topic}'",
        duration_ms=duration_ms,
        metadata={"topic": topic, "word_count": len(draft_document.split()), "content": draft_document},
    )

    workflow_runs[session_id] = {
        "engine": "adk",
        "user_id": user_id,
        "invocation_id": paused_invocation_id,
        "call_id": paused_call_id,
        "runner_step": 1,
        "topic": topic,
        "status": "awaiting_draft_review",
        "events": events_log,
    }

    return {
        "engine": "adk",
        "session_id": session_id,
        "invocation_id": paused_invocation_id,
        "call_id": paused_call_id,
        "topic": topic,
        "status": "awaiting_draft_review",
        "draft_document": draft_document,
        "state": {
            "draft_document": draft_document,
            "review_status": session.state.get("review_status"),
            "pending_gate": session.state.get("pending_gate"),
            "pending_call_id": session.state.get("pending_call_id"),
        },
        "events": events_log,
    }


@api.post("/api/workflow/resume")
async def resume_draft_gate(req: ResumeDraftGateRequest) -> dict[str, Any]:
    """Resume Gate 1 -> run 3 parallel webpage agents (EN, FR, ES) -> pause at Gate 2."""
    _require_api_key()

    run_info = workflow_runs.get(req.session_id)
    if not run_info:
        raise HTTPException(status_code=404, detail="Workflow session not found.")
    if run_info["status"] != "awaiting_draft_review":
        raise HTTPException(
            status_code=400,
            detail=f"Workflow session is in status '{run_info['status']}', expected 'awaiting_draft_review'.",
        )

    final_text = req.final_document.strip()
    if not final_text:
        raise HTTPException(status_code=400, detail="Document text cannot be empty.")

    engine_name = run_info.get("engine", "adk")
    approved_ver = _record_artifact(
        session_id=req.session_id,
        key="approved_document",
        filename="approved_document.txt",
        content=final_text,
        actor="Human",
        media_type="text/plain",
    )
    _record_audit(
        engine=engine_name,
        session_id=req.session_id,
        step="Step 2: Human Gate 1",
        actor="Human",
        action="gate1_edited" if req.edited else "gate1_approved",
        summary=(
            f"Edited draft (v{approved_ver['version']}, {len(final_text.split())} words)"
            if req.edited
            else f"Approved draft as-is (v{approved_ver['version']}, {len(final_text.split())} words)"
        ),
        metadata={"edited": req.edited, "word_count": len(final_text.split()), "content": final_text},
    )
    t0 = time.perf_counter()

    # ---------------- ADK 2.x Graph Workflow Engine ----------------
    if run_info.get("engine") == "adk2":
        events_log = list(run_info["events"])
        try:
            async for event in adk2_runner.run_async(
                user_id=run_info["user_id"],
                session_id=req.session_id,
                invocation_id=run_info["invocation_id"],
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=GATE1_INTERRUPT_ID,
                                name="adk_request_input",
                                response={
                                    "action": "approve",
                                    "final_document": final_text,
                                    "edited": req.edited,
                                },
                            )
                        )
                    ],
                ),
            ):
                events_log.append(_serialize_event(event))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ADK 2.x resume error: {exc}") from exc

        session = await session_service.get_session(
            app_name=ADK2_APP_NAME,
            user_id=run_info["user_id"],
            session_id=req.session_id,
        )
        if session is None:
            raise HTTPException(status_code=500, detail="ADK 2.x session not found after resume.")

        pages = _save_language_pages(req.session_id, session.state)
        run_info["last_page_links"] = _page_links(pages)
        _record_language_page_audits(
            engine="adk2",
            session_id=req.session_id,
            pages=pages,
            total_ms=int((time.perf_counter() - t0) * 1000),
        )
        run_info["paused_interrupt_id"] = GATE2_INTERRUPT_ID
        run_info["status"] = "awaiting_final_approval"
        run_info["events"] = events_log

        return {
            "engine": "adk2",
            "session_id": req.session_id,
            "invocation_id": run_info["invocation_id"],
            "status": "awaiting_final_approval",
            "human_edited": bool(session.state.get("human_edited", req.edited)),
            "final_document": str(session.state.get("final_document", final_text)),
            "pages": pages,
            "state": {
                "review_status": session.state.get("review_status"),
                "human_edited": session.state.get("human_edited"),
                "final_approval_status": session.state.get("final_approval_status"),
            },
            "events": events_log,
        }

    # ---------------- LangGraph Engine ----------------
    if run_info.get("engine") == "langgraph":
        config = {"configurable": {"thread_id": req.session_id}}
        try:
            await lg_graph.ainvoke(
                Command(resume={"final_document": final_text, "edited": req.edited}),
                config=config,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"LangGraph resume error: {exc}") from exc

        snap = await lg_graph.aget_state(config)
        checkpoint_id = snap.config["configurable"]["checkpoint_id"]
        pages = _save_language_pages(req.session_id, snap.values)
        run_info["last_page_links"] = _page_links(pages)
        _record_language_page_audits(
            engine="langgraph",
            session_id=req.session_id,
            pages=pages,
            total_ms=int((time.perf_counter() - t0) * 1000),
        )
        trace = await get_langgraph_checkpoint_trace(lg_graph, req.session_id)

        run_info["invocation_id"] = checkpoint_id
        run_info["status"] = "awaiting_final_approval"
        run_info["events"] = trace

        return {
            "engine": "langgraph",
            "session_id": req.session_id,
            "invocation_id": checkpoint_id,
            "status": "awaiting_final_approval",
            "human_edited": bool(snap.values.get("human_edited", req.edited)),
            "final_document": str(snap.values.get("final_document", final_text)),
            "pages": pages,
            "state": {
                "review_status": snap.values.get("review_status"),
                "human_edited": snap.values.get("human_edited"),
                "next_nodes": list(snap.next or []),
            },
            "events": trace,
        }

    # ---------------- Google ADK Engine ----------------

    resume_content = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=run_info["call_id"],
                    name=HUMAN_GATE_TOOL_NAME,
                    response={
                        "approved": True,
                        "edited": req.edited,
                        "final_document": final_text,
                    },
                )
            )
        ],
    )

    events_log: list[dict[str, Any]] = list(run_info["events"])
    next_call_id: str | None = None

    active_runner = runners[run_info.get("runner_step", 1)]

    try:
        async for event in active_runner.run_async(
            user_id=run_info["user_id"],
            session_id=req.session_id,
            invocation_id=run_info["invocation_id"],
            new_message=resume_content,
        ):
            events_log.append(_serialize_event(event))
            if event.long_running_tool_ids:
                for fc in event.get_function_calls():
                    if fc.id in event.long_running_tool_ids:
                        next_call_id = fc.id
                        break
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ADK resume error: {exc}") from exc

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=run_info["user_id"],
        session_id=req.session_id,
    )
    if session is None:
        raise HTTPException(status_code=500, detail="ADK session not found after resume.")

    if not next_call_id:
        raise HTTPException(
            status_code=500,
            detail="Workflow did not pause at Gate 2 (final_approval_agent) as expected.",
        )

    pages = _save_language_pages(req.session_id, session.state)
    run_info["last_page_links"] = _page_links(pages)
    _record_language_page_audits(
        engine="adk",
        session_id=req.session_id,
        pages=pages,
        total_ms=int((time.perf_counter() - t0) * 1000),
    )

    run_info["call_id"] = next_call_id
    run_info["status"] = "awaiting_final_approval"
    run_info["events"] = events_log

    return {
        "session_id": req.session_id,
        "invocation_id": run_info["invocation_id"],
        "call_id": next_call_id,
        "status": "awaiting_final_approval",
        "human_edited": bool(session.state.get("human_edited", req.edited)),
        "final_document": str(session.state.get("final_document", final_text)),
        "pages": pages,
        "state": {
            "draft_document": session.state.get("draft_document"),
            "final_document": session.state.get("final_document"),
            "human_edited": session.state.get("human_edited"),
            "review_status": session.state.get("review_status"),
            "final_approval_status": session.state.get("final_approval_status"),
            "pending_gate": session.state.get("pending_gate"),
            "webpage_html_en_length": len(pages["en"]["html"]),
            "webpage_html_fr_length": len(pages["fr"]["html"]),
            "webpage_html_es_length": len(pages["es"]["html"]),
        },
        "events": events_log,
    }


@api.post("/api/workflow/approve-final")
async def approve_final_gate(req: FinalApprovalRequest) -> dict[str, Any]:
    """Resume Gate 2 (final_approval_agent) to finalize approval of all 3 HTML artifacts."""
    _require_api_key()

    run_info = workflow_runs.get(req.session_id)
    if not run_info:
        raise HTTPException(status_code=404, detail="Workflow session not found.")
    if run_info["status"] != "awaiting_final_approval":
        raise HTTPException(
            status_code=400,
            detail=f"Workflow session is in status '{run_info['status']}', expected 'awaiting_final_approval'.",
        )

    note_suffix = f" (note: {req.note.strip()})" if req.note.strip() else ""
    _record_audit(
        engine=run_info.get("engine", "adk"),
        session_id=req.session_id,
        step="Step 4: Human Gate 2",
        actor="Human",
        action="gate2_approved" if req.approved else "gate2_rejected",
        summary=f"Approved all 3 HTML artifacts (EN, FR, ES){note_suffix}",
        metadata={
            "approved": req.approved,
            "note": req.note.strip(),
            "languages": ["en", "fr", "es"],
            "links": run_info.get("last_page_links", []),
        },
    )

    # ---------------- ADK 2.x Graph Workflow Engine ----------------
    if run_info.get("engine") == "adk2":
        events_log = list(run_info["events"])
        try:
            async for event in adk2_runner.run_async(
                user_id=run_info["user_id"],
                session_id=req.session_id,
                invocation_id=run_info["invocation_id"],
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=GATE2_INTERRUPT_ID,
                                name="adk_request_input",
                                response={
                                    "action": "approve",
                                    "approved": req.approved,
                                    "note": req.note,
                                },
                            )
                        )
                    ],
                ),
            ):
                events_log.append(_serialize_event(event))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ADK 2.x final approval error: {exc}") from exc

        session = await session_service.get_session(
            app_name=ADK2_APP_NAME,
            user_id=run_info["user_id"],
            session_id=req.session_id,
        )
        if session is None:
            raise HTTPException(status_code=500, detail="ADK 2.x session not found.")

        run_info["paused_interrupt_id"] = None
        run_info["status"] = "completed"
        run_info["events"] = events_log

        return {
            "engine": "adk2",
            "session_id": req.session_id,
            "invocation_id": run_info["invocation_id"],
            "status": "completed",
            "final_approval_status": session.state.get("final_approval_status"),
            "approved_languages": session.state.get("approved_languages", []),
            "final_approval_note": session.state.get("final_approval_note", ""),
            "events": events_log,
        }

    # ---------------- LangGraph Engine ----------------
    if run_info.get("engine") == "langgraph":
        config = {"configurable": {"thread_id": req.session_id}}
        try:
            await lg_graph.ainvoke(
                Command(resume={"approved": req.approved, "note": req.note}),
                config=config,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"LangGraph final approval error: {exc}") from exc

        snap = await lg_graph.aget_state(config)
        checkpoint_id = snap.config["configurable"]["checkpoint_id"]
        trace = await get_langgraph_checkpoint_trace(lg_graph, req.session_id)

        run_info["invocation_id"] = checkpoint_id
        run_info["status"] = "completed"
        run_info["events"] = trace

        return {
            "engine": "langgraph",
            "session_id": req.session_id,
            "invocation_id": checkpoint_id,
            "status": "completed",
            "final_approval_status": snap.values.get("final_approval_status"),
            "approved_languages": snap.values.get("approved_languages", []),
            "final_approval_note": snap.values.get("final_approval_note", ""),
            "events": trace,
        }

    # ---------------- Google ADK Engine ----------------
    approval_content = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=run_info["call_id"],
                    name=FINAL_APPROVAL_TOOL_NAME,
                    response={
                        "approved": req.approved,
                        "note": req.note,
                    },
                )
            )
        ],
    )

    events_log: list[dict[str, Any]] = list(run_info["events"])

    active_runner = runners[run_info.get("runner_step", 1)]

    try:
        async for event in active_runner.run_async(
            user_id=run_info["user_id"],
            session_id=req.session_id,
            invocation_id=run_info["invocation_id"],
            new_message=approval_content,
        ):
            events_log.append(_serialize_event(event))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ADK final approval error: {exc}") from exc

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=run_info["user_id"],
        session_id=req.session_id,
    )
    if session is None:
        raise HTTPException(status_code=500, detail="ADK session not found after final approval.")

    run_info["status"] = "completed"
    run_info["events"] = events_log

    return {
        "session_id": req.session_id,
        "invocation_id": run_info["invocation_id"],
        "status": "completed",
        "final_approval_status": session.state.get("final_approval_status"),
        "approved_languages": session.state.get("approved_languages", []),
        "final_approval_note": session.state.get("final_approval_note", ""),
        "state": {
            "review_status": session.state.get("review_status"),
            "human_edited": session.state.get("human_edited"),
            "final_approval_status": session.state.get("final_approval_status"),
            "approved_languages": session.state.get("approved_languages"),
            "final_approval_note": session.state.get("final_approval_note"),
        },
        "events": events_log,
    }


@api.post("/api/workflow/rewind")
async def rewind_workflow(req: RewindWorkflowRequest) -> dict[str, Any]:
    """Rewind to Step 1, 2, or 3, clearing downstream state so all later phases re-run."""
    _require_api_key()

    if req.target_step not in (1, 2, 3):
        raise HTTPException(status_code=400, detail="target_step must be 1, 2, or 3.")

    run_info = workflow_runs.get(req.session_id)
    if not run_info:
        raise HTTPException(status_code=404, detail="Workflow session not found.")

    user_id = run_info["user_id"]
    t0 = time.perf_counter()
    engine_name = run_info.get("engine", "adk")
    mechanism = (
        "adk2_edge_route"
        if engine_name == "adk2"
        else ("langgraph_checkpoint_fork" if engine_name == "langgraph" else "adk_v1_subpipeline")
    )
    step_names = {
        1: "Step 1: Writer Sub-Agent",
        2: "Step 2: Human Gate 1",
        3: "Step 3: 3 Parallel Webpage Agents",
    }
    step_label = step_names.get(req.target_step, f"Step {req.target_step}")
    _record_audit(
        engine=engine_name,
        session_id=req.session_id,
        step=f"Rewind → {step_label}",
        actor="Human",
        action="rewound",
        summary=f"Rewound to {step_label} ({mechanism})",
        metadata={"target_step": req.target_step, "step_name": step_label, "mechanism": mechanism},
    )

    # ---------------- ADK 2.x Graph Workflow Engine (Native Edge Routes!) ----------------
    if run_info.get("engine") == "adk2":
        events_log = list(run_info["events"])

        if req.target_step == 1:
            run_info["status"] = "rewound_to_start"
            return {
                "engine": "adk2",
                "session_id": req.session_id,
                "invocation_id": run_info["invocation_id"],
                "status": "rewound_to_start",
                "target_step": 1,
                "topic": run_info.get("topic", ""),
                "events": events_log,
            }

        if run_info.get("status") != "awaiting_final_approval":
            raise HTTPException(
                status_code=400,
                detail=(
                    "ADK 2.x Workflow uses native in-graph back-edges while paused at Gate 2. "
                    "Once the workflow has completed, rewind to Step 1 to start a new run "
                    "(or toggle to LangGraph for post-completion checkpoint time-travel)."
                ),
            )

        route_action = "rewind_step2" if req.target_step == 2 else "rerun_step3"
        try:
            async for event in adk2_runner.run_async(
                user_id=user_id,
                session_id=req.session_id,
                invocation_id=run_info["invocation_id"],
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=GATE2_INTERRUPT_ID,
                                name="adk_request_input",
                                response={"action": route_action},
                            )
                        )
                    ],
                ),
            ):
                events_log.append(_serialize_event(event))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ADK 2.x rewind error: {exc}") from exc

        session = await session_service.get_session(
            app_name=ADK2_APP_NAME, user_id=user_id, session_id=req.session_id
        )
        if session is None:
            raise HTTPException(status_code=500, detail="ADK 2.x session not found after rewind.")

        if req.target_step == 2:
            draft_document = str(session.state.get("draft_document", "")).strip()
            run_info["paused_interrupt_id"] = GATE1_INTERRUPT_ID
            run_info["status"] = "awaiting_draft_review"
            run_info["events"] = events_log
            return {
                "engine": "adk2",
                "session_id": req.session_id,
                "invocation_id": run_info["invocation_id"],
                "status": "awaiting_draft_review",
                "target_step": 2,
                "draft_document": draft_document,
                "events": events_log,
            }

        pages = _save_language_pages(req.session_id, session.state)
        run_info["last_page_links"] = _page_links(pages)
        _record_language_page_audits(
            engine="adk2",
            session_id=req.session_id,
            pages=pages,
            total_ms=int((time.perf_counter() - t0) * 1000),
        )
        run_info["paused_interrupt_id"] = GATE2_INTERRUPT_ID
        run_info["status"] = "awaiting_final_approval"
        run_info["events"] = events_log
        return {
            "engine": "adk2",
            "session_id": req.session_id,
            "invocation_id": run_info["invocation_id"],
            "status": "awaiting_final_approval",
            "target_step": 3,
            "human_edited": bool(session.state.get("human_edited", False)),
            "final_document": str(session.state.get("final_document", "")),
            "pages": pages,
            "events": events_log,
        }

    # ---------------- LangGraph Engine (Native Checkpoint Time-Travel) ----------------
    if run_info.get("engine") == "langgraph":
        base_config = {"configurable": {"thread_id": req.session_id}}
        if req.target_step == 1:
            trace = await get_langgraph_checkpoint_trace(lg_graph, req.session_id)
            run_info["status"] = "rewound_to_start"
            return {
                "engine": "langgraph",
                "session_id": req.session_id,
                "invocation_id": None,
                "status": "rewound_to_start",
                "target_step": 1,
                "topic": run_info.get("topic", ""),
                "events": trace,
            }

        history = [s async for s in lg_graph.aget_state_history(base_config)]

        if req.target_step == 2:
            current_snap = await lg_graph.aget_state(base_config)
            prepopulated = str(
                current_snap.values.get("final_document")
                or current_snap.values.get("draft_document")
                or ""
            ).strip()

            # Find the exact historical checkpoint right before human_review_agent ran.
            target_snap = next(
                (s for s in history if tuple(s.next or ()) == ("human_review_agent",)),
                None,
            )
            if target_snap is None:
                raise HTTPException(
                    status_code=500,
                    detail="Could not locate LangGraph checkpoint before Step 2.",
                )

            # Native LangGraph time-travel: fork from historical checkpoint with user's last text.
            forked_config = await lg_graph.aupdate_state(
                target_snap.config,
                {"draft_document": prepopulated},
            )
            await lg_graph.ainvoke(None, config=forked_config)

            new_snap = await lg_graph.aget_state(base_config)
            checkpoint_id = new_snap.config["configurable"]["checkpoint_id"]
            trace = await get_langgraph_checkpoint_trace(lg_graph, req.session_id)

            run_info["invocation_id"] = checkpoint_id
            run_info["status"] = "awaiting_draft_review"
            run_info["events"] = trace

            return {
                "engine": "langgraph",
                "session_id": req.session_id,
                "invocation_id": checkpoint_id,
                "status": "awaiting_draft_review",
                "target_step": 2,
                "draft_document": prepopulated,
                "events": trace,
            }

        # Step 3: Find historical checkpoint right before the 3 parallel agents ran and replay!
        parallel_set = {"webpage_agent_en", "webpage_agent_fr", "webpage_agent_es"}
        target_snap = next(
            (s for s in history if set(s.next or ()) == parallel_set),
            None,
        )
        if target_snap is None:
            raise HTTPException(
                status_code=500,
                detail="Could not locate LangGraph checkpoint before Step 3.",
            )

        await lg_graph.ainvoke(None, config=target_snap.config)
        new_snap = await lg_graph.aget_state(base_config)
        checkpoint_id = new_snap.config["configurable"]["checkpoint_id"]
        pages = _save_language_pages(req.session_id, new_snap.values)
        run_info["last_page_links"] = _page_links(pages)
        _record_language_page_audits(
            engine="langgraph",
            session_id=req.session_id,
            pages=pages,
            total_ms=int((time.perf_counter() - t0) * 1000),
            regenerated=True,
        )
        trace = await get_langgraph_checkpoint_trace(lg_graph, req.session_id)

        run_info["invocation_id"] = checkpoint_id
        run_info["status"] = "awaiting_final_approval"
        run_info["events"] = trace

        return {
            "engine": "langgraph",
            "session_id": req.session_id,
            "invocation_id": checkpoint_id,
            "status": "awaiting_final_approval",
            "target_step": 3,
            "human_edited": bool(new_snap.values.get("human_edited", False)),
            "final_document": str(new_snap.values.get("final_document", "")),
            "pages": pages,
            "events": trace,
        }

    # ---------------- Google ADK Engine (Sub-Pipeline + state_delta) ----------------
    events_log: list[dict[str, Any]] = list(run_info["events"])

    # Step 1: Return to topic/start panel; restarting will overwrite everything.
    if req.target_step == 1:
        events_log.append(
            {
                "author": "system",
                "invocation_id": None,
                "branch": None,
                "long_running_tool_ids": [],
                "state_delta_keys": [],
                "parts": ["Rewound to Step 1 (Writer Sub-Agent). Downstream data will be overwritten."],
            }
        )
        run_info["status"] = "rewound_to_start"
        run_info["events"] = events_log
        return {
            "session_id": req.session_id,
            "invocation_id": None,
            "status": "rewound_to_start",
            "target_step": 1,
            "topic": run_info.get("topic", ""),
            "events": events_log,
        }

    # Step 2: Preserve the user's last submitted document (if any) to pre-populate Gate 1,
    # while clearing downstream HTML pages and final approval -> pause at Gate 1.
    if req.target_step == 2:
        prior_session = await session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=req.session_id
        )
        prior_state = prior_session.state if prior_session else {}
        prepopulated_document = str(
            prior_state.get("final_document") or prior_state.get("draft_document") or ""
        ).strip()

        clear_delta = {
            "draft_document": prepopulated_document,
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
        new_invocation_id: str | None = None
        new_call_id: str | None = None
        events_log.append(
            {
                "author": "system",
                "invocation_id": None,
                "branch": None,
                "long_running_tool_ids": [],
                "state_delta_keys": list(clear_delta.keys()),
                "parts": ["Rewound to Step 2 (Human Gate 1). Cleared downstream pages & approval."],
            }
        )

        try:
            async for event in runners[2].run_async(
                user_id=user_id,
                session_id=req.session_id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text="Rewind to Human Gate 1 for re-review.")],
                ),
                state_delta=clear_delta,
            ):
                events_log.append(_serialize_event(event))
                if event.long_running_tool_ids:
                    new_invocation_id = event.invocation_id
                    for fc in event.get_function_calls():
                        if fc.id in event.long_running_tool_ids:
                            new_call_id = fc.id
                            break
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ADK rewind error: {exc}") from exc

        session = await session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=req.session_id
        )
        if session is None or not new_invocation_id or not new_call_id:
            raise HTTPException(status_code=500, detail="Failed to rewind to Gate 1.")

        draft_document = str(session.state.get("draft_document", "")).strip()
        run_info["invocation_id"] = new_invocation_id
        run_info["call_id"] = new_call_id
        run_info["runner_step"] = 2
        run_info["status"] = "awaiting_draft_review"
        run_info["events"] = events_log

        return {
            "session_id": req.session_id,
            "invocation_id": new_invocation_id,
            "call_id": new_call_id,
            "status": "awaiting_draft_review",
            "target_step": 2,
            "draft_document": draft_document,
            "events": events_log,
        }

    # Step 3: Clear 3 HTML pages & final approval -> re-run 3 parallel agents -> pause at Gate 2.
    clear_delta = {
        "webpage_html_en": None,
        "webpage_html_fr": None,
        "webpage_html_es": None,
        "final_approval_status": None,
        "final_approval_note": None,
        "approved_languages": [],
    }
    new_invocation_id = None
    new_call_id = None
    events_log.append(
        {
            "author": "system",
            "invocation_id": None,
            "branch": None,
            "long_running_tool_ids": [],
            "state_delta_keys": list(clear_delta.keys()),
            "parts": ["Rewound to Step 3 (3 Parallel Agents). Regenerating EN, FR, ES HTML pages."],
        }
    )

    try:
        async for event in runners[3].run_async(
            user_id=user_id,
            session_id=req.session_id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text="Rewind to Step 3 and regenerate all 3 webpages.")],
            ),
            state_delta=clear_delta,
        ):
            events_log.append(_serialize_event(event))
            if event.long_running_tool_ids:
                new_invocation_id = event.invocation_id
                for fc in event.get_function_calls():
                    if fc.id in event.long_running_tool_ids:
                        new_call_id = fc.id
                        break
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ADK rewind error: {exc}") from exc

    session = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=req.session_id
    )
    if session is None or not new_invocation_id or not new_call_id:
        raise HTTPException(status_code=500, detail="Failed to rewind to Step 3.")

    pages = _save_language_pages(req.session_id, session.state)
    run_info["last_page_links"] = _page_links(pages)
    _record_language_page_audits(
        engine="adk",
        session_id=req.session_id,
        pages=pages,
        total_ms=int((time.perf_counter() - t0) * 1000),
        regenerated=True,
    )

    run_info["invocation_id"] = new_invocation_id
    run_info["call_id"] = new_call_id
    run_info["runner_step"] = 3
    run_info["status"] = "awaiting_final_approval"
    run_info["events"] = events_log

    return {
        "session_id": req.session_id,
        "invocation_id": new_invocation_id,
        "call_id": new_call_id,
        "status": "awaiting_final_approval",
        "target_step": 3,
        "human_edited": bool(session.state.get("human_edited", False)),
        "final_document": str(session.state.get("final_document", "")),
        "pages": pages,
        "events": events_log,
    }


@api.post("/api/workflow/chat-edit")
async def chat_edit_content(req: ChatEditRequest) -> dict[str, Any]:
    """Conversational AI assistant that modifies content inside Human Gate 1 or Human Gate 2."""
    _require_api_key()

    run_info = workflow_runs.get(req.session_id)
    if not run_info:
        raise HTTPException(status_code=404, detail="Workflow session not found.")

    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Chat message cannot be empty.")

    engine_name = run_info.get("engine", "adk")
    model_name = writer_agent_instance.model
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    t0 = time.perf_counter()

    # Format recent conversation turns for continuity
    history_lines = []
    for turn in req.history[-8:]:
        role = "User" if turn.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {turn.get('text', '')}")
    history_block = "\n".join(history_lines) if history_lines else "(first message)"

    # ---------------- Gate 1: Conversational Draft Editor ----------------
    if req.gate == "gate1":
        prompt = (
            "You are a helpful editorial assistant collaborating with a human reviewer "
            "at Human Gate 1 of a document workflow.\n"
            "Apply the user's requested changes to the CURRENT DOCUMENT below.\n"
            "Return ONLY a valid JSON object (no markdown fences) with exactly two keys:\n"
            '  "reply": a concise 1-2 sentence explanation of the changes you made,\n'
            '  "updated_content": the complete updated plain-text document.\n\n'
            f"CONVERSATION HISTORY:\n{history_block}\n\n"
            f"CURRENT DOCUMENT:\n{req.current_content}\n\n"
            f"USER REQUEST:\n{user_msg}"
        )
        try:
            resp = await client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            parsed = json.loads((resp.text or "{}").strip())
            reply = str(parsed.get("reply") or "Updated the document.").strip()
            updated_content = str(parsed.get("updated_content") or req.current_content).strip()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"AI editor error: {exc}") from exc

        ver = _record_artifact(
            session_id=req.session_id,
            key="draft_essay",
            filename="draft_essay.txt",
            content=updated_content,
            actor="ai_editor_agent",
            media_type="text/plain",
        )
        _record_audit(
            engine=engine_name,
            session_id=req.session_id,
            step="Step 2: Human Gate 1",
            actor="ai_editor_agent",
            action="ai_edited",
            summary=f'AI updated draft (v{ver["version"]}): "{user_msg}" — {reply}',
            duration_ms=int((time.perf_counter() - t0) * 1000),
            metadata={"content": updated_content, "user_request": user_msg},
        )
        return {
            "gate": "gate1",
            "reply": reply,
            "updated_content": updated_content,
            "version": ver["version"],
        }

    # ---------------- Gate 2: Conversational HTML Webpage Editor ----------------
    lang_lookup = {code: (lang_name, html_lang) for code, lang_name, html_lang in LANGUAGES}
    target_codes = ["en", "fr", "es"] if req.language == "all" else [req.language]

    async def _edit_single_html(code: str) -> tuple[str, str, str]:
        lang_name, html_lang = lang_lookup[code]
        current_html = req.current_pages.get(code, "")
        prompt = (
            f"You are an expert frontend web designer and fluent {lang_name} editor "
            f"helping a human reviewer refine a standalone HTML5 page (<html lang=\"{html_lang}\">) "
            f"at Human Gate 2.\n"
            f"Apply the user's requested changes to the CURRENT HTML below while keeping all text in {lang_name}.\n"
            "Return ONLY a valid JSON object (no markdown fences) with exactly two keys:\n"
            '  "reply": a concise 1-2 sentence summary of what you updated,\n'
            '  "updated_html": the complete updated standalone HTML5 document starting with <!DOCTYPE html> and ending with </html>.\n\n'
            f"CONVERSATION HISTORY:\n{history_block}\n\n"
            f"CURRENT HTML ({lang_name}):\n{current_html}\n\n"
            f"USER REQUEST:\n{user_msg}"
        )
        resp = await client.aio.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        parsed = json.loads((resp.text or "{}").strip())
        reply_text = str(parsed.get("reply") or f"Updated {lang_name} webpage.").strip()
        updated_html = _strip_html_fences(str(parsed.get("updated_html") or current_html))
        return code, reply_text, updated_html

    try:
        results = await asyncio.gather(*[_edit_single_html(c) for c in target_codes])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI HTML editor error: {exc}") from exc

    updated_pages: dict[str, dict[str, str]] = {}
    replies: list[str] = []
    duration_ms = int((time.perf_counter() - t0) * 1000)

    # Merge updated links into run_info["last_page_links"]
    existing_links = {
        lnk["label"].lower(): lnk for lnk in run_info.get("last_page_links", [])
    }

    for code, reply_text, updated_html in results:
        lang_name, _ = lang_lookup[code]
        (OUTPUT_DIR / f"latest_{code}.html").write_text(updated_html, encoding="utf-8")
        ver = _record_artifact(
            session_id=req.session_id,
            key=f"webpage_{code}",
            filename=f"webpage_{code}.html",
            content=updated_html,
            actor=f"ai_designer_agent_{code}",
            media_type="text/html",
        )
        updated_pages[code] = {
            "language": lang_name,
            "html": updated_html,
            "output_url": ver["url"],
            "version": str(ver["version"]),
        }
        existing_links[code] = {
            "label": code.upper(),
            "language": lang_name,
            "url": ver["url"],
        }
        replies.append(f"{lang_name}: {reply_text}" if len(results) > 1 else reply_text)
        _record_audit(
            engine=engine_name,
            session_id=req.session_id,
            step=f"Step 4: Human Gate 2 ({lang_name})",
            actor=f"ai_designer_agent_{code}",
            action="ai_edited",
            summary=f'AI updated {lang_name} HTML (v{ver["version"]}): "{user_msg}"',
            duration_ms=duration_ms,
            metadata={
                "language": lang_name,
                "user_request": user_msg,
                "links": [{"label": f"Open {lang_name} HTML", "url": ver["url"]}],
            },
        )

    run_info["last_page_links"] = [
        existing_links[c] for c in ("en", "fr", "es") if c in existing_links
    ]

    return {
        "gate": "gate2",
        "reply": " | ".join(replies),
        "updated_pages": updated_pages,
    }


@api.get("/output/{filepath:path}")
async def serve_output(filepath: str) -> FileResponse:
    resolved = (OUTPUT_DIR / filepath).resolve()
    if not str(resolved).startswith(str(OUTPUT_DIR.resolve())) or not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Generated artifact not found.")
    suffix = resolved.suffix.lower()
    if suffix == ".html":
        return FileResponse(resolved, media_type="text/html")
    if suffix == ".txt":
        return FileResponse(resolved, media_type="text/plain; charset=utf-8")
    raise HTTPException(status_code=404, detail="Unsupported artifact type.")


# Export as `app` so `uvicorn server:app --reload` works cleanly.
app = api
