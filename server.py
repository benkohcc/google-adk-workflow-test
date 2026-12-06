"""FastAPI server wrapping the Google ADK resumable SequentialAgent + ParallelAgent workflow."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

# Load .env before creating the ADK workflow so GEMINI_API_KEY and GEMINI_MODEL are available.
load_dotenv()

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

# Tracks paused/completed workflow metadata keyed by session_id.
workflow_runs: dict[str, dict[str, Any]] = {}

api = FastAPI(title="Google ADK Multi-Gate Parallel Workflow POC")


class StartWorkflowRequest(BaseModel):
    topic: str = "Why Roger Federer is the greatest tennis player in history"
    session_id: str | None = None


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
    summary: dict[str, Any] = {
        "author": getattr(event, "author", "unknown"),
        "invocation_id": getattr(event, "invocation_id", None),
        "branch": getattr(event, "branch", None),
        "long_running_tool_ids": list(getattr(event, "long_running_tool_ids", None) or []),
        "state_delta_keys": list((event.actions.state_delta or {}).keys())
        if getattr(event, "actions", None)
        else [],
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
        "has_api_key": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
    }


@api.post("/api/workflow/start")
async def start_workflow(req: StartWorkflowRequest) -> dict[str, Any]:
    """Step 1: Run writer_agent and pause at Gate 1 (human_review_agent)."""
    _require_api_key()

    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")

    user_id = "demo_user"
    existing_run = workflow_runs.get(req.session_id) if req.session_id else None
    if existing_run and req.session_id:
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

    workflow_runs[session_id] = {
        "user_id": user_id,
        "invocation_id": paused_invocation_id,
        "call_id": paused_call_id,
        "runner_step": 1,
        "topic": topic,
        "status": "awaiting_draft_review",
        "events": events_log,
    }

    return {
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

    pages: dict[str, dict[str, str]] = {}
    for code, lang_name, _ in LANGUAGES:
        raw_html = str(session.state.get(f"webpage_html_{code}", ""))
        clean_html = _strip_html_fences(raw_html)
        filename = f"page_{req.session_id}_{code}.html"
        (OUTPUT_DIR / filename).write_text(clean_html, encoding="utf-8")
        (OUTPUT_DIR / f"latest_{code}.html").write_text(clean_html, encoding="utf-8")
        pages[code] = {
            "language": lang_name,
            "html": clean_html,
            "output_url": f"/output/{filename}",
        }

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

    pages: dict[str, dict[str, str]] = {}
    for code, lang_name, _ in LANGUAGES:
        raw_html = str(session.state.get(f"webpage_html_{code}", ""))
        clean_html = _strip_html_fences(raw_html)
        filename = f"page_{req.session_id}_{code}.html"
        (OUTPUT_DIR / filename).write_text(clean_html, encoding="utf-8")
        (OUTPUT_DIR / f"latest_{code}.html").write_text(clean_html, encoding="utf-8")
        pages[code] = {
            "language": lang_name,
            "html": clean_html,
            "output_url": f"/output/{filename}",
        }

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


@api.get("/output/{filename}")
async def serve_output(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    file_path = OUTPUT_DIR / safe_name
    if not file_path.exists() or file_path.suffix.lower() != ".html":
        raise HTTPException(status_code=404, detail="Generated webpage not found.")
    return FileResponse(file_path, media_type="text/html")


# Export as `app` so `uvicorn server:app --reload` works cleanly.
app = api
