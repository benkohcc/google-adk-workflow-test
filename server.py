"""FastAPI server wrapping the Google ADK resumable SequentialAgent workflow."""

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

# Load .env before importing/creating the ADK workflow so GEMINI_API_KEY and GEMINI_MODEL are available.
load_dotenv()

from agent.workflow import (  # noqa: E402
    APP_NAME,
    DEFAULT_MODEL,
    HUMAN_GATE_TOOL_NAME,
    create_workflow_app,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

adk_app, _, writer_agent_instance, _, _ = create_workflow_app()
session_service = InMemorySessionService()
runner = Runner(app=adk_app, session_service=session_service)

# Tracks paused/completed workflow metadata keyed by session_id.
workflow_runs: dict[str, dict[str, Any]] = {}

api = FastAPI(title="Google ADK Human-in-the-Loop Workflow POC")


class StartWorkflowRequest(BaseModel):
    topic: str = "Why Roger Federer is the greatest tennis player in history"


class ResumeWorkflowRequest(BaseModel):
    session_id: str
    final_document: str
    edited: bool = False


def _strip_html_fences(raw_html: str) -> str:
    """Remove accidental markdown code fences if the LLM wrapped its HTML output."""
    text = raw_html.strip()
    match = re.match(r"^```(?:html)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _serialize_event(event: Any) -> dict[str, Any]:
    """Extract a concise, human-readable summary of an ADK Event for the UI inspector."""
    summary: dict[str, Any] = {
        "author": getattr(event, "author", "unknown"),
        "invocation_id": getattr(event, "invocation_id", None),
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
                if len(snippet) > 120:
                    snippet = snippet[:117] + "..."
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
    """Start Step 1 (writer_agent) and pause at Step 2 (human_review_agent)."""
    _require_api_key()

    user_id = "demo_user"
    session_id = f"sess-{uuid.uuid4().hex[:8]}"

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    events_log: list[dict[str, Any]] = []
    paused_invocation_id: str | None = None
    paused_call_id: str | None = None

    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")

    user_message = types.Content(
        role="user",
        parts=[
            types.Part(
                text=f"Write a ~200-word essay on the following topic: {topic}"
            )
        ],
    )

    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_message,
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
            detail="Workflow did not pause at the human review gate as expected.",
        )

    workflow_runs[session_id] = {
        "user_id": user_id,
        "invocation_id": paused_invocation_id,
        "call_id": paused_call_id,
        "topic": topic,
        "status": "awaiting_human",
        "events": events_log,
    }

    return {
        "session_id": session_id,
        "invocation_id": paused_invocation_id,
        "call_id": paused_call_id,
        "topic": topic,
        "status": "awaiting_human",
        "draft_document": draft_document,
        "state": {
            "draft_document": draft_document,
            "review_status": session.state.get("review_status"),
            "pending_call_id": session.state.get("pending_call_id"),
        },
        "events": events_log,
    }


@api.post("/api/workflow/resume")
async def resume_workflow(req: ResumeWorkflowRequest) -> dict[str, Any]:
    """Resume the paused ADK invocation_id with the human's approved or edited text."""
    _require_api_key()

    run_info = workflow_runs.get(req.session_id)
    if not run_info:
        raise HTTPException(status_code=404, detail="Workflow session not found.")
    if run_info["status"] != "awaiting_human":
        raise HTTPException(
            status_code=400,
            detail=f"Workflow session is already in status '{run_info['status']}'.",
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

    try:
        async for event in runner.run_async(
            user_id=run_info["user_id"],
            session_id=req.session_id,
            invocation_id=run_info["invocation_id"],
            new_message=resume_content,
        ):
            events_log.append(_serialize_event(event))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ADK resume error: {exc}") from exc

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=run_info["user_id"],
        session_id=req.session_id,
    )
    if session is None:
        raise HTTPException(status_code=500, detail="ADK session not found after resume.")

    raw_html = str(session.state.get("webpage_html", ""))
    clean_html = _strip_html_fences(raw_html)

    output_filename = f"page_{req.session_id}.html"
    output_path = OUTPUT_DIR / output_filename
    output_path.write_text(clean_html, encoding="utf-8")

    # Also update the canonical output/latest.html pointer.
    (OUTPUT_DIR / "latest.html").write_text(clean_html, encoding="utf-8")

    run_info["status"] = "completed"
    run_info["events"] = events_log

    return {
        "session_id": req.session_id,
        "invocation_id": run_info["invocation_id"],
        "status": "completed",
        "human_edited": bool(session.state.get("human_edited", req.edited)),
        "final_document": str(session.state.get("final_document", final_text)),
        "webpage_html": clean_html,
        "output_url": f"/output/{output_filename}",
        "state": {
            "draft_document": session.state.get("draft_document"),
            "final_document": session.state.get("final_document"),
            "human_edited": session.state.get("human_edited"),
            "review_status": session.state.get("review_status"),
            "webpage_html_length": len(clean_html),
        },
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
