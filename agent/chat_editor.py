"""Standalone Google ADK LlmAgent wrappers for Gate 1 & Gate 2 conversational editing.

Running the revision chats through ADK `LlmAgent`s makes it trivial to attach
Python tools, Google Search grounding, or MCP toolsets (`McpToolset`) while
keeping the chat editor decoupled from the outer workflow engine.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types

CHAT_EDITOR_APP_NAME = "chat_editor_assistant"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def count_words(text: str) -> dict[str, int]:
    """Count words and characters in a draft so the editor can hit exact length targets."""
    words = len(text.split())
    return {"word_count": words, "char_count": len(text)}


# Built-in Google Search grounding tool (add extra Python tools or McpToolset as needed):
DRAFT_EDITOR_TOOLS: list[Any] = [google_search]
HTML_EDITOR_TOOLS: list[Any] = [google_search]


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: extract first JSON object if the model added brief surrounding prose.
        obj_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if obj_match:
            return json.loads(obj_match.group(0))
        raise


def _format_history(history: list[dict[str, str]]) -> str:
    lines = []
    for turn in history[-8:]:
        role = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {turn.get('text', '')}")
    return "\n".join(lines) if lines else "(first message)"


async def _run_ephemeral_agent(agent: LlmAgent, user_prompt: str) -> str:
    """Execute an ADK LlmAgent in an ephemeral session and return its final text."""
    sessions = InMemorySessionService()
    runner = Runner(
        agent=agent,
        app_name=CHAT_EDITOR_APP_NAME,
        session_service=sessions,
    )
    sid = f"edit-{uuid.uuid4().hex[:8]}"
    await sessions.create_session(
        app_name=CHAT_EDITOR_APP_NAME, user_id="editor_user", session_id=sid
    )

    final_text = ""
    async for event in runner.run_async(
        user_id="editor_user",
        session_id=sid,
        new_message=types.Content(role="user", parts=[types.Part(text=user_prompt)]),
    ):
        if event.content and event.content.parts:
            chunks = [p.text for p in event.content.parts if getattr(p, "text", None)]
            if chunks:
                final_text = "".join(chunks)
    return final_text.strip()


async def run_draft_editor_chat(
    *,
    message: str,
    current_content: str,
    history: list[dict[str, str]],
    model: str | None = None,
) -> tuple[str, str]:
    """Run the ADK Draft Editor LlmAgent for Human Gate 1."""
    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    agent = LlmAgent(
        name="ai_editor_agent",
        model=chosen_model,
        description="Conversational editorial assistant that revises drafts at Human Gate 1.",
        instruction=(
            "You are a helpful editorial assistant collaborating with a human reviewer "
            "at Human Gate 1 of a document workflow. Use google_search whenever the user "
            "asks you to look up facts, stats, dates, or recent information.\n"
            "Apply the user's requested changes to the CURRENT DOCUMENT.\n"
            "Your final response MUST be ONLY a valid JSON object (no markdown fences, no extra prose) "
            "with exactly two keys:\n"
            '  "reply": a concise 1-2 sentence explanation of the changes you made,\n'
            '  "updated_content": the complete updated plain-text document.'
        ),
        tools=DRAFT_EDITOR_TOOLS,
    )

    prompt = (
        f"CONVERSATION HISTORY:\n{_format_history(history)}\n\n"
        f"CURRENT DOCUMENT:\n{current_content}\n\n"
        f"USER REQUEST:\n{message}"
    )
    raw = await _run_ephemeral_agent(agent, prompt)
    parsed = _parse_json_response(raw)
    reply = str(parsed.get("reply") or "Updated the document.").strip()
    updated_content = str(parsed.get("updated_content") or current_content).strip()
    return reply, updated_content


async def run_html_editor_chat(
    *,
    message: str,
    current_html: str,
    language_name: str,
    html_lang: str,
    history: list[dict[str, str]],
    model: str | None = None,
) -> tuple[str, str]:
    """Run the ADK Web Designer LlmAgent for Human Gate 2."""
    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    agent = LlmAgent(
        name=f"ai_designer_agent_{html_lang}",
        model=chosen_model,
        description=f"Conversational web designer refining a {language_name} HTML5 page at Human Gate 2.",
        instruction=(
            f"You are an expert frontend web designer and fluent {language_name} editor "
            f'helping a human reviewer refine a standalone HTML5 page (<html lang="{html_lang}">) '
            "at Human Gate 2. Use google_search if the user asks to verify or add factual details.\n"
            f"Apply the user's requested changes while keeping all text in {language_name}.\n"
            "Your final response MUST be ONLY a valid JSON object (no markdown fences, no extra prose) "
            "with exactly two keys:\n"
            '  "reply": a concise 1-2 sentence summary of what you updated,\n'
            '  "updated_html": the complete updated standalone HTML5 document starting with '
            "<!DOCTYPE html> and ending with </html>."
        ),
        tools=HTML_EDITOR_TOOLS,
    )

    prompt = (
        f"CONVERSATION HISTORY:\n{_format_history(history)}\n\n"
        f"CURRENT HTML ({language_name}):\n{current_html}\n\n"
        f"USER REQUEST:\n{message}"
    )
    raw = await _run_ephemeral_agent(agent, prompt)
    parsed = _parse_json_response(raw)
    reply = str(parsed.get("reply") or f"Updated {language_name} webpage.").strip()
    updated_html = str(parsed.get("updated_html") or current_html).strip()
    return reply, updated_html


__all__ = [
    "DRAFT_EDITOR_TOOLS",
    "HTML_EDITOR_TOOLS",
    "count_words",
    "run_draft_editor_chat",
    "run_html_editor_chat",
]
