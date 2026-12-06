"""LangGraph implementation of the identical 4-step parallel + 2-gate HITL workflow.

Designed to sit side-by-side with `agent/workflow.py` (Google ADK) so you can toggle
between both engines in the same UI and compare:
  - StateGraph + TypedDict state vs. SequentialAgent + ParallelAgent + session.state
  - interrupt() + Command(resume=...) vs. long_running_tool_ids + FunctionResponse
  - Native checkpoint time-travel (get_state_history + fork from checkpoint_id) vs.
    ADK sub-pipeline start_step + manual state_delta clearing
"""

from __future__ import annotations

import os
from typing import Any, Awaitable, Callable, TypedDict

from google import genai
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

LANGUAGES = [
    ("en", "English", "en"),
    ("fr", "French", "fr"),
    ("es", "Spanish", "es"),
]


class WorkflowState(TypedDict, total=False):
    topic: str
    draft_document: str
    final_document: str
    human_edited: bool
    review_status: str
    webpage_html_en: str
    webpage_html_fr: str
    webpage_html_es: str
    final_approval_status: str
    final_approval_note: str
    approved_languages: list[str]


async def _default_gemini_call(prompt: str, model: str) -> str:
    """Call Gemini using google-genai (same SDK & API key used by Google ADK)."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    response = await client.aio.models.generate_content(
        model=model,
        contents=prompt,
    )
    return (response.text or "").strip()


def create_langgraph_workflow(
    model: str | None = None,
    llm_call: Callable[[str, str], Awaitable[str]] | None = None,
):
    """Compile the 4-step LangGraph StateGraph with MemorySaver checkpointing."""
    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    generate = llm_call or _default_gemini_call

    async def writer_node(state: WorkflowState) -> dict[str, Any]:
        topic = state.get("topic", "Why Roger Federer is the greatest tennis player in history")
        prompt = (
            "You are an expert journalist and essayist. Write a well-crafted, compelling "
            "short document of approximately 200 words (aim for 185 to 215 words) "
            f"about the following topic: {topic}\n\n"
            "Include a short title on the first line, followed by 2-3 clear paragraphs. "
            "Return ONLY the plain text document (no markdown code fences, no preamble, no word count note)."
        )
        draft = await generate(prompt, chosen_model)
        return {"draft_document": draft}

    def human_gate_1(state: WorkflowState) -> dict[str, Any]:
        # Native LangGraph HITL pause: saves checkpoint and yields payload to caller.
        draft = state.get("draft_document", "")
        decision = interrupt(
            {
                "gate": "draft_review",
                "draft_document": draft,
                "instructions": "Review the draft document. Approve as-is or edit and click Done.",
            }
        )
        final_doc = str(decision.get("final_document", draft)).strip()
        edited = bool(decision.get("edited", False))
        return {
            "final_document": final_doc,
            "human_edited": edited,
            "review_status": "edited" if edited else "approved",
        }

    def _make_webpage_node(code: str, lang_name: str, html_lang: str):
        async def webpage_node(state: WorkflowState) -> dict[str, Any]:
            final_doc = state.get("final_document", "")
            language_rule = (
                "Keep the exact English wording, arguments, and any custom edits from the approved document."
                if code == "en"
                else (
                    f"Translate ALL of the approved document accurately and naturally into {lang_name} "
                    f"(including the title, headings, paragraphs, and any custom edits from the human—do NOT omit anything)."
                )
            )
            prompt = (
                f"You are an expert frontend web designer and fluent {lang_name} editor. "
                f"Convert the following approved document into a polished, responsive, "
                f'self-contained HTML5 web page in {lang_name} (<html lang="{html_lang}">) '
                f"with embedded CSS (no external JS dependencies; Google Fonts are optional).\n\n"
                "IMPORTANT RULES:\n"
                f"1. {language_rule}\n"
                f"2. Include a subtle language badge in the header showing '{lang_name}' and "
                "choose an editorial visual theme, color palette, typography, and layout that fits the subject matter.\n"
                "3. Return ONLY valid raw HTML starting with <!DOCTYPE html> and ending with "
                "</html>. Do NOT wrap the output in markdown code fences.\n\n"
                f"APPROVED DOCUMENT:\n{final_doc}"
            )
            html = await generate(prompt, chosen_model)
            return {f"webpage_html_{code}": html}

        webpage_node.__name__ = f"webpage_agent_{code}"
        return webpage_node

    def final_approval_gate(state: WorkflowState) -> dict[str, Any]:
        # Second native LangGraph HITL pause after all 3 parallel nodes converge.
        decision = interrupt(
            {
                "gate": "final_html_approval",
                "languages": ["en", "fr", "es"],
                "instructions": "Review all 3 generated HTML pages (EN, FR, ES) and approve.",
            }
        )
        approved = bool(decision.get("approved", True))
        note = str(decision.get("note", "")).strip()
        return {
            "final_approval_status": "approved" if approved else "rejected",
            "final_approval_note": note,
            "approved_languages": ["en", "fr", "es"] if approved else [],
        }

    builder = StateGraph(WorkflowState)
    builder.add_node("writer_agent", writer_node)
    builder.add_node("human_review_agent", human_gate_1)
    for code, lang_name, html_lang in LANGUAGES:
        builder.add_node(
            f"webpage_agent_{code}",
            _make_webpage_node(code, lang_name, html_lang),
        )
    builder.add_node("final_approval_agent", final_approval_gate)

    # Sequential -> Parallel fan-out -> Fan-in -> Gate 2
    builder.add_edge(START, "writer_agent")
    builder.add_edge("writer_agent", "human_review_agent")
    for code, _, _ in LANGUAGES:
        builder.add_edge("human_review_agent", f"webpage_agent_{code}")
        builder.add_edge(f"webpage_agent_{code}", "final_approval_agent")
    builder.add_edge("final_approval_agent", END)

    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    return graph, checkpointer, chosen_model


async def get_langgraph_checkpoint_trace(graph, thread_id: str) -> list[dict[str, Any]]:
    """Return a chronological summary of LangGraph checkpoints for the UI inspector."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshots = [s async for s in graph.aget_state_history(config)]
    trace: list[dict[str, Any]] = []
    for snap in reversed(snapshots):
        cfg = snap.config.get("configurable", {})
        parent_cfg = (snap.parent_config or {}).get("configurable", {})
        meta = snap.metadata or {}
        writes = meta.get("writes") or {}
        trace.append(
            {
                "engine": "langgraph",
                "step": meta.get("step"),
                "source": meta.get("source"),
                "checkpoint_id": cfg.get("checkpoint_id"),
                "parent_checkpoint_id": parent_cfg.get("checkpoint_id"),
                "next_nodes": list(snap.next or []),
                "writes_from": list(writes.keys()) if isinstance(writes, dict) else [],
                "state_keys": sorted(k for k, v in (snap.values or {}).items() if v is not None),
            }
        )
    return trace


__all__ = [
    "Command",
    "WorkflowState",
    "create_langgraph_workflow",
    "get_langgraph_checkpoint_trace",
]
