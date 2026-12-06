"""Google ADK 2.x graph-based Workflow implementation (`google.adk.workflow.Workflow`).

Demonstrates ADK 2.x's next-generation graph orchestrator side-by-side with
ADK v1 (`SequentialAgent`/`ParallelAgent`) and LangGraph:
  - Explicit graph with `Workflow`, `START`, `Edge(..., route=...)`, and `JoinNode`
  - Native HITL pausing via `RequestInput` + `rerun_on_resume=True` + `ctx.resume_inputs`
  - Native in-graph rewind loops (`route="rewind_step1"`, `route="rewind_step2"`,
    `route="rerun_step3"`) on ONE single `invocation_id` — no sliced sub-pipelines!
"""

from __future__ import annotations

import os
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.events import Event, EventActions
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Edge, JoinNode, START, Workflow, node

ADK2_APP_NAME = "federer_adk2_workflow_app"
GATE1_INTERRUPT_ID = "adk2_gate1_review"
GATE2_INTERRUPT_ID = "adk2_gate2_approval"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

LANGUAGES = [
    ("en", "English", "en"),
    ("fr", "French", "fr"),
    ("es", "Spanish", "es"),
]


def _build_adk2_language_agent(
    model: str, code: str, language_name: str, html_lang: str
) -> LlmAgent:
    language_rule = (
        "Keep the exact English wording, arguments, and any custom edits from the approved document."
        if code == "en"
        else (
            f"Translate ALL of the approved document accurately and naturally into {language_name} "
            f"(including the title, headings, paragraphs, and any custom edits from the human—do NOT omit anything)."
        )
    )
    return LlmAgent(
        name=f"webpage_agent_{code}",
        model=model,
        description=f"Converts the approved document into a styled {language_name} HTML5 page.",
        instruction=(
            f"You are an expert frontend web designer and fluent {language_name} editor. "
            f"Convert the following approved document into a polished, responsive, "
            f'self-contained HTML5 web page in {language_name} (<html lang="{html_lang}">) '
            f"with embedded CSS (no external JS dependencies; Google Fonts are optional).\n\n"
            "IMPORTANT RULES:\n"
            f"1. {language_rule}\n"
            f"2. Include a subtle language badge in the header showing '{language_name}' and "
            "choose an editorial visual theme, color palette, typography, and layout that fits the subject matter.\n"
            "3. Return ONLY valid raw HTML starting with <!DOCTYPE html> and ending with "
            "</html>. Do NOT wrap the output in markdown code fences.\n\n"
            "APPROVED DOCUMENT:\n"
            "{final_document}"
        ),
        output_key=f"webpage_html_{code}",
    )


def create_adk2_workflow(
    model: str | None = None,
    *,
    writer_node_override: Any | None = None,
    webpage_nodes_override: dict[str, Any] | None = None,
) -> tuple[Workflow, str]:
    """Build the ADK 2.x graph-based Workflow with native parallel JoinNode & rewind routes."""
    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    if writer_node_override is not None:
        writer = node(writer_node_override, name="writer_agent")
    else:
        writer = node(
            LlmAgent(
                name="writer_agent",
                model=chosen_model,
                description="Writes a concise ~200-word essay on the user-provided topic.",
                instruction=(
                    "You are an expert journalist and essayist. Write a well-crafted, compelling "
                    "short document of approximately 200 words (aim for 185 to 215 words) "
                    "about the following topic: {topic}\n\n"
                    "Include a short title on the first line, followed by 2-3 clear paragraphs. "
                    "Return ONLY the plain text document (no markdown code fences, no preamble, no word count note)."
                ),
                output_key="draft_document",
            )
        )

    @node(name="human_review_agent", rerun_on_resume=True)
    def human_gate_1(ctx: Context):
        """Gate 1: Pause via RequestInput; route to parallel pages or rewind to Step 1."""
        response = (ctx.resume_inputs or {}).get(GATE1_INTERRUPT_ID)
        draft = str(ctx.state.get("draft_document", "")).strip()

        if response is None:
            ctx.state["review_status"] = "awaiting_human"
            ctx.state["pending_gate"] = "draft_review"
            return RequestInput(
                interrupt_id=GATE1_INTERRUPT_ID,
                message="Review the draft document. Approve, edit, or rewind to Step 1.",
                payload={"gate": "draft_review", "draft_document": draft},
            )

        action = str(response.get("action", "approve"))
        if action == "rewind_step1":
            new_topic = str(response.get("topic") or ctx.state.get("topic", "")).strip()
            return Event(
                output={"action": "rewind_step1", "topic": new_topic},
                actions=EventActions(
                    route="rewind_step1",
                    state_delta={
                        "topic": new_topic,
                        "review_status": "rewound_to_step1",
                    },
                ),
            )

        final_doc = str(response.get("final_document", draft)).strip()
        edited = bool(response.get("edited", False))
        return Event(
            output={"final_document": final_doc, "edited": edited},
            actions=EventActions(
                route="approve",
                state_delta={
                    "final_document": final_doc,
                    "human_edited": edited,
                    "review_status": "edited" if edited else "approved",
                },
            ),
        )

    webpage_nodes: dict[str, Any] = {}
    for code, lang_name, html_lang in LANGUAGES:
        if webpage_nodes_override and code in webpage_nodes_override:
            webpage_nodes[code] = node(
                webpage_nodes_override[code], name=f"webpage_agent_{code}"
            )
        else:
            webpage_nodes[code] = node(
                _build_adk2_language_agent(chosen_model, code, lang_name, html_lang)
            )

    join_pages = JoinNode(name="join_multilingual_pages")

    @node(name="final_approval_agent", rerun_on_resume=True)
    def final_gate_2(ctx: Context):
        """Gate 2: Pause via RequestInput; approve all 3 pages or route back to Step 2 / Step 3."""
        response = (ctx.resume_inputs or {}).get(GATE2_INTERRUPT_ID)

        if response is None:
            ctx.state["final_approval_status"] = "awaiting_final_approval"
            ctx.state["pending_gate"] = "final_html_approval"
            return RequestInput(
                interrupt_id=GATE2_INTERRUPT_ID,
                message="Review all 3 generated HTML pages (EN, FR, ES) and approve or rewind.",
                payload={"gate": "final_html_approval", "languages": ["en", "fr", "es"]},
            )

        action = str(response.get("action", "approve"))
        if action == "rewind_step2":
            # Pre-populate Gate 1 with the user's last submitted final_document!
            prepopulated = str(
                ctx.state.get("final_document") or ctx.state.get("draft_document") or ""
            ).strip()
            return Event(
                output={"action": "rewind_step2"},
                actions=EventActions(
                    route="rewind_step2",
                    state_delta={
                        "draft_document": prepopulated,
                        "final_approval_status": None,
                        "approved_languages": [],
                    },
                ),
            )

        if action == "rerun_step3":
            return Event(
                output={"action": "rerun_step3"},
                actions=EventActions(
                    route="rerun_step3",
                    state_delta={
                        "final_approval_status": None,
                        "approved_languages": [],
                    },
                ),
            )

        if action == "rewind_step1":
            new_topic = str(response.get("topic") or ctx.state.get("topic", "")).strip()
            return Event(
                output={"action": "rewind_step1", "topic": new_topic},
                actions=EventActions(
                    route="rewind_step1",
                    state_delta={
                        "topic": new_topic,
                        "final_approval_status": None,
                        "approved_languages": [],
                    },
                ),
            )

        approved = bool(response.get("approved", True))
        note = str(response.get("note", "")).strip()
        return Event(
            output={"approved": approved, "note": note},
            actions=EventActions(
                route="approve",
                state_delta={
                    "final_approval_status": "approved" if approved else "rejected",
                    "final_approval_note": note,
                    "approved_languages": ["en", "fr", "es"] if approved else [],
                    "pending_gate": None,
                },
            ),
        )

    edges = [
        Edge(from_node=START, to_node=writer),
        Edge(from_node=writer, to_node=human_gate_1),
        # Gate 1 routes: approve -> 3 parallel webpage agents, or rewind -> writer
        Edge(from_node=human_gate_1, to_node=writer, route="rewind_step1"),
        Edge(from_node=human_gate_1, to_node=webpage_nodes["en"], route="approve"),
        Edge(from_node=human_gate_1, to_node=webpage_nodes["fr"], route="approve"),
        Edge(from_node=human_gate_1, to_node=webpage_nodes["es"], route="approve"),
        # Parallel fan-in via JoinNode (handles loop re-runs natively!)
        Edge(from_node=webpage_nodes["en"], to_node=join_pages),
        Edge(from_node=webpage_nodes["fr"], to_node=join_pages),
        Edge(from_node=webpage_nodes["es"], to_node=join_pages),
        Edge(from_node=join_pages, to_node=final_gate_2),
        # Gate 2 native rewind routes (no sub-pipelines needed!)
        Edge(from_node=final_gate_2, to_node=writer, route="rewind_step1"),
        Edge(from_node=final_gate_2, to_node=human_gate_1, route="rewind_step2"),
        Edge(from_node=final_gate_2, to_node=webpage_nodes["en"], route="rerun_step3"),
        Edge(from_node=final_gate_2, to_node=webpage_nodes["fr"], route="rerun_step3"),
        Edge(from_node=final_gate_2, to_node=webpage_nodes["es"], route="rerun_step3"),
    ]

    wf = Workflow(
        name="multilingual_adk2_workflow",
        description=(
            "ADK 2.x graph-based Workflow with RequestInput HITL gates, "
            "JoinNode parallel fan-in, and native routed rewind loops."
        ),
        edges=edges,
    )
    return wf, chosen_model


__all__ = [
    "ADK2_APP_NAME",
    "GATE1_INTERRUPT_ID",
    "GATE2_INTERRUPT_ID",
    "create_adk2_workflow",
]
