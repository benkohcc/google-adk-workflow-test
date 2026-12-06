"""Google ADK resumable SequentialAgent + ParallelAgent workflow with two HITL gates.

Workflow steps:
  1. writer_agent (LlmAgent): Writes a ~200-word essay on the user-provided topic
     -> saves to session.state["draft_document"].
  2. human_review_agent (BaseAgent): Gate 1 — pauses the SequentialAgent invocation
     so a human can Approve or Edit the draft document -> saves verbatim text to
     session.state["final_document"].
  3. multilingual_webpage_agents (ParallelAgent): Runs 3 LlmAgents concurrently:
       - webpage_agent_en -> session.state["webpage_html_en"] (English)
       - webpage_agent_fr -> session.state["webpage_html_fr"] (French)
       - webpage_agent_es -> session.state["webpage_html_es"] (Spanish)
  4. final_approval_agent (BaseAgent): Gate 2 — pauses after all 3 parallel HTML
     pages complete so a human can review and approve all 3 HTML artifacts ->
     saves decision to session.state["final_approval_status"].
"""

from __future__ import annotations

import os
import uuid
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.genai import types
from typing_extensions import override

APP_NAME = "federer_workflow_app"
HUMAN_GATE_TOOL_NAME = "human_review_gate"
FINAL_APPROVAL_TOOL_NAME = "final_html_approval_gate"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

LANGUAGES = [
    ("en", "English", "en"),
    ("fr", "French", "fr"),
    ("es", "Spanish", "es"),
]


class HumanReviewGateAgent(BaseAgent):
    """Gate 1: Pauses the workflow so a human can approve or edit the draft text."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        human_response = self._extract_human_response(ctx)

        if human_response is None:
            draft_document = ctx.session.state.get("draft_document", "")
            call_id = f"human-gate-{uuid.uuid4().hex[:8]}"

            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                long_running_tool_ids={call_id},
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id,
                                name=HUMAN_GATE_TOOL_NAME,
                                args={
                                    "gate": "draft_review",
                                    "draft_document": draft_document,
                                    "instructions": (
                                        "Review the draft document. Approve as-is "
                                        "or edit the text and click Done."
                                    ),
                                },
                            )
                        )
                    ],
                ),
                actions=EventActions(
                    state_delta={
                        "review_status": "awaiting_human",
                        "pending_gate": "draft_review",
                        "pending_call_id": call_id,
                    }
                ),
            )
            return

        draft_document = ctx.session.state.get("draft_document", "")
        final_document = str(
            human_response.get("final_document", draft_document)
        ).strip()
        edited = bool(human_response.get("edited", False))
        review_status = "edited" if edited else "approved"

        summary = (
            "Human edited the document and clicked Done. Forwarding modified text to parallel webpage agents (EN, FR, ES)."
            if edited
            else "Human approved the draft as-is. Forwarding text to parallel webpage agents (EN, FR, ES)."
        )

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part(text=summary)],
            ),
            actions=EventActions(
                state_delta={
                    "final_document": final_document,
                    "human_edited": edited,
                    "review_status": review_status,
                }
            ),
        )

    @staticmethod
    def _extract_human_response(ctx: InvocationContext) -> dict | None:
        if ctx.user_content and ctx.user_content.parts:
            for part in ctx.user_content.parts:
                fr = part.function_response
                if fr and fr.name == HUMAN_GATE_TOOL_NAME and isinstance(fr.response, dict):
                    return fr.response
        return None


class FinalApprovalGateAgent(BaseAgent):
    """Gate 2: Pauses after all 3 parallel HTML pages finish so a human can approve them."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        approval_response = self._extract_approval_response(ctx)

        if approval_response is None:
            call_id = f"final-gate-{uuid.uuid4().hex[:8]}"
            available_langs = [
                code
                for code, _, _ in LANGUAGES
                if ctx.session.state.get(f"webpage_html_{code}")
            ]

            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                long_running_tool_ids={call_id},
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id,
                                name=FINAL_APPROVAL_TOOL_NAME,
                                args={
                                    "gate": "final_html_approval",
                                    "languages": available_langs,
                                    "instructions": (
                                        "Review all 3 generated HTML pages (English, French, Spanish) "
                                        "and click Approve All 3 HTML Artifacts to finalize."
                                    ),
                                },
                            )
                        )
                    ],
                ),
                actions=EventActions(
                    state_delta={
                        "final_approval_status": "awaiting_final_approval",
                        "pending_gate": "final_html_approval",
                        "pending_call_id": call_id,
                    }
                ),
            )
            return

        approved = bool(approval_response.get("approved", True))
        approval_note = str(approval_response.get("note", "")).strip()
        status = "approved" if approved else "rejected"
        summary = (
            "Human approved all 3 HTML artifacts (English, French, Spanish). Workflow complete."
            if approved
            else "Human did not approve the HTML artifacts."
        )

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part(text=summary)],
            ),
            actions=EventActions(
                state_delta={
                    "final_approval_status": status,
                    "final_approval_note": approval_note,
                    "approved_languages": ["en", "fr", "es"] if approved else [],
                    "pending_gate": None,
                }
            ),
        )

    @staticmethod
    def _extract_approval_response(ctx: InvocationContext) -> dict | None:
        if ctx.user_content and ctx.user_content.parts:
            for part in ctx.user_content.parts:
                fr = part.function_response
                if fr and fr.name == FINAL_APPROVAL_TOOL_NAME and isinstance(fr.response, dict):
                    return fr.response
        return None


def _build_language_webpage_agent(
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
        description=f"Converts the human-approved document into a styled standalone {language_name} HTML5 web page.",
        instruction=(
            f"You are an expert frontend web designer and fluent {language_name} editor. "
            f"Convert the following approved document into a polished, responsive, "
            f"self-contained HTML5 web page in {language_name} (<html lang=\"{html_lang}\">) "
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


def create_workflow_app(
    model: str | None = None,
    start_step: int = 1,
) -> tuple[
    App,
    SequentialAgent,
    LlmAgent,
    HumanReviewGateAgent,
    ParallelAgent,
    FinalApprovalGateAgent,
]:
    """Build the ADK sub-agents, SequentialAgent + ParallelAgent orchestrator, and resumable App.

    Args:
        model: Optional Gemini model name override.
        start_step: 1-based step index to start the SequentialAgent from (1=writer,
            2=human_review_agent, 3=multilingual_webpage_agents). Used when rewinding
            to an earlier step so all subsequent steps re-run and overwrite state.
    """
    if start_step not in (1, 2, 3):
        raise ValueError(f"start_step must be 1, 2, or 3 (got {start_step})")

    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    writer = LlmAgent(
        name="writer_agent",
        model=chosen_model,
        description="Writes a concise ~200-word essay on the user-provided topic.",
        instruction=(
            "You are an expert journalist and essayist. Write a well-crafted, compelling "
            "short document of approximately 200 words (aim for 185 to 215 words) "
            "about the topic provided by the user. "
            "Include a short title on the first line, followed by 2-3 clear paragraphs. "
            "Return ONLY the plain text document (no markdown code fences, no preamble, no word count note)."
        ),
        output_key="draft_document",
    )

    human_gate = HumanReviewGateAgent(
        name="human_review_agent",
        description="Gate 1: Pauses the workflow so a human can approve or edit the draft document before parallel webpage generation.",
    )

    parallel_webpages = ParallelAgent(
        name="multilingual_webpage_agents",
        description="Runs 3 webpage sub-agents in parallel to create English, French, and Spanish HTML pages.",
        sub_agents=[
            _build_language_webpage_agent(chosen_model, code, lang_name, html_lang)
            for code, lang_name, html_lang in LANGUAGES
        ],
    )

    final_gate = FinalApprovalGateAgent(
        name="final_approval_agent",
        description="Gate 2: Pauses after all 3 HTML pages complete so a human can approve all 3 artifacts.",
    )

    all_steps = [writer, human_gate, parallel_webpages, final_gate]
    selected_steps = all_steps[start_step - 1 :]

    pipeline = SequentialAgent(
        name="federer_content_pipeline",
        description=(
            "Orchestrates drafting an essay, Gate 1 human review/edit, parallel "
            "EN/FR/ES webpage generation, and Gate 2 final approval of all 3 HTML artifacts."
        ),
        sub_agents=selected_steps,
    )

    adk_app = App(
        name=APP_NAME,
        root_agent=pipeline,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    return adk_app, pipeline, writer, human_gate, parallel_webpages, final_gate


(
    app,
    root_agent,
    writer_agent,
    human_review_agent,
    multilingual_webpage_agents,
    final_approval_agent,
) = create_workflow_app()
