"""Google ADK resumable SequentialAgent workflow with a Human-in-the-Loop gate.

Workflow steps:
  1. writer_agent (LlmAgent): Writes a ~200-word essay on why Roger Federer is
     the greatest tennis player in history -> saves to session.state["draft_document"].
  2. human_review_agent (BaseAgent): Pauses the SequentialAgent invocation via
     ADK's native long-running tool interrupt mechanism so a human can either
     Approve the draft or Edit it in a document editor and click Done ->
     saves the verbatim approved/edited text to session.state["final_document"].
  3. webpage_agent (LlmAgent): Reads {final_document} from session.state and
     generates a complete, styled standalone HTML webpage -> saves to
     session.state["webpage_html"].
"""

from __future__ import annotations

import os
import uuid
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.genai import types
from typing_extensions import override

APP_NAME = "federer_workflow_app"
HUMAN_GATE_TOOL_NAME = "human_review_gate"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


class HumanReviewGateAgent(BaseAgent):
    """Deterministic ADK BaseAgent that pauses a resumable workflow for human review.

    On initial entry, emits a long-running FunctionCall event so ADK's
    SequentialAgent pauses the invocation and hands control back to the caller.
    When the caller resumes the same invocation_id with a matching
    FunctionResponse containing the human's decision and text, this agent
    commits `final_document` verbatim into `session.state` and completes so
    SequentialAgent automatically advances to the next sub-agent.
    """

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        # Check if we are resuming with the human's FunctionResponse.
        human_response = self._extract_human_response(ctx)

        if human_response is None:
            draft_document = ctx.session.state.get("draft_document", "")
            call_id = f"human-gate-{uuid.uuid4().hex[:8]}"

            # Emit an interrupt event with long_running_tool_ids set.
            # SequentialAgent sees ctx.should_pause_invocation(event) == True
            # and pauses cleanly before running webpage_agent.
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
                        "pending_call_id": call_id,
                    }
                ),
            )
            return

        # Resuming after human clicked Approve or Edit -> Done.
        draft_document = ctx.session.state.get("draft_document", "")
        final_document = str(
            human_response.get("final_document", draft_document)
        ).strip()
        edited = bool(human_response.get("edited", False))
        review_status = "edited" if edited else "approved"

        summary = (
            "Human edited the document and clicked Done. Forwarding modified text to webpage_agent."
            if edited
            else "Human approved the draft as-is. Forwarding text to webpage_agent."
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
        """Look for the FunctionResponse sent when resuming this invocation."""
        if ctx.user_content and ctx.user_content.parts:
            for part in ctx.user_content.parts:
                fr = part.function_response
                if fr and fr.name == HUMAN_GATE_TOOL_NAME and isinstance(fr.response, dict):
                    return fr.response
        return None


def create_workflow_app(model: str | None = None) -> tuple[App, SequentialAgent, LlmAgent, HumanReviewGateAgent, LlmAgent]:
    """Build the ADK sub-agents, SequentialAgent orchestrator, and resumable App."""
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
        description="Pauses the workflow so a human can approve or edit the draft document before webpage generation.",
    )

    webpage_builder = LlmAgent(
        name="webpage_agent",
        model=chosen_model,
        description="Converts the human-approved document into a clean, styled standalone HTML web page.",
        instruction=(
            "You are an expert frontend web designer. Convert the following approved "
            "document into a polished, responsive, self-contained HTML5 web page with "
            "embedded CSS (no external JS dependencies; Google Fonts are optional).\n\n"
            "IMPORTANT RULES:\n"
            "1. Preserve ALL the content, arguments, wording, and any custom edits from "
            "the approved document faithfully—do NOT omit or rewrite the author's text.\n"
            "2. Choose an editorial visual theme, color palette, typography, and layout "
            "that fits the subject matter of the document.\n"
            "3. Return ONLY valid raw HTML starting with <!DOCTYPE html> and ending with "
            "</html>. Do NOT wrap the output in markdown code fences.\n\n"
            "APPROVED DOCUMENT:\n"
            "{final_document}"
        ),
        output_key="webpage_html",
    )

    pipeline = SequentialAgent(
        name="federer_content_pipeline",
        description=(
            "Orchestrates drafting a Roger Federer essay, pausing for human "
            "approval/editing, and turning the approved text into a web page."
        ),
        sub_agents=[writer, human_gate, webpage_builder],
    )

    adk_app = App(
        name=APP_NAME,
        root_agent=pipeline,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    return adk_app, pipeline, writer, human_gate, webpage_builder


app, root_agent, writer_agent, human_review_agent, webpage_agent = create_workflow_app()
