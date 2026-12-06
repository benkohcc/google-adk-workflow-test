"""Smoke tests verifying Google ADK SequentialAgent pause & resume with HumanReviewGateAgent."""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from typing_extensions import override

from agent.workflow import (
    HUMAN_GATE_TOOL_NAME,
    HumanReviewGateAgent,
    create_workflow_app,
)


class StubWriterAgent(BaseAgent):
    """Deterministic stand-in for writer_agent so we can test ADK orchestration offline."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        draft = (
            "Why Roger Federer Is the Greatest Tennis Player in History\n\n"
            "Roger Federer combined effortless artistry with relentless dominance..."
        )
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text=draft)]),
            actions=EventActions(state_delta={"draft_document": draft}),
        )


class StubWebpageAgent(BaseAgent):
    """Deterministic stand-in for webpage_agent that reads {final_document} from state."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        final_doc = ctx.session.state.get("final_document", "")
        html = f"<!DOCTYPE html><html><body><article>{final_doc}</article></body></html>"
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text=html)]),
            actions=EventActions(state_delta={"webpage_html": html}),
        )


async def _run_resumable_test(*, edited: bool) -> None:
    pipeline = SequentialAgent(
        name="test_pipeline",
        sub_agents=[
            StubWriterAgent(name="writer_agent"),
            HumanReviewGateAgent(name="human_review_agent"),
            StubWebpageAgent(name="webpage_agent"),
        ],
    )
    adk_app = App(
        name="test_app",
        root_agent=pipeline,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    session_service = InMemorySessionService()
    runner = Runner(app=adk_app, session_service=session_service)

    user_id = "tester"
    session_id = f"sess-{'edit' if edited else 'approve'}"
    await session_service.create_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )

    # Phase 1: Start workflow -> must pause at human_review_agent BEFORE webpage_agent runs.
    authors_phase_1: list[str] = []
    paused_invocation_id: str | None = None
    paused_call_id: str | None = None

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text="Start")]),
    ):
        authors_phase_1.append(event.author)
        if event.long_running_tool_ids:
            paused_invocation_id = event.invocation_id
            for fc in event.get_function_calls():
                if fc.id in event.long_running_tool_ids:
                    paused_call_id = fc.id

    assert "writer_agent" in authors_phase_1, "writer_agent should have run"
    assert "human_review_agent" in authors_phase_1, "human_review_agent should have run"
    assert "webpage_agent" not in authors_phase_1, "webpage_agent MUST NOT run before human approval!"
    assert paused_invocation_id and paused_call_id, "Must capture invocation_id and call_id at pause"

    session = await session_service.get_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )
    assert session is not None
    draft = session.state["draft_document"]
    assert "Roger Federer" in draft
    assert session.state["review_status"] == "awaiting_human"

    # Phase 2: Resume the exact invocation_id with human approval or edited text.
    human_text = (
        draft + "\n\nCUSTOM HUMAN EDIT: His 8 Wimbledon titles remain iconic."
        if edited
        else draft
    )
    resume_msg = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=paused_call_id,
                    name=HUMAN_GATE_TOOL_NAME,
                    response={
                        "approved": True,
                        "edited": edited,
                        "final_document": human_text,
                    },
                )
            )
        ],
    )

    authors_phase_2: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=paused_invocation_id,
        new_message=resume_msg,
    ):
        authors_phase_2.append(event.author)

    assert "writer_agent" not in authors_phase_2, "writer_agent MUST NOT re-run on resume!"
    assert "human_review_agent" in authors_phase_2, "human_review_agent should complete on resume"
    assert "webpage_agent" in authors_phase_2, "webpage_agent should run after human approval"

    session = await session_service.get_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )
    assert session is not None
    assert session.state["final_document"] == human_text
    assert session.state["human_edited"] is edited
    assert session.state["review_status"] == ("edited" if edited else "approved")
    assert human_text in session.state["webpage_html"]


async def main() -> None:
    # 1. Verify production workflow app instantiation
    adk_app, pipeline, writer, human_gate, webpage = create_workflow_app()
    assert adk_app.resumability_config.is_resumable is True
    assert [a.name for a in pipeline.sub_agents] == [
        "writer_agent",
        "human_review_agent",
        "webpage_agent",
    ]

    # 2. Verify Approve path
    await _run_resumable_test(edited=False)
    print("PASS: Approve path (pause -> resume -> webpage_agent)")

    # 3. Verify Edit -> Done path
    await _run_resumable_test(edited=True)
    print("PASS: Edit -> Done path (pause -> resume with edits -> webpage_agent)")

    # 4. Verify FastAPI server imports cleanly
    import server  # noqa: F401

    print("PASS: FastAPI server imported cleanly")


if __name__ == "__main__":
    asyncio.run(main())
