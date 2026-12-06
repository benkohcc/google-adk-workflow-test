"""Smoke tests verifying Google ADK SequentialAgent + ParallelAgent with 2 HITL gates."""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from typing_extensions import override

from google.adk.agents.context import Context

from agent.adk2_workflow import (
    ADK2_APP_NAME,
    GATE1_INTERRUPT_ID,
    GATE2_INTERRUPT_ID,
    create_adk2_workflow,
)
from agent.langgraph_workflow import (
    Command,
    create_langgraph_workflow,
    get_langgraph_checkpoint_trace,
)
from agent.workflow import (
    FINAL_APPROVAL_TOOL_NAME,
    HUMAN_GATE_TOOL_NAME,
    FinalApprovalGateAgent,
    HumanReviewGateAgent,
    create_workflow_app,
)


class StubWriterAgent(BaseAgent):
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


class StubLangWebpageAgent(BaseAgent):
    lang_code: str

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        final_doc = ctx.session.state.get("final_document", "")
        html = (
            f'<!DOCTYPE html><html lang="{self.lang_code}">'
            f"<body><h1>[{self.lang_code.upper()}]</h1><article>{final_doc}</article></body></html>"
        )
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text=html)]),
            actions=EventActions(state_delta={f"webpage_html_{self.lang_code}": html}),
        )


async def _run_full_two_gate_test(*, edited: bool) -> None:
    parallel_pages = ParallelAgent(
        name="multilingual_webpage_agents",
        sub_agents=[
            StubLangWebpageAgent(name="webpage_agent_en", lang_code="en"),
            StubLangWebpageAgent(name="webpage_agent_fr", lang_code="fr"),
            StubLangWebpageAgent(name="webpage_agent_es", lang_code="es"),
        ],
    )
    pipeline = SequentialAgent(
        name="test_pipeline",
        sub_agents=[
            StubWriterAgent(name="writer_agent"),
            HumanReviewGateAgent(name="human_review_agent"),
            parallel_pages,
            FinalApprovalGateAgent(name="final_approval_agent"),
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

    # ------------------------------------------------------------------
    # Phase 1: Start -> runs writer_agent -> pauses at Gate 1
    # ------------------------------------------------------------------
    authors_1: list[str] = []
    invocation_id: str | None = None
    gate1_call_id: str | None = None

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text="Start")]),
    ):
        authors_1.append(event.author)
        if event.long_running_tool_ids:
            invocation_id = event.invocation_id
            for fc in event.get_function_calls():
                if fc.id in event.long_running_tool_ids:
                    gate1_call_id = fc.id

    assert "writer_agent" in authors_1
    assert "human_review_agent" in authors_1
    assert "webpage_agent_en" not in authors_1, "Parallel agents MUST NOT run before Gate 1!"
    assert "final_approval_agent" not in authors_1
    assert invocation_id and gate1_call_id

    session = await session_service.get_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )
    assert session is not None
    draft = session.state["draft_document"]

    # ------------------------------------------------------------------
    # Phase 2: Resume Gate 1 -> runs 3 parallel webpage agents -> pauses at Gate 2
    # ------------------------------------------------------------------
    human_text = (
        draft + "\n\nCUSTOM HUMAN EDIT: 8 Wimbledon titles!"
        if edited
        else draft
    )
    resume_gate1 = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=gate1_call_id,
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

    authors_2: list[str] = []
    gate2_call_id: str | None = None

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=invocation_id,
        new_message=resume_gate1,
    ):
        authors_2.append(event.author)
        if event.long_running_tool_ids:
            for fc in event.get_function_calls():
                if fc.id in event.long_running_tool_ids:
                    gate2_call_id = fc.id

    assert "writer_agent" not in authors_2, "writer_agent MUST NOT re-run!"
    assert "webpage_agent_en" in authors_2
    assert "webpage_agent_fr" in authors_2
    assert "webpage_agent_es" in authors_2
    assert "final_approval_agent" in authors_2
    assert gate2_call_id and gate2_call_id != gate1_call_id

    session = await session_service.get_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )
    assert session is not None
    assert session.state["final_document"] == human_text
    assert session.state["final_approval_status"] == "awaiting_final_approval"
    for code in ("en", "fr", "es"):
        assert human_text in session.state[f"webpage_html_{code}"]

    # ------------------------------------------------------------------
    # Phase 3: Resume Gate 2 -> approves all 3 HTML artifacts & completes
    # ------------------------------------------------------------------
    resume_gate2 = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=gate2_call_id,
                    name=FINAL_APPROVAL_TOOL_NAME,
                    response={"approved": True, "note": "Ship all 3!"},
                )
            )
        ],
    )

    authors_3: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=invocation_id,
        new_message=resume_gate2,
    ):
        authors_3.append(event.author)

    assert "writer_agent" not in authors_3
    assert "webpage_agent_en" not in authors_3, "Parallel agents MUST NOT re-run on Gate 2 resume!"
    assert "final_approval_agent" in authors_3

    session = await session_service.get_session(
        app_name="test_app", user_id=user_id, session_id=session_id
    )
    assert session is not None
    assert session.state["final_approval_status"] == "approved"
    assert session.state["approved_languages"] == ["en", "fr", "es"]
    assert session.state["final_approval_note"] == "Ship all 3!"


async def _run_rewind_overwrite_test() -> None:
    """Verify rewinding to Step 2 clears downstream state and overwrites all 3 pages on re-run."""
    session_service = InMemorySessionService()
    user_id = "tester"
    session_id = "sess-rewind"
    await session_service.create_session(
        app_name="test_rewind_app", user_id=user_id, session_id=session_id
    )

    def _make_runner(start_step: int) -> Runner:
        parallel_pages = ParallelAgent(
            name="multilingual_webpage_agents",
            sub_agents=[
                StubLangWebpageAgent(name="webpage_agent_en", lang_code="en"),
                StubLangWebpageAgent(name="webpage_agent_fr", lang_code="fr"),
                StubLangWebpageAgent(name="webpage_agent_es", lang_code="es"),
            ],
        )
        steps = [
            StubWriterAgent(name="writer_agent"),
            HumanReviewGateAgent(name="human_review_agent"),
            parallel_pages,
            FinalApprovalGateAgent(name="final_approval_agent"),
        ][start_step - 1 :]
        adk_app = App(
            name="test_rewind_app",
            root_agent=SequentialAgent(name="test_pipeline", sub_agents=steps),
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
        return Runner(app=adk_app, session_service=session_service)

    runner1 = _make_runner(1)
    runner2 = _make_runner(2)

    # First pass: Step 1 -> Gate 1 -> Step 3 -> Gate 2 -> Complete
    inv1 = call1 = None
    async for ev in runner1.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text="Start")]),
    ):
        if ev.long_running_tool_ids:
            inv1 = ev.invocation_id
            call1 = next(fc.id for fc in ev.get_function_calls() if fc.id in ev.long_running_tool_ids)

    call2 = None
    async for ev in runner1.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=inv1,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call1,
                        name=HUMAN_GATE_TOOL_NAME,
                        response={"approved": True, "edited": False, "final_document": "VERSION ONE"},
                    )
                )
            ],
        ),
    ):
        if ev.long_running_tool_ids:
            call2 = next(fc.id for fc in ev.get_function_calls() if fc.id in ev.long_running_tool_ids)

    async for _ in runner1.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=inv1,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call2,
                        name=FINAL_APPROVAL_TOOL_NAME,
                        response={"approved": True, "note": "v1 ok"},
                    )
                )
            ],
        ),
    ):
        pass

    sess = await session_service.get_session(app_name="test_rewind_app", user_id=user_id, session_id=session_id)
    assert sess and "VERSION ONE" in sess.state["webpage_html_en"]
    assert sess.state["final_approval_status"] == "approved"

    # Rewind to Step 2 -> must clear downstream pages & approval and pause at Gate 1
    inv_rw = call_rw1 = None
    async for ev in runner2.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text="Rewind to Step 2")]),
        state_delta={
            "final_document": None,
            "webpage_html_en": None,
            "webpage_html_fr": None,
            "webpage_html_es": None,
            "final_approval_status": None,
            "approved_languages": [],
        },
    ):
        if ev.long_running_tool_ids:
            inv_rw = ev.invocation_id
            call_rw1 = next(fc.id for fc in ev.get_function_calls() if fc.id in ev.long_running_tool_ids)

    sess = await session_service.get_session(app_name="test_rewind_app", user_id=user_id, session_id=session_id)
    assert sess and sess.state["webpage_html_en"] is None
    assert sess.state["final_approval_status"] is None

    # Progress forward again with VERSION TWO -> must overwrite all 3 pages & pause at Gate 2
    call_rw2 = None
    async for ev in runner2.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=inv_rw,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call_rw1,
                        name=HUMAN_GATE_TOOL_NAME,
                        response={"approved": True, "edited": True, "final_document": "VERSION TWO OVERWRITTEN"},
                    )
                )
            ],
        ),
    ):
        if ev.long_running_tool_ids:
            call_rw2 = next(fc.id for fc in ev.get_function_calls() if fc.id in ev.long_running_tool_ids)

    assert call_rw2 is not None
    sess = await session_service.get_session(app_name="test_rewind_app", user_id=user_id, session_id=session_id)
    assert sess is not None
    for code in ("en", "fr", "es"):
        assert "VERSION TWO OVERWRITTEN" in sess.state[f"webpage_html_{code}"]
        assert "VERSION ONE" not in sess.state[f"webpage_html_{code}"]
    assert sess.state["final_approval_status"] == "awaiting_final_approval"


async def _run_langgraph_full_and_timetravel_test() -> None:
    """Verify LangGraph 4-step parallel + 2-gate workflow and native checkpoint time-travel."""
    call_count = {"writer": 0, "pages": 0}

    async def fake_llm(prompt: str, model: str) -> str:
        if "APPROVED DOCUMENT:" in prompt:
            call_count["pages"] += 1
            doc = prompt.split("APPROVED DOCUMENT:\n", 1)[1].strip()
            lang = "fr" if "French" in prompt else ("es" if "Spanish" in prompt else "en")
            return f'<!DOCTYPE html><html lang="{lang}"><body>{doc}</body></html>'
        call_count["writer"] += 1
        return "Roger Federer Draft (LangGraph)"

    graph, _, _ = create_langgraph_workflow(llm_call=fake_llm)
    thread_id = "lg-test-1"
    cfg = {"configurable": {"thread_id": thread_id}}

    # 1. Start -> pauses at Gate 1
    await graph.ainvoke({"topic": "Roger Federer"}, config=cfg)
    snap = await graph.aget_state(cfg)
    assert snap.values["draft_document"] == "Roger Federer Draft (LangGraph)"
    assert tuple(snap.next) == ("human_review_agent",)
    assert "webpage_html_en" not in snap.values

    # 2. Resume Gate 1 -> runs 3 parallel webpage nodes -> pauses at Gate 2
    await graph.ainvoke(
        Command(resume={"final_document": "LG VERSION ONE", "edited": True}),
        config=cfg,
    )
    snap = await graph.aget_state(cfg)
    assert tuple(snap.next) == ("final_approval_agent",)
    assert call_count["pages"] == 3
    for code in ("en", "fr", "es"):
        assert "LG VERSION ONE" in snap.values[f"webpage_html_{code}"]

    # 3. Resume Gate 2 -> completes
    await graph.ainvoke(
        Command(resume={"approved": True, "note": "Ship LG v1"}),
        config=cfg,
    )
    snap = await graph.aget_state(cfg)
    assert snap.values["final_approval_status"] == "approved"
    assert snap.next == ()

    # 4. Native Time-Travel Rewind to Step 2 (pre-populates LG VERSION ONE, downstream absent!)
    history = [s async for s in graph.aget_state_history(cfg)]
    step2_snap = next(s for s in history if tuple(s.next or ()) == ("human_review_agent",))
    forked_cfg = await graph.aupdate_state(step2_snap.config, {"draft_document": "LG VERSION ONE"})
    await graph.ainvoke(None, config=forked_cfg)
    snap = await graph.aget_state(cfg)
    assert tuple(snap.next) == ("human_review_agent",)
    assert snap.values["draft_document"] == "LG VERSION ONE"
    assert "webpage_html_en" not in snap.values, "Historical checkpoint must not contain downstream HTML!"

    # 5. Progress forward from forked Step 2 with LG VERSION TWO -> overwrites all 3 pages
    await graph.ainvoke(
        Command(resume={"final_document": "LG VERSION TWO", "edited": True}),
        config=cfg,
    )
    snap = await graph.aget_state(cfg)
    assert tuple(snap.next) == ("final_approval_agent",)
    for code in ("en", "fr", "es"):
        assert "LG VERSION TWO" in snap.values[f"webpage_html_{code}"]
        assert "LG VERSION ONE" not in snap.values[f"webpage_html_{code}"]

    # 6. Native Time-Travel Rewind to Step 3 -> replays 3 parallel pages without re-running writer!
    history = [s async for s in graph.aget_state_history(cfg)]
    step3_snap = next(
        s for s in history if set(s.next or ()) == {"webpage_agent_en", "webpage_agent_fr", "webpage_agent_es"}
    )
    pages_before = call_count["pages"]
    await graph.ainvoke(None, config=step3_snap.config)
    assert call_count["pages"] == pages_before + 3
    assert call_count["writer"] == 1, "Writer must never re-run on Step 2/3 time-travel!"
    trace = await get_langgraph_checkpoint_trace(graph, thread_id)
    assert len(trace) >= 5


async def _run_adk2_workflow_and_native_rewind_test() -> None:
    """Verify ADK 2.x graph Workflow (JoinNode + RequestInput + native rewind routes)."""
    counts = {"writer": 0, "pages": 0}

    def stub_writer(ctx: Context):
        counts["writer"] += 1
        draft = f"ADK2 Draft on {ctx.state.get('topic')}"
        ctx.state["draft_document"] = draft
        return draft

    def make_stub_page(code: str):
        def fn(ctx: Context):
            counts["pages"] += 1
            html = f'<!DOCTYPE html><html lang="{code}"><body>{ctx.state["final_document"]}</body></html>'
            ctx.state[f"webpage_html_{code}"] = html
            return html

        return fn

    wf, _ = create_adk2_workflow(
        writer_node_override=stub_writer,
        webpage_nodes_override={c: make_stub_page(c) for c in ("en", "fr", "es")},
    )
    ss = InMemorySessionService()
    runner = Runner(node=wf, app_name=ADK2_APP_NAME, session_service=ss)
    await ss.create_session(app_name=ADK2_APP_NAME, user_id="u", session_id="adk2-s1")

    # 1. Start -> pauses at Gate 1
    inv_id = None
    async for ev in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        new_message=types.Content(role="user", parts=[types.Part(text="start")]),
        state_delta={"topic": "Roger Federer"},
    ):
        inv_id = ev.invocation_id or inv_id
    assert inv_id and counts["writer"] == 1 and counts["pages"] == 0

    # 2. Resume Gate 1 -> 3 parallel pages + JoinNode -> pauses at Gate 2
    async for _ in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=GATE1_INTERRUPT_ID,
                        name="adk_request_input",
                        response={"action": "approve", "final_document": "ADK2 V1", "edited": True},
                    )
                )
            ],
        ),
    ):
        pass
    assert counts["pages"] == 3

    # 3. Native route='rewind_step2' on the SAME invocation_id -> pre-populates ADK2 V1!
    async for _ in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=GATE2_INTERRUPT_ID,
                        name="adk_request_input",
                        response={"action": "rewind_step2"},
                    )
                )
            ],
        ),
    ):
        pass
    sess = await ss.get_session(app_name=ADK2_APP_NAME, user_id="u", session_id="adk2-s1")
    assert sess and sess.state["draft_document"] == "ADK2 V1"

    # 4. Resume Gate 1 with ADK2 V2 -> overwrites all 3 pages -> pauses at Gate 2
    async for _ in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=GATE1_INTERRUPT_ID,
                        name="adk_request_input",
                        response={"action": "approve", "final_document": "ADK2 V2", "edited": True},
                    )
                )
            ],
        ),
    ):
        pass
    sess = await ss.get_session(app_name=ADK2_APP_NAME, user_id="u", session_id="adk2-s1")
    assert sess and counts["pages"] == 6 and counts["writer"] == 1
    for code in ("en", "fr", "es"):
        assert "ADK2 V2" in sess.state[f"webpage_html_{code}"]
        assert "ADK2 V1" not in sess.state[f"webpage_html_{code}"]

    # 5. Native route='rerun_step3' -> re-runs 3 parallel pages -> pauses at Gate 2
    async for _ in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=GATE2_INTERRUPT_ID,
                        name="adk_request_input",
                        response={"action": "rerun_step3"},
                    )
                )
            ],
        ),
    ):
        pass
    assert counts["pages"] == 9 and counts["writer"] == 1

    # 6. Final approval on the SAME invocation_id
    async for _ in runner.run_async(
        user_id="u",
        session_id="adk2-s1",
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=GATE2_INTERRUPT_ID,
                        name="adk_request_input",
                        response={"action": "approve", "approved": True, "note": "Ship ADK2!"},
                    )
                )
            ],
        ),
    ):
        pass
    sess = await ss.get_session(app_name=ADK2_APP_NAME, user_id="u", session_id="adk2-s1")
    assert sess and sess.state["final_approval_status"] == "approved"
    assert sess.state["approved_languages"] == ["en", "fr", "es"]


async def main() -> None:
    adk_app, pipeline, writer, gate1, parallel, gate2 = create_workflow_app()
    assert adk_app.resumability_config.is_resumable is True
    assert [a.name for a in pipeline.sub_agents] == [
        "writer_agent",
        "human_review_agent",
        "multilingual_webpage_agents",
        "final_approval_agent",
    ]
    assert [a.name for a in parallel.sub_agents] == [
        "webpage_agent_en",
        "webpage_agent_fr",
        "webpage_agent_es",
    ]
    _, p2, *_ = create_workflow_app(start_step=2)
    assert [a.name for a in p2.sub_agents] == [
        "human_review_agent",
        "multilingual_webpage_agents",
        "final_approval_agent",
    ]
    _, p3, *_ = create_workflow_app(start_step=3)
    assert [a.name for a in p3.sub_agents] == [
        "multilingual_webpage_agents",
        "final_approval_agent",
    ]

    await _run_full_two_gate_test(edited=False)
    print("PASS: Approve path (Gate 1 -> 3 parallel EN/FR/ES -> Gate 2 approval)")

    await _run_full_two_gate_test(edited=True)
    print("PASS: Edit path (Gate 1 edits -> 3 parallel EN/FR/ES -> Gate 2 approval)")

    await _run_rewind_overwrite_test()
    print("PASS: ADK Rewind to Step 2 clears & overwrites all 3 HTML pages and requires Gate 2 re-approval")

    await _run_adk2_workflow_and_native_rewind_test()
    print("PASS: ADK 2.x Workflow (JoinNode + RequestInput + native rewind_step2 & rerun_step3 on 1 invocation_id)")

    await _run_langgraph_full_and_timetravel_test()
    print("PASS: LangGraph 4-step parallel + 2-gate + native checkpoint time-travel (Step 2 & Step 3)")

    import server  # noqa: F401

    print("PASS: FastAPI server imported cleanly")


if __name__ == "__main__":
    asyncio.run(main())
