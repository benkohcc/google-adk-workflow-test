# Google ADK Workflow — Human-in-the-Loop POC

A lightweight proof-of-concept using **Google ADK (Python)** as the orchestrator for a 3-step sequential workflow with a human approval & document editing gate:

1. **`writer_agent` (`LlmAgent`)** — Writes a ~200-word essay explaining why Roger Federer is the greatest tennis player in history and saves it to `session.state["draft_document"]`.
2. **`human_review_agent` (`BaseAgent`)** — Pauses the resumable `SequentialAgent` invocation via ADK's `long_running_tool_ids` interrupt mechanism so a human can **Approve** the draft or **Edit** it in a document editor and click **Done**. Commits the verbatim text to `session.state["final_document"]`.
3. **`webpage_agent` (`LlmAgent`)** — Resumes automatically on the same ADK `invocation_id`, reads `{final_document}` from session state, generates a styled standalone HTML webpage, and saves it to `output/roger_federer.html`.

## Quick Start

1. **Configure your Gemini API key**:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=...
   ```

2. **Start the web app**:
   ```bash
   uv run uvicorn server:app --reload
   ```

3. **Open the UI**:
   Visit `http://127.0.0.1:8000` in your browser, click **Start Workflow**, and try both **Approve** and **Edit Document → Done**.

## Verify Offline (No API Key Needed)

Run the included ADK pause-and-resume smoke test:
```bash
uv run python test_workflow.py
```
