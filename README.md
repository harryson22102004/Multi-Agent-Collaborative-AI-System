# Multi-Agent Collaborative AI System

A LangGraph orchestration demo with four LLM-backed roles: planner, researcher, coder, and reviewer. The workflow creates a plan, produces a research summary, drafts an implementation proposal, and loops through review feedback for up to three review iterations.

## Architecture
- Planner: turns the task into ordered implementation steps.
- Researcher: summarizes design choices, risks, and implementation guidance.
- Coder: proposes an implementation with assumptions and edge cases.
- Reviewer: checks correctness, security, and testability.
- Orchestrator: connects the agents and enforces the retry limit.

## Run locally
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    uvicorn main:app --reload

Add OPENAI_API_KEY to your environment before running tasks. Health check: GET /health. Run a task: POST /run with JSON body {"task":"Design a rate-limited API"}. The API returns HTTP 503 if the key is missing.

## Tests
    pytest -q

Tests cover API health and configuration behavior plus review-routing and retry-limit logic. They do not make live LLM calls.

## Limitations
The coder agent generates a proposal; it does not execute arbitrary code, modify a repository, or deploy software. Research summaries are model-generated and should be independently checked.
