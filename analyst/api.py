"""FastAPI service exposing /research, /runs/{run_id}, and /health endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analyst.config import Settings
from analyst.guardrails import InputValidationError, validate_company_name
from analyst.graph import run_analysis
from analyst.tracing import load_trace

app = FastAPI(
    title="AI Analyst Crew API",
    version="0.1.0",
    description="Multi-agent company research system with critic loop, guardrails, and tracing.",
)


class ResearchRequest(BaseModel):
    company: str = Field(..., description="Target company name (2-80 chars).")
    provider: str | None = Field(
        default=None, description="Optional LLM provider override: groq | gemini | ollama | mock"
    )
    model: str | None = Field(default=None, description="Optional model name override.")
    max_revisions: int | None = Field(default=None, ge=0, le=5)


class ResearchResponse(BaseModel):
    run_id: str
    company: str
    status: str
    report: str
    critique: dict[str, Any]
    trace_summary: dict[str, Any]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest) -> ResearchResponse:
    """Run the LangGraph multi-agent analyst pipeline for a company."""
    try:
        clean_company = validate_company_name(req.company)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    overrides: dict[str, Any] = {}
    if req.max_revisions is not None:
        overrides["max_revisions"] = req.max_revisions

    try:
        settings = Settings.from_env(provider=req.provider, model=req.model, **overrides)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = run_analysis(clean_company, settings=settings, save_trace=True)
    state = result["state"]
    return ResearchResponse(
        run_id=result["run_id"],
        company=state["company"],
        status=state["status"],
        report=state["report"],
        critique=state["critique"],
        trace_summary=result["trace_summary"],
    )


@app.get("/runs/{run_id}")
def get_run_trace(run_id: str) -> dict[str, Any]:
    """Fetch a previously saved run trace JSON from disk."""
    settings = Settings.from_env()
    try:
        return load_trace(run_id=run_id, runs_dir=settings.runs_dir)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
