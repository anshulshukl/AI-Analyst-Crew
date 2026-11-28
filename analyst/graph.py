"""LangGraph StateGraph pipeline for AI Analyst Crew."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from analyst.agents import (
    critique_brief,
    format_final_report,
    plan_research,
    research_company,
    write_brief,
)
from analyst.config import Settings
from analyst.guardrails import validate_company_name
from analyst.llm import LLMClient
from analyst.tools import FakeSearchTool, SearchTool, WebSearchTool
from analyst.tracing import RunTracer


class AnalystState(TypedDict):
    """Shared LangGraph state passed between pipeline nodes."""

    company: str
    questions: list[str]
    sources: list[dict[str, Any]]
    facts: list[dict[str, Any]]
    draft: str
    critique: dict[str, Any]
    revision: int
    status: str
    report: str


@dataclass
class AnalystDependencies:
    """Runtime dependencies injected into graph nodes via closure (kept out of state)."""

    settings: Settings
    llm: LLMClient
    search_tool: SearchTool
    tracer: RunTracer


def build_graph(deps: AnalystDependencies):
    """Construct and compile the LangGraph StateGraph."""

    def guard_input_node(state: AnalystState) -> dict[str, Any]:
        with deps.tracer.span("guard_input"):
            cleaned = validate_company_name(state["company"])
            return {"company": cleaned}

    def planner_node(state: AnalystState) -> dict[str, Any]:
        with deps.tracer.span("planner"):
            questions = plan_research(state["company"], deps.llm, deps.settings)
            return {"questions": questions}

    def researcher_node(state: AnalystState) -> dict[str, Any]:
        with deps.tracer.span("researcher", question_count=len(state["questions"])):
            sources, facts = research_company(
                company=state["company"],
                questions=state["questions"],
                llm=deps.llm,
                search_tool=deps.search_tool,
                settings=deps.settings,
                tracer=deps.tracer,
            )
            return {"sources": sources, "facts": facts}

    def writer_node(state: AnalystState) -> dict[str, Any]:
        is_revision = bool(state.get("draft"))
        next_revision = state["revision"] + 1 if is_revision else state["revision"]
        with deps.tracer.span("writer", revision=next_revision):
            draft = write_brief(
                company=state["company"],
                facts=state["facts"],
                sources=state["sources"],
                llm=deps.llm,
                previous_draft=state.get("draft", "") if is_revision else "",
                critique=state.get("critique") if is_revision else None,
            )
            return {"draft": draft, "revision": next_revision}

    def critic_node(state: AnalystState) -> dict[str, Any]:
        with deps.tracer.span("critic", revision=state["revision"]):
            critique = critique_brief(
                company=state["company"],
                draft=state["draft"],
                sources=state["sources"],
                llm=deps.llm,
                settings=deps.settings,
            )
            return {"critique": critique}

    def route_after_critic(state: AnalystState) -> str:
        critique = state.get("critique", {})
        if critique.get("budget_exceeded"):
            return "finalize"

        overall = float(critique.get("overall", 0.0))
        missing = critique.get("missing_sections", [])
        invalid = critique.get("invalid_citations", [])
        needs_revision = (
            overall < deps.settings.pass_threshold
            or len(missing) > 0
            or len(invalid) > 0
        )
        if needs_revision and state["revision"] < deps.settings.max_revisions:
            return "revise"
        return "finalize"

    def finalize_node(state: AnalystState) -> dict[str, Any]:
        with deps.tracer.span("finalize"):
            critique = state.get("critique", {})
            overall = float(critique.get("overall", 0.0))
            missing = critique.get("missing_sections", [])
            invalid = critique.get("invalid_citations", [])
            passed = (
                not critique.get("budget_exceeded", False)
                and overall >= deps.settings.pass_threshold
                and len(missing) == 0
                and len(invalid) == 0
            )
            status = "passed" if passed else "best_effort"
            report = format_final_report(state["draft"], state["sources"])
            deps.tracer.set_status(status)
            return {"status": status, "report": report}

    graph = StateGraph(AnalystState)
    graph.add_node("guard_input", guard_input_node)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "guard_input")
    graph.add_edge("guard_input", "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"revise": "writer", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


def run_analysis(
    company: str,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    search_tool: SearchTool | None = None,
    save_trace: bool = True,
) -> dict[str, Any]:
    """Execute the full multi-agent company research pipeline and persist the trace."""
    cfg = settings or Settings.from_env()
    # Validate early so invalid names never create spurious trace files.
    clean_company = validate_company_name(company)

    tracer = RunTracer(
        company=clean_company,
        provider=cfg.llm_provider,
        model=cfg.llm_model,
    )
    if llm is None:
        llm_client = LLMClient(settings=cfg, tracer=tracer)
    else:
        llm_client = llm
        llm_client.tracer = tracer

    if search_tool is None:
        tool: SearchTool = (
            FakeSearchTool()
            if cfg.llm_provider == "mock"
            else WebSearchTool(tracer=tracer)
        )
    else:
        tool = search_tool

    deps = AnalystDependencies(
        settings=cfg,
        llm=llm_client,
        search_tool=tool,
        tracer=tracer,
    )
    compiled = build_graph(deps)

    initial_state: AnalystState = {
        "company": clean_company,
        "questions": [],
        "sources": [],
        "facts": [],
        "draft": "",
        "critique": {},
        "revision": 0,
        "status": "running",
        "report": "",
    }
    final_state = compiled.invoke(initial_state)
    trace_path: Path | None = None
    if save_trace:
        trace_path = tracer.save(cfg.runs_dir)

    return {
        "run_id": tracer.run_id,
        "state": final_state,
        "trace_summary": tracer.summary(),
        "trace_path": str(trace_path) if trace_path else None,
    }
