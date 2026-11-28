"""End-to-end offline pipeline tests using MockLLMBackend and FakeSearchTool."""

from __future__ import annotations

import json
from pathlib import Path

from analyst.config import Settings
from analyst.guardrails import REQUIRED_SECTIONS, find_invalid_citations
from analyst.graph import run_analysis
from analyst.llm import LLMClient, MockLLMBackend, RawCompletion
from analyst.tools import FakeSearchTool


def test_full_pipeline_runs_with_one_revision_and_saves_trace(tmp_path: Path) -> None:
    settings = Settings(
        llm_provider="mock",
        max_revisions=2,
        pass_threshold=7.0,
        runs_dir=tmp_path,
    )
    result = run_analysis("Infosys", settings=settings, save_trace=True)

    state = result["state"]
    assert state["company"] == "Infosys"
    assert len(state["questions"]) == 3
    assert state["revision"] == 1
    assert state["status"] == "passed"
    assert state["critique"]["overall"] == 8.5

    report = state["report"]
    for heading in REQUIRED_SECTIONS:
        assert heading in report
    assert "## Sources" in report
    assert find_invalid_citations(report, valid_source_ids=len(state["sources"])) == []

    trace_path = Path(result["trace_path"])
    assert trace_path.exists()
    trace_json = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_json["summary"]["status"] == "passed"
    assert trace_json["summary"]["by_agent"]["critic"]["calls"] == 2
    assert trace_json["summary"]["by_agent"]["writer"]["calls"] == 2


def test_one_researcher_failing_does_not_crash_run(tmp_path: Path) -> None:
    settings = Settings(
        llm_provider="mock",
        max_revisions=1,
        runs_dir=tmp_path,
    )
    # Fail any query containing the word "products" (question #2 in MockLLMBackend).
    failing_search = FakeSearchTool(fail_queries_containing="products")
    result = run_analysis("Wipro", settings=settings, search_tool=failing_search, save_trace=True)

    state = result["state"]
    assert state["status"] == "passed"
    assert len(state["sources"]) >= 2

    trace_json = json.loads(Path(result["trace_path"]).read_text(encoding="utf-8"))
    assert any(e["kind"] == "worker_error" for e in trace_json["events"])


def test_critic_budget_exceeded_finalizes_best_effort(tmp_path: Path) -> None:
    class BudgetTightMockBackend(MockLLMBackend):
        def create(self, messages, model, temperature, timeout) -> RawCompletion:
            resp = super().create(messages, model, temperature, timeout)
            return RawCompletion(text=resp.text, tokens_in=200, tokens_out=200)

    # 1 planner + 4 researcher + 1 writer = 6 calls * 400 tokens = 2400 tokens.
    # Setting budget=2450 allows writer to finish, then critic hits BudgetExceeded.
    settings = Settings(
        llm_provider="mock",
        token_budget=2450,
        max_revisions=2,
        runs_dir=tmp_path,
    )
    llm = LLMClient(settings=settings, backend=BudgetTightMockBackend(), base_delay=0.0)
    result = run_analysis("TCS", settings=settings, llm=llm, save_trace=True)

    state = result["state"]
    assert state["status"] == "best_effort"
    assert state["critique"]["budget_exceeded"] is True
    assert "## Sources" in state["report"]
