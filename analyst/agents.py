"""Agent implementations executed by LangGraph nodes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from analyst.config import Settings
from analyst.guardrails import check_draft_deterministic, strip_sources_section
from analyst.llm import BudgetExceeded, LLMClient
from analyst.prompts import (
    critic_messages,
    planner_messages,
    researcher_messages,
    writer_messages,
)
from analyst.tools import RawSource, SearchTool, merge_and_dedup_sources
from analyst.tracing import RunTracer


def plan_research(company: str, llm: LLMClient, settings: Settings) -> list[str]:
    """Generate up to `settings.max_questions` focused research questions."""
    parsed, _ = llm.complete_json(
        agent="planner",
        messages=planner_messages(company=company, max_questions=settings.max_questions),
        temperature=0.1,
    )
    raw_questions = parsed.get("questions", [])
    if not isinstance(raw_questions, list):
        return [f"Overview, products, scale, competitors, and risks of {company}"]

    questions = [str(q).strip() for q in raw_questions if str(q).strip()]
    if not questions:
        questions = [f"Overview, products, scale, competitors, and risks of {company}"]
    return questions[: settings.max_questions]


def _run_research_worker(
    company: str,
    question: str,
    raw_sources: list[RawSource],
    llm: LLMClient,
) -> dict[str, Any]:
    """Extract facts from a single worker's local sources using ONLY those sources."""
    if not raw_sources:
        return {"sources": [], "facts": []}

    local_sources = [
        {
            "local_id": idx + 1,
            "title": src.title,
            "url": src.url,
            "snippet": src.snippet,
            "source_type": src.source_type,
        }
        for idx, src in enumerate(raw_sources)
    ]

    parsed, _ = llm.complete_json(
        agent="researcher",
        messages=researcher_messages(
            company=company,
            question=question,
            local_sources=local_sources,
        ),
        temperature=0.1,
    )
    raw_facts = parsed.get("facts", [])
    facts: list[dict[str, Any]] = []
    if isinstance(raw_facts, list):
        for item in raw_facts:
            if not isinstance(item, dict):
                continue
            fact_text = str(item.get("fact") or "").strip()
            sources = item.get("sources", [])
            if fact_text and isinstance(sources, list):
                facts.append({"fact": fact_text, "sources": sources})
    return {"sources": local_sources, "facts": facts}


def research_company(
    company: str,
    questions: list[str],
    llm: LLMClient,
    search_tool: SearchTool,
    settings: Settings,
    tracer: RunTracer,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run parallel researcher workers + Wikipedia overview source, then deduplicate & remap IDs."""
    wiki_source: RawSource | None = None
    try:
        wiki_source = search_tool.fetch_wikipedia_summary(company)
    except Exception as exc:
        tracer.record_event("worker_error", worker="wikipedia", error=str(exc))

    def worker_task(idx: int, question: str) -> dict[str, Any]:
        query = f"{company} {question}"
        hits = search_tool.search_web(query, max_results=settings.search_results)
        return _run_research_worker(company=company, question=question, raw_sources=hits, llm=llm)

    def overview_task(wiki_src: RawSource) -> dict[str, Any]:
        return _run_research_worker(
            company=company,
            question=f"Overview, founding, founders, headquarters, and scale of {company}",
            raw_sources=[wiki_src],
            llm=llm,
        )

    worker_outputs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, settings.research_workers)) as pool:
        future_map: dict[Any, str] = {}
        for idx, q in enumerate(questions):
            fut = pool.submit(worker_task, idx, q)
            future_map[fut] = f"question_{idx + 1}"

        if wiki_source is not None:
            wiki_fut = pool.submit(overview_task, wiki_source)
            future_map[wiki_fut] = "wikipedia_overview"

        for fut in as_completed(future_map):
            label = future_map[fut]
            try:
                worker_outputs.append(fut.result())
            except Exception as exc:
                tracer.record_event("worker_error", worker=label, error=str(exc))

    # Even if the Wikipedia LLM extraction failed (e.g., budget/parse error), keep the raw overview source.
    if wiki_source is not None:
        wiki_urls = {
            src.get("url")
            for w in worker_outputs
            for src in w.get("sources", [])
        }
        if wiki_source.url not in wiki_urls:
            worker_outputs.append(
                {
                    "sources": [
                        {
                            "local_id": 1,
                            "title": wiki_source.title,
                            "url": wiki_source.url,
                            "snippet": wiki_source.snippet,
                            "source_type": wiki_source.source_type,
                        }
                    ],
                    "facts": [
                        {
                            "fact": wiki_source.snippet[:400],
                            "sources": [1],
                        }
                    ],
                }
            )

    return merge_and_dedup_sources(worker_outputs)


def write_brief(
    company: str,
    facts: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    llm: LLMClient,
    previous_draft: str = "",
    critique: dict[str, Any] | None = None,
) -> str:
    """Write or revise the analyst brief Markdown (without a Sources section)."""
    resp = llm.complete(
        agent="writer",
        messages=writer_messages(
            company=company,
            facts=facts,
            sources=sources,
            previous_draft=previous_draft,
            critique=critique,
        ),
        temperature=0.2,
    )
    return strip_sources_section(resp.content)


def critique_brief(
    company: str,
    draft: str,
    sources: list[dict[str, Any]],
    llm: LLMClient,
    settings: Settings,
) -> dict[str, Any]:
    """Combine deterministic checks with LLM-as-judge scoring."""
    valid_ids = {int(s["id"]) for s in sources}
    det = check_draft_deterministic(draft, valid_source_ids=valid_ids)
    det_issues: list[str] = []
    if det["missing_sections"]:
        det_issues.append(f"Missing required sections: {', '.join(det['missing_sections'])}")
    if det["invalid_citations"]:
        det_issues.append(f"Invalid citation IDs not in sources: {det['invalid_citations']}")

    try:
        parsed, _ = llm.complete_json(
            agent="critic",
            messages=critic_messages(company=company, draft=draft, sources_count=len(sources)),
            temperature=0.0,
        )
        llm_issues = parsed.get("issues", [])
        if not isinstance(llm_issues, list):
            llm_issues = [str(llm_issues)]
        overall = float(parsed.get("overall", 0.0))
        scores = parsed.get("scores", {})
        if not isinstance(scores, dict):
            scores = {}
        combined_issues = [*det_issues, *[str(i) for i in llm_issues if str(i).strip()]]
        verdict = "pass"
        if overall < settings.pass_threshold or not det["passed_deterministic"]:
            verdict = "revise"

        return {
            "scores": scores,
            "overall": overall,
            "issues": combined_issues,
            "verdict": verdict,
            "missing_sections": det["missing_sections"],
            "invalid_citations": det["invalid_citations"],
            "word_count": det["word_count"],
            "budget_exceeded": False,
        }
    except BudgetExceeded:
        return {
            "scores": {},
            "overall": 0.0,
            "issues": [*det_issues, "Token budget exceeded during critic review; finalizing draft."],
            "verdict": "finalize_budget",
            "missing_sections": det["missing_sections"],
            "invalid_citations": det["invalid_citations"],
            "word_count": det["word_count"],
            "budget_exceeded": True,
        }


def format_final_report(draft: str, sources: list[dict[str, Any]]) -> str:
    """Append the deterministic '## Sources' section with verified titles and URLs."""
    body = strip_sources_section(draft)
    if not sources:
        return f"{body}\n\n## Sources\nNo sources available."
    source_lines = [f"[{s['id']}] {s['title']} - {s['url']}" for s in sources]
    return f"{body}\n\n## Sources\n" + "\n".join(source_lines)
