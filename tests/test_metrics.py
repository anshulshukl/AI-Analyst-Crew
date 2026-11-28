"""Unit tests for evaluation metrics and aggregation."""

from __future__ import annotations

import pytest

from analyst.guardrails import REQUIRED_SECTIONS
from evals.metrics import (
    aggregate_metrics,
    citation_coverage,
    citation_validity,
    fact_recall,
    percentile,
    score_run,
    section_coverage,
)


def test_fact_recall_matches_case_insensitive_alternatives() -> None:
    report = (
        "## Overview\n"
        "Infosys was founded in 1981 by N. R. Narayana Murthy and is headquartered in Bangalore [1].\n"
        "## Sources\n[1] Wiki - https://en.wikipedia.org/wiki/Infosys"
    )
    expected = {
        "founded": ["1981"],
        "hq": ["Bengaluru", "Bangalore"],
        "founder": ["Narayana Murthy"],
        "missing_fact": ["UnrelatedToken"],
    }
    assert fact_recall(report, expected) == pytest.approx(0.75)


def test_citation_validity_and_coverage_exclude_sources_and_placeholders() -> None:
    sections = []
    for sec in REQUIRED_SECTIONS:
        if sec == "## Risks":
            sections.append(f"{sec}\nNot found in sources.")
        elif sec == "## Competitors":
            sections.append(f"{sec}\nCompetes with global IT firms.")
        else:
            sections.append(f"{sec}\nVerified statement with citation [1].")
    report = "\n\n".join(sections) + "\n\n## Sources\n[1] Example - https://example.com"

    assert section_coverage(report) == pytest.approx(1.0)
    assert citation_validity(report, valid_source_ids=1) == pytest.approx(1.0)
    # 4 cited sentences out of 5 non-placeholder factual sentences (1 Risks placeholder skipped)
    assert citation_coverage(report) == pytest.approx(4 / 5)


def test_citation_validity_detects_invalid_ids() -> None:
    report = "## Overview\nFact one [1]. Fact two [99].\n\n## Sources\n[1] Only - https://example.com"
    assert citation_validity(report, valid_source_ids=1) == pytest.approx(0.5)


def test_score_run_and_aggregate_metrics() -> None:
    body = "\n\n".join(
        f"{sec}\nInfosys was founded in 1981 in Bengaluru by Narayana Murthy [1]."
        for sec in REQUIRED_SECTIONS
    )
    report = body + "\n\n## Sources\n[1] Wiki - https://en.wikipedia.org/wiki/Infosys"
    r1 = score_run(
        report=report,
        expected={"founded": ["1981"], "hq": ["Bengaluru"], "founder": ["Narayana Murthy"]},
        num_sources=1,
        critic_score=8.5,
        revisions=1,
        latency_s=1.0,
        tokens=500,
        cost_usd=0.0,
    )
    r2 = {**r1, "fact_recall": 0.33, "passed": False, "latency_s": 3.0, "tokens": 700}

    agg = aggregate_metrics([r1, r2])
    assert agg["total_runs"] == 2
    assert agg["passed_runs"] == 1
    assert agg["pass_rate"] == pytest.approx(0.5)
    assert agg["p50_latency_s"] == pytest.approx(2.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
