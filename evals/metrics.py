"""Evaluation metrics and aggregation helpers for AI Analyst Crew."""

from __future__ import annotations

import math
import re
from typing import Any

from analyst.guardrails import (
    REQUIRED_SECTIONS,
    extract_citations,
    find_invalid_citations,
    find_missing_sections,
    strip_sources_section,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_IN_SENTENCE_RE = re.compile(r"\[\d+\]")


def fact_recall(report: str, expected: dict[str, list[str]]) -> float:
    """Share of expected fact keys whose accepted aliases appear in the report body."""
    if not expected:
        return 1.0
    body = strip_sources_section(report).lower()
    hits = 0
    for alternatives in expected.values():
        if any(str(alt).lower() in body for alt in alternatives):
            hits += 1
    return hits / len(expected)


def citation_validity(report: str, valid_source_ids: set[int] | int) -> float:
    """Share of body citations pointing to valid sources (0.0 if no citations exist)."""
    cited = extract_citations(report)
    if not cited:
        return 0.0
    invalid = set(find_invalid_citations(report, valid_source_ids))
    valid_count = sum(1 for cid in cited if cid not in invalid)
    return valid_count / len(cited)


def citation_coverage(report: str) -> float:
    """Share of factual prose sentences in the report body that carry at least one [n] citation."""
    body = strip_sources_section(report)
    sentences: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.lower() == "not found in sources.":
            continue
        # Strip leading markdown bullet marker if present.
        stripped = re.sub(r"^[-*]\s+", "", stripped)
        for seg in _SENTENCE_SPLIT_RE.split(stripped):
            s = seg.strip()
            if s and any(ch.isalpha() for ch in s) and len(s.split()) >= 3:
                sentences.append(s)

    if not sentences:
        return 0.0
    cited_count = sum(1 for s in sentences if _CITATION_IN_SENTENCE_RE.search(s))
    return cited_count / len(sentences)


def section_coverage(report: str) -> float:
    """Share of the 6 required Markdown sections present in the report."""
    missing = find_missing_sections(strip_sources_section(report))
    return (len(REQUIRED_SECTIONS) - len(missing)) / len(REQUIRED_SECTIONS)


def score_run(
    report: str,
    expected: dict[str, list[str]],
    num_sources: int,
    critic_score: float,
    revisions: int,
    latency_s: float,
    tokens: int,
    cost_usd: float,
) -> dict[str, Any]:
    """Compute all per-company evaluation metrics and pass/fail status."""
    recall = fact_recall(report, expected)
    invalid = find_invalid_citations(report, num_sources)
    validity = citation_validity(report, num_sources)
    cit_cov = citation_coverage(report)
    sec_cov = section_coverage(report)
    passed = recall >= 0.67 and len(invalid) == 0

    return {
        "fact_recall": round(recall, 4),
        "citation_validity": round(validity, 4),
        "invalid_citations_count": len(invalid),
        "citation_coverage": round(cit_cov, 4),
        "section_coverage": round(sec_cov, 4),
        "critic_score": round(float(critic_score), 2),
        "revisions": int(revisions),
        "latency_s": round(float(latency_s), 4),
        "tokens": int(tokens),
        "cost_usd": round(float(cost_usd), 8),
        "passed": passed,
    }


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile (0 <= p <= 100) for a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-company metrics into means, p50/p95 latency, and pass rate."""
    if not rows:
        return {
            "total_runs": 0,
            "passed_runs": 0,
            "pass_rate": 0.0,
            "mean_fact_recall": 0.0,
            "mean_citation_validity": 0.0,
            "mean_citation_coverage": 0.0,
            "mean_section_coverage": 0.0,
            "mean_critic_score": 0.0,
            "mean_revisions": 0.0,
            "mean_tokens": 0.0,
            "total_cost_usd": 0.0,
            "mean_latency_s": 0.0,
            "p50_latency_s": 0.0,
            "p95_latency_s": 0.0,
        }

    n = len(rows)
    latencies = [float(r["latency_s"]) for r in rows]
    passed_runs = sum(1 for r in rows if r["passed"])

    return {
        "total_runs": n,
        "passed_runs": passed_runs,
        "pass_rate": round(passed_runs / n, 4),
        "mean_fact_recall": round(sum(r["fact_recall"] for r in rows) / n, 4),
        "mean_citation_validity": round(sum(r["citation_validity"] for r in rows) / n, 4),
        "mean_citation_coverage": round(sum(r["citation_coverage"] for r in rows) / n, 4),
        "mean_section_coverage": round(sum(r["section_coverage"] for r in rows) / n, 4),
        "mean_critic_score": round(sum(r["critic_score"] for r in rows) / n, 2),
        "mean_revisions": round(sum(r["revisions"] for r in rows) / n, 2),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 8),
        "mean_latency_s": round(sum(latencies) / n, 4),
        "p50_latency_s": round(percentile(latencies, 50), 4),
        "p95_latency_s": round(percentile(latencies, 95), 4),
    }
