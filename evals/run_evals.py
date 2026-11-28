"""CLI runner for the 10-company evaluation suite and critic-loop ablation study."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analyst.config import Settings
from analyst.graph import run_analysis
from evals.metrics import aggregate_metrics, score_run

DEFAULT_DATASET = Path("evals/dataset.jsonl")
DEFAULT_RESULTS_DIR = Path("evals/results")


def load_dataset(path: Path = DEFAULT_DATASET, limit: int | None = None) -> list[dict[str, Any]]:
    """Load company evaluation records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    if limit is not None:
        return records[: max(0, limit)]
    return records


def format_results_markdown(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    provider: str,
    model: str,
    max_revisions: int,
) -> str:
    """Render per-company evaluation metrics and aggregate summary as Markdown."""
    lines = [
        f"# Evaluation Results (`provider={provider}`, `model={model}`, `max_revisions={max_revisions}`)",
        "",
        "| Company | Fact Recall | Cit. Validity | Cit. Coverage | Sec. Coverage | Critic | Revisions | Latency (s) | Tokens | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['company']} | {r['fact_recall']:.2f} | {r['citation_validity']:.2f} | "
            f"{r['citation_coverage']:.2f} | {r['section_coverage']:.2f} | "
            f"{r['critic_score']:.1f} | {r['revisions']} | {r['latency_s']:.2f} | "
            f"{r['tokens']} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Aggregate Summary",
            "",
            f"- **Pass rate:** {summary['passed_runs']}/{summary['total_runs']} ({summary['pass_rate'] * 100:.1f}%)",
            f"- **Mean Fact Recall:** {summary['mean_fact_recall']:.3f}",
            f"- **Mean Citation Validity:** {summary['mean_citation_validity']:.3f}",
            f"- **Mean Citation Coverage:** {summary['mean_citation_coverage']:.3f}",
            f"- **Mean Section Coverage:** {summary['mean_section_coverage']:.3f}",
            f"- **Mean Critic Score:** {summary['mean_critic_score']:.2f}",
            f"- **Mean Revisions:** {summary['mean_revisions']:.2f}",
            f"- **Latency (mean / p50 / p95):** {summary['mean_latency_s']:.2f}s / {summary['p50_latency_s']:.2f}s / {summary['p95_latency_s']:.2f}s",
            f"- **Mean Tokens / Run:** {summary['mean_tokens']:.1f}",
            f"- **Total Cost (USD):** ${summary['total_cost_usd']:.6f}",
        ]
    )
    return "\n".join(lines)


def run_eval_suite(
    dataset_path: Path = DEFAULT_DATASET,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    limit: int = 10,
    max_revisions: int = 2,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Execute the evaluation dataset and persist JSON + Markdown outputs."""
    base_settings = Settings.from_env(provider=provider, model=model, max_revisions=max_revisions)
    records = load_dataset(dataset_path, limit=limit)
    rows: list[dict[str, Any]] = []

    for rec in records:
        company = rec["company"]
        expected = rec.get("expected", {})
        result = run_analysis(company, settings=base_settings, save_trace=True)
        state = result["state"]
        trace = result["trace_summary"]
        metrics = score_run(
            report=state["report"],
            expected=expected,
            num_sources=len(state["sources"]),
            critic_score=state["critique"].get("overall", 0.0),
            revisions=state["revision"],
            latency_s=trace["wall_time_s"],
            tokens=trace["total_tokens"],
            cost_usd=trace["total_cost_usd"],
        )
        rows.append({"company": company, "run_id": result["run_id"], **metrics})

    summary = aggregate_metrics(rows)
    markdown = format_results_markdown(
        rows=rows,
        summary=summary,
        provider=base_settings.llm_provider,
        model=base_settings.llm_model,
        max_revisions=max_revisions,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{timestamp}_rev{max_revisions}.json"
    md_path = results_dir / f"{timestamp}_rev{max_revisions}.md"

    payload = {
        "timestamp": timestamp,
        "provider": base_settings.llm_provider,
        "model": base_settings.llm_model,
        "max_revisions": max_revisions,
        "summary": summary,
        "results": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    return {
        "payload": payload,
        "markdown": markdown,
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run_evals",
        description="Run the AI Analyst Crew evaluation suite (and optional critic ablation).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini", "ollama", "mock"],
        default=None,
    )
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run both max_revisions=0 and max_revisions=2 and print the delta.",
    )
    args = parser.parse_args(argv)

    if args.ablation:
        baseline = run_eval_suite(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            limit=args.limit,
            max_revisions=0,
            provider=args.provider,
            model=args.model,
        )
        revised = run_eval_suite(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            limit=args.limit,
            max_revisions=2,
            provider=args.provider,
            model=args.model,
        )
        s0 = baseline["payload"]["summary"]
        s2 = revised["payload"]["summary"]
        print(baseline["markdown"])
        print("\n" + "=" * 72 + "\n")
        print(revised["markdown"])
        print("\n## Ablation Comparison (max_revisions=0 vs max_revisions=2)")
        print(
            f"- Fact Recall: {s0['mean_fact_recall']:.3f} -> {s2['mean_fact_recall']:.3f} "
            f"(delta {s2['mean_fact_recall'] - s0['mean_fact_recall']:+.3f})"
        )
        print(
            f"- Citation Coverage: {s0['mean_citation_coverage']:.3f} -> {s2['mean_citation_coverage']:.3f} "
            f"(delta {s2['mean_citation_coverage'] - s0['mean_citation_coverage']:+.3f})"
        )
        print(
            f"- Pass Rate: {s0['pass_rate'] * 100:.1f}% -> {s2['pass_rate'] * 100:.1f}%"
        )
        return 0

    out = run_eval_suite(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        limit=args.limit,
        max_revisions=args.max_revisions,
        provider=args.provider,
        model=args.model,
    )
    print(out["markdown"])
    print(f"\nSaved JSON: {out['json_path']}")
    print(f"Saved Markdown: {out['md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
