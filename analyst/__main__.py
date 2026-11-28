"""Command-line interface for AI Analyst Crew (`python -m analyst ...`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analyst.config import Settings
from analyst.guardrails import InputValidationError
from analyst.graph import run_analysis


def _format_agent_table(summary: dict) -> str:
    by_agent = summary.get("by_agent", {})
    headers = ("Agent", "Calls", "Tokens In", "Tokens Out", "Total", "Latency (s)", "Cost ($)", "Retries")
    rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    for agent, stats in by_agent.items():
        rows.append(
            (
                agent,
                str(stats["calls"]),
                str(stats["tokens_in"]),
                str(stats["tokens_out"]),
                str(stats["total_tokens"]),
                f"{stats['latency_s']:.2f}",
                f"{stats['cost_usd']:.6f}",
                str(stats["retries"]),
            )
        )
    rows.append(
        (
            "TOTAL",
            str(summary["llm_calls"]),
            str(summary["total_tokens_in"]),
            str(summary["total_tokens_out"]),
            str(summary["total_tokens"]),
            f"{summary['wall_time_s']:.2f}",
            f"{summary['total_cost_usd']:.6f}",
            str(summary["retries"]),
        )
    )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    fmt = " | ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for idx, row in enumerate(rows):
        if idx == len(rows) - 1:
            lines.append(sep)
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m analyst",
        description="Run the multi-agent AI Analyst Crew on a target company.",
    )
    parser.add_argument("company", help="Company name to research (e.g. 'Infosys').")
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini", "ollama", "mock"],
        default=None,
        help="LLM provider override (defaults to LLM_PROVIDER env var or groq).",
    )
    parser.add_argument("--model", default=None, help="LLM model override.")
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=None,
        help="Maximum critic-driven writer revisions (default from env or 2).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional file path to save the Markdown report.",
    )
    args = parser.parse_args(argv)

    overrides = {}
    if args.max_revisions is not None:
        overrides["max_revisions"] = args.max_revisions

    try:
        settings = Settings.from_env(provider=args.provider, model=args.model, **overrides)
        result = run_analysis(args.company, settings=settings, save_trace=True)
    except InputValidationError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Run failed: {exc}", file=sys.stderr)
        return 1

    state = result["state"]
    summary = result["trace_summary"]

    print(state["report"])
    print("\n" + "=" * 72)
    print(
        f"Run ID: {result['run_id']} | Status: {state['status']} | "
        f"Revisions: {state['revision']} | Critic Score: {state['critique'].get('overall', 'N/A')}"
    )
    print(f"Trace saved: {result['trace_path']}")
    print("\n" + _format_agent_table(summary))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(state["report"], encoding="utf-8")
        print(f"\nReport written to: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
