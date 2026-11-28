"""Thread-safe lightweight observability tracer for AI Analyst Crew."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunTracer:
    """Collects per-call LLM metrics, node execution spans, and reliability events."""

    def __init__(
        self,
        company: str,
        provider: str,
        model: str,
        run_id: str | None = None,
    ) -> None:
        self.run_id = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self.company = company
        self.provider = provider
        self.model = model
        self.started_at = _utc_now_iso()
        self._start_perf = time.perf_counter()
        self._lock = threading.Lock()

        self.llm_calls: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.status: str = "running"

    def record_llm_call(
        self,
        agent: str,
        tokens_in: int,
        tokens_out: int,
        latency_s: float,
        attempts: int,
        cost_usd: float,
        model: str,
    ) -> None:
        """Record metrics for a single completed LLM call (thread-safe)."""
        entry = {
            "timestamp": _utc_now_iso(),
            "agent": agent,
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "total_tokens": tokens_in + tokens_out,
            "latency_s": round(latency_s, 4),
            "attempts": attempts,
            "cost_usd": round(cost_usd, 8),
        }
        with self._lock:
            self.llm_calls.append(entry)

    def record_event(self, kind: str, **data: Any) -> None:
        """Record a discrete reliability or security event (retry, json_repair, injection, etc.)."""
        entry = {
            "timestamp": _utc_now_iso(),
            "kind": kind,
            "data": data,
        }
        with self._lock:
            self.events.append(entry)

    @contextmanager
    def span(self, node: str, **metadata: Any) -> Iterator[None]:
        """Context manager recording duration and success/error status of a graph node."""
        start_iso = _utc_now_iso()
        t0 = time.perf_counter()
        error_msg: str | None = None
        status = "ok"
        try:
            yield
        except Exception as exc:
            status = "error"
            error_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            duration_s = round(time.perf_counter() - t0, 4)
            record = {
                "node": node,
                "started_at": start_iso,
                "duration_s": duration_s,
                "status": status,
                "error": error_msg,
                "metadata": metadata,
            }
            with self._lock:
                self.spans.append(record)

    def set_status(self, status: str) -> None:
        with self._lock:
            self.status = status

    def summary(self) -> dict[str, Any]:
        """Compute run-level totals and a per-agent breakdown."""
        with self._lock:
            calls = list(self.llm_calls)
            spans = list(self.spans)
            events = list(self.events)
            status = self.status

        by_agent: dict[str, dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0
        total_retries = 0

        for call in calls:
            agent = call["agent"]
            retries = max(0, int(call["attempts"]) - 1)
            total_in += call["tokens_in"]
            total_out += call["tokens_out"]
            total_cost += call["cost_usd"]
            total_retries += retries

            bucket = by_agent.setdefault(
                agent,
                {
                    "calls": 0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "total_tokens": 0,
                    "latency_s": 0.0,
                    "cost_usd": 0.0,
                    "retries": 0,
                },
            )
            bucket["calls"] += 1
            bucket["tokens_in"] += call["tokens_in"]
            bucket["tokens_out"] += call["tokens_out"]
            bucket["total_tokens"] += call["total_tokens"]
            bucket["latency_s"] = round(bucket["latency_s"] + call["latency_s"], 4)
            bucket["cost_usd"] = round(bucket["cost_usd"] + call["cost_usd"], 8)
            bucket["retries"] += retries

        span_errors = sum(1 for s in spans if s["status"] == "error")
        worker_errors = sum(1 for e in events if e["kind"] == "worker_error")
        wall_time_s = round(time.perf_counter() - self._start_perf, 4)

        return {
            "run_id": self.run_id,
            "company": self.company,
            "provider": self.provider,
            "model": self.model,
            "status": status,
            "started_at": self.started_at,
            "wall_time_s": wall_time_s,
            "total_tokens_in": total_in,
            "total_tokens_out": total_out,
            "total_tokens": total_in + total_out,
            "total_cost_usd": round(total_cost, 8),
            "llm_calls": len(calls),
            "retries": total_retries,
            "errors": span_errors + worker_errors,
            "by_agent": by_agent,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full trace payload."""
        with self._lock:
            calls = list(self.llm_calls)
            spans = list(self.spans)
            events = list(self.events)
        return {
            "summary": self.summary(),
            "llm_calls": calls,
            "spans": spans,
            "events": events,
        }

    def save(self, runs_dir: Path | str = "runs") -> Path:
        """Persist the trace JSON to `<runs_dir>/<run_id>.json` and optionally export to Langfuse."""
        target_dir = Path(runs_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{self.run_id}.json"
        payload = self.to_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._maybe_export_langfuse(payload)
        return path

    def _maybe_export_langfuse(self, payload: dict[str, Any]) -> None:
        """Optional non-blocking Langfuse export when credentials & package are installed."""
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return
        try:
            from langfuse import Langfuse  # type: ignore[import-not-found]

            client = Langfuse()
            summary = payload["summary"]
            trace = client.trace(
                id=self.run_id,
                name="ai-analyst-crew",
                input={"company": self.company},
                output={"status": summary["status"]},
                metadata=summary,
            )
            for call in payload["llm_calls"]:
                trace.generation(
                    name=call["agent"],
                    model=call["model"],
                    usage={
                        "input": call["tokens_in"],
                        "output": call["tokens_out"],
                        "total": call["total_tokens"],
                    },
                    metadata={"latency_s": call["latency_s"], "attempts": call["attempts"]},
                )
            client.flush()
        except Exception:
            # Observability export must never break the main pipeline.
            return


def load_trace(run_id: str, runs_dir: Path | str = "runs") -> dict[str, Any]:
    """Load a saved run trace by run_id, preventing path traversal."""
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Trace not found for run_id={run_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))
