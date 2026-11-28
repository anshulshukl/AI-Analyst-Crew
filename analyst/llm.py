"""Unified LLM client, deterministic mock backend, retry/backoff, JSON repair, and token budget."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import openai

from analyst.config import Settings


class BudgetExceeded(RuntimeError):
    """Raised before an LLM call that would exceed the configured run token budget."""


class JSONParseError(ValueError):
    """Raised when an LLM response cannot be parsed as a JSON object even after repair."""


@dataclass(frozen=True)
class RawCompletion:
    """Low-level response returned by a backend adapter."""

    text: str
    tokens_in: int | None = None
    tokens_out: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM call result including token, latency, retry, and cost accounting."""

    content: str
    tokens_in: int
    tokens_out: int
    attempts: int
    latency_s: float
    cost_usd: float
    model: str


class LLMBackend(Protocol):
    """Minimal chat-completion protocol satisfied by OpenAIBackend, MockLLMBackend, and test fakes."""

    def create(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        timeout: float,
    ) -> RawCompletion:
        ...


def estimate_tokens(text: str) -> int:
    """Estimate token count using ~4 characters per token when usage metadata is unavailable."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output.

    Strips markdown code fences (```json ... ```), slices from the first '{' to
    the last '}', and validates that the parsed value is a JSON object (dict).
    """
    if not text or not text.strip():
        raise JSONParseError("Empty response cannot be parsed as JSON.")

    cleaned = text.strip()
    # Remove leading/trailing markdown code fences if present.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise JSONParseError(f"No JSON object boundaries found in response: {cleaned[:120]!r}")

    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JSONParseError(f"Invalid JSON object: {exc}") from exc

    if not isinstance(parsed, dict):
        raise JSONParseError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


class OpenAIBackend:
    """Single OpenAI SDK client configured with provider-specific base_url and api_key."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0) -> None:
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            # Disable SDK internal retries so our wrapper owns retry/backoff & tracing uniformly.
            max_retries=0,
        )

    def create(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        timeout: float,
    ) -> RawCompletion:
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            timeout=timeout,
        )
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", None) if usage is not None else None
        tokens_out = getattr(usage, "completion_tokens", None) if usage is not None else None
        return RawCompletion(text=content, tokens_in=tokens_in, tokens_out=tokens_out)


class MockLLMBackend:
    """Deterministic offline LLM for unit tests, CI, and zero-cost dry runs.

    - Planner -> returns 3 structured research questions.
    - Researcher -> extracts facts citing actual source IDs found in the prompt.
    - Writer -> generates all 6 required Markdown sections with valid citations (< 450 words).
    - Critic -> fails the first draft (score 5.0, verdict 'revise') and passes the second (8.5, 'pass').
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._critic_calls = 0

    def reset(self) -> None:
        """Reset per-run state (such as critic call count)."""
        with self._lock:
            self._critic_calls = 0

    def create(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        timeout: float,
    ) -> RawCompletion:
        system_text = "\n".join(m["content"] for m in messages if m["role"] == "system").lower()
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        combined = f"{system_text}\n{user_text}"

        if "planner" in system_text or "research questions" in system_text:
            company = self._extract_company(user_text)
            payload = {
                "questions": [
                    f"When was {company} founded, who founded it, and where is its headquarters?",
                    f"What are {company}'s core products, services, and business model?",
                    f"What are {company}'s scale, key competitors, recent developments, and risks?",
                ]
            }
            text = json.dumps(payload)
        elif "researcher" in system_text or "extract facts" in system_text:
            source_ids = [int(m) for m in re.findall(r"(?m)^\[(\d+)\]", user_text)]
            primary = source_ids[0] if source_ids else 1
            secondary = source_ids[1] if len(source_ids) > 1 else primary
            company = self._extract_company(user_text)
            payload = {
                "facts": [
                    {
                        "fact": f"{company} operates as an established technology and enterprise company headquartered in its primary market.",
                        "sources": [primary],
                    },
                    {
                        "fact": f"{company} generates revenue through flagship products and enterprise services while facing active competition.",
                        "sources": [secondary],
                    },
                ]
            }
            text = json.dumps(payload)
        elif "critic" in system_text or "rubric" in system_text:
            with self._lock:
                self._critic_calls += 1
                call_num = self._critic_calls
            if call_num == 1:
                payload = {
                    "scores": {"coverage": 5, "faithfulness": 6, "citations": 5, "clarity": 4},
                    "overall": 5.0,
                    "issues": [
                        "Add more specific scale details and tighten executive phrasing across sections."
                    ],
                    "verdict": "revise",
                }
            else:
                payload = {
                    "scores": {"coverage": 9, "faithfulness": 9, "citations": 9, "clarity": 8},
                    "overall": 8.5,
                    "issues": [],
                    "verdict": "pass",
                }
            text = json.dumps(payload)
        else:
            # Writer role (default fallback for mock)
            source_ids = [int(m) for m in re.findall(r"(?m)^\[(\d+)\]", user_text)]
            s1 = source_ids[0] if source_ids else 1
            s2 = source_ids[1] if len(source_ids) > 1 else s1
            company = self._extract_company(user_text)
            text = (
                "## Overview\n"
                f"{company} is a notable company operating in its core industry [{s1}].\n\n"
                "## Business Model & Products\n"
                f"{company} delivers core products and commercial services to customers [{s1}][{s2}].\n\n"
                "## Scale & Financials\n"
                f"{company} maintains meaningful operational scale across its active markets [{s2}].\n\n"
                "## Competitors\n"
                f"{company} competes against established global and regional peers [{s2}].\n\n"
                "## Recent Developments\n"
                f"{company} has continued executing strategic product and market initiatives [{s1}].\n\n"
                "## Risks\n"
                f"{company} faces competitive, macroeconomic, and regulatory risks [{s2}]."
            )

        tokens_in = sum(estimate_tokens(m.get("content", "")) for m in messages)
        tokens_out = estimate_tokens(text)
        return RawCompletion(text=text, tokens_in=tokens_in, tokens_out=tokens_out)

    @staticmethod
    def _extract_company(text: str) -> str:
        match = re.search(r"Company:\s*(.+)", text)
        if match:
            return match.group(1).strip().splitlines()[0]
        return "The company"


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for transient network/rate-limit/server errors, False for deterministic failures."""
    if isinstance(exc, (BudgetExceeded, JSONParseError, ValueError, TypeError)):
        return False
    if isinstance(
        exc,
        (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.BadRequestError,
            openai.NotFoundError,
            openai.UnprocessableEntityError,
        ),
    ):
        return False
    if isinstance(
        exc,
        (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
            TimeoutError,
            ConnectionError,
            OSError,
            RuntimeError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class LLMClient:
    """Thread-safe LLM wrapper providing retries, JSON repair, cost calculation, and token budget."""

    def __init__(
        self,
        settings: Settings,
        backend: LLMBackend | None = None,
        tracer: Any | None = None,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.model = settings.llm_model
        self.token_budget = settings.token_budget
        self.max_retries = settings.llm_max_retries
        self.timeout = settings.llm_timeout_seconds
        self.tracer = tracer
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep_fn

        if backend is not None:
            self.backend = backend
        elif settings.llm_provider == "mock":
            self.backend = MockLLMBackend()
        else:
            self.backend = OpenAIBackend(
                base_url=settings.base_url,
                api_key=settings.api_key,
                timeout=settings.llm_timeout_seconds,
            )

        self._lock = threading.Lock()
        self._tokens_used = 0

    @property
    def tokens_used(self) -> int:
        with self._lock:
            return self._tokens_used

    @property
    def remaining_budget(self) -> int:
        with self._lock:
            return max(0, self.token_budget - self._tokens_used)

    def _reserve_budget(self, agent: str, estimated_in: int) -> None:
        with self._lock:
            if self._tokens_used + estimated_in > self.token_budget:
                self._emit_event(
                    "budget_exceeded",
                    agent=agent,
                    tokens_used=self._tokens_used,
                    estimated_in=estimated_in,
                    token_budget=self.token_budget,
                )
                raise BudgetExceeded(
                    f"Token budget exceeded before '{agent}' call: "
                    f"used={self._tokens_used} + est_in={estimated_in} > budget={self.token_budget}."
                )
            self._tokens_used += estimated_in

    def _reconcile_budget(self, estimated_in: int, actual_total: int) -> None:
        with self._lock:
            self._tokens_used += actual_total - estimated_in

    def _release_reservation(self, estimated_in: int) -> None:
        with self._lock:
            self._tokens_used = max(0, self._tokens_used - estimated_in)

    def _emit_event(self, kind: str, **data: Any) -> None:
        if self.tracer is not None and hasattr(self.tracer, "record_event"):
            self.tracer.record_event(kind, **data)

    def _record_call(self, agent: str, resp: LLMResponse) -> None:
        if self.tracer is not None and hasattr(self.tracer, "record_llm_call"):
            self.tracer.record_llm_call(
                agent=agent,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                latency_s=resp.latency_s,
                attempts=resp.attempts,
                cost_usd=resp.cost_usd,
                model=resp.model,
            )

    def _compute_cost(self, tokens_in: int, tokens_out: int) -> float:
        return (
            (tokens_in / 1_000_000.0) * self.settings.price_in_per_m
            + (tokens_out / 1_000_000.0) * self.settings.price_out_per_m
        )

    def complete(
        self,
        agent: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Execute a chat completion with budget check, exponential backoff, and trace logging."""
        estimated_in = max(1, sum(estimate_tokens(m.get("content", "")) for m in messages))
        self._reserve_budget(agent=agent, estimated_in=estimated_in)

        start = time.perf_counter()
        last_exc: Exception | None = None
        total_attempts = 1 + max(0, self.max_retries)

        try:
            for attempt in range(1, total_attempts + 1):
                try:
                    raw = self.backend.create(
                        messages=messages,
                        model=self.model,
                        temperature=temperature,
                        timeout=self.timeout,
                    )
                    latency_s = time.perf_counter() - start
                    tokens_in = raw.tokens_in if raw.tokens_in is not None else estimated_in
                    tokens_out = (
                        raw.tokens_out
                        if raw.tokens_out is not None
                        else estimate_tokens(raw.text)
                    )
                    self._reconcile_budget(estimated_in, tokens_in + tokens_out)
                    cost_usd = self._compute_cost(tokens_in, tokens_out)
                    resp = LLMResponse(
                        content=raw.text,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        attempts=attempt,
                        latency_s=latency_s,
                        cost_usd=cost_usd,
                        model=self.model,
                    )
                    self._record_call(agent, resp)
                    return resp
                except Exception as exc:
                    last_exc = exc
                    if attempt >= total_attempts or not _is_retryable_error(exc):
                        raise
                    delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                    jitter = random.uniform(0.0, delay * 0.25) if delay > 0 else 0.0
                    sleep_for = delay + jitter
                    self._emit_event(
                        "llm_retry",
                        agent=agent,
                        attempt=attempt,
                        delay_s=round(sleep_for, 4),
                        error=str(exc),
                    )
                    if sleep_for > 0:
                        self._sleep(sleep_for)
        except Exception:
            self._release_reservation(estimated_in)
            raise

        # Unreachable, but satisfies static type checkers cleanly.
        assert last_exc is not None
        raise last_exc

    def complete_json(
        self,
        agent: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Call the LLM and parse a JSON object, making at most ONE automatic repair call."""
        first = self.complete(agent=agent, messages=messages, temperature=temperature)
        try:
            return extract_json(first.content), first
        except JSONParseError as first_err:
            self._emit_event(
                "json_repair",
                agent=agent,
                error=str(first_err),
            )
            repair_messages = [
                *messages,
                {"role": "assistant", "content": first.content},
                {
                    "role": "user",
                    "content": (
                        "Your previous response was not valid JSON. "
                        "Reply with ONLY a valid JSON object, with no markdown fences or extra text."
                    ),
                },
            ]
            second = self.complete(agent=agent, messages=repair_messages, temperature=0.0)
            parsed = extract_json(second.content)
            combined = LLMResponse(
                content=second.content,
                tokens_in=first.tokens_in + second.tokens_in,
                tokens_out=first.tokens_out + second.tokens_out,
                attempts=first.attempts + second.attempts,
                latency_s=first.latency_s + second.latency_s,
                cost_usd=first.cost_usd + second.cost_usd,
                model=second.model,
            )
            return parsed, combined
