"""Unit tests for config, JSON extraction/repair, retry backoff, token budget, and mock LLM."""

from __future__ import annotations

import pytest

from analyst.config import Settings
from analyst.llm import (
    BudgetExceeded,
    JSONParseError,
    LLMClient,
    MockLLMBackend,
    RawCompletion,
    extract_json,
)


class ScriptedBackend:
    """Test double that returns a scripted sequence of RawCompletions or exceptions."""

    def __init__(self, outcomes: list[RawCompletion | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def create(self, messages, model, temperature, timeout) -> RawCompletion:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_settings_provider_defaults_and_validation() -> None:
    mock_cfg = Settings(llm_provider="mock")
    assert mock_cfg.llm_model == "mock-analyst-v1"
    assert mock_cfg.api_key == "mock-key"

    groq_cfg = Settings(llm_provider="groq", groq_api_key="test-key")
    assert groq_cfg.base_url == "https://api.groq.com/openai/v1"
    assert groq_cfg.api_key == "test-key"

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        Settings(llm_provider="unknown-provider")

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        _ = Settings(llm_provider="groq", groq_api_key="").api_key


def test_extract_json_handles_fences_and_surrounding_text() -> None:
    raw = 'Here is the output:\n```json\n{"questions": ["Q1", "Q2"]}\n```\nHope that helps!'
    assert extract_json(raw) == {"questions": ["Q1", "Q2"]}

    with pytest.raises(JSONParseError):
        extract_json("not json at all")

    with pytest.raises(JSONParseError):
        extract_json('{"broken": [1, 2}')


def test_complete_json_triggers_single_repair_call() -> None:
    backend = ScriptedBackend(
        [
            RawCompletion(text="Sorry, here is the text without braces.", tokens_in=10, tokens_out=8),
            RawCompletion(text='{"status": "repaired", "count": 2}', tokens_in=20, tokens_out=10),
        ]
    )
    events: list[str] = []

    class StubTracer:
        def record_event(self, kind, **data):
            events.append(kind)

        def record_llm_call(self, **kwargs):
            pass

    client = LLMClient(
        Settings(llm_provider="mock"),
        backend=backend,
        tracer=StubTracer(),
        base_delay=0.0,
    )
    parsed, resp = client.complete_json("planner", [{"role": "user", "content": "Company: Acme"}])

    assert parsed == {"status": "repaired", "count": 2}
    assert backend.calls == 2
    assert events == ["json_repair"]
    assert resp.tokens_in == 30
    assert resp.tokens_out == 18


def test_complete_json_fails_after_one_repair_attempt() -> None:
    backend = ScriptedBackend(
        [
            RawCompletion(text="bad 1"),
            RawCompletion(text="still bad 2"),
        ]
    )
    client = LLMClient(Settings(llm_provider="mock"), backend=backend, base_delay=0.0)
    with pytest.raises(JSONParseError):
        client.complete_json("planner", [{"role": "user", "content": "test"}])
    assert backend.calls == 2


def test_retry_and_exponential_backoff_succeeds_after_two_failures() -> None:
    backend = ScriptedBackend(
        [
            RuntimeError("temporary 503"),
            TimeoutError("request timed out"),
            RawCompletion(text='{"ok": true}', tokens_in=12, tokens_out=5),
        ]
    )
    sleeps: list[float] = []
    client = LLMClient(
        Settings(llm_provider="mock", llm_max_retries=3),
        backend=backend,
        base_delay=0.1,
        max_delay=1.0,
        sleep_fn=sleeps.append,
    )

    resp = client.complete("researcher", [{"role": "user", "content": "hello"}])
    assert resp.content == '{"ok": true}'
    assert resp.attempts == 3
    assert backend.calls == 3
    assert len(sleeps) == 2
    assert sleeps[1] >= sleeps[0]


def test_budget_exceeded_prevents_over_budget_call() -> None:
    backend = ScriptedBackend(
        [
            RawCompletion(text="ok", tokens_in=40, tokens_out=40),
            RawCompletion(text="should not run", tokens_in=40, tokens_out=40),
        ]
    )
    client = LLMClient(
        Settings(llm_provider="mock", token_budget=100),
        backend=backend,
        base_delay=0.0,
    )

    client.complete("planner", [{"role": "user", "content": "short"}])
    assert client.tokens_used == 80

    # 100 chars -> ~25 estimated input tokens; 80 + 25 = 105 > 100 -> BudgetExceeded
    with pytest.raises(BudgetExceeded):
        client.complete("writer", [{"role": "user", "content": "x" * 100}])
    assert backend.calls == 1


def test_token_estimation_fallback_and_cost_calculation() -> None:
    backend = ScriptedBackend([RawCompletion(text="a" * 40, tokens_in=None, tokens_out=None)])
    client = LLMClient(
        Settings(llm_provider="mock", price_in_per_m=2.0, price_out_per_m=4.0),
        backend=backend,
        base_delay=0.0,
    )
    resp = client.complete("writer", [{"role": "user", "content": "b" * 80}])
    assert resp.tokens_in == 20
    assert resp.tokens_out == 10
    expected_cost = (20 / 1_000_000) * 2.0 + (10 / 1_000_000) * 4.0
    assert resp.cost_usd == pytest.approx(expected_cost)


def test_mock_backend_deterministic_roles() -> None:
    client = LLMClient(Settings(llm_provider="mock"))
    plan, _ = client.complete_json(
        "planner",
        [
            {"role": "system", "content": "You are the planner agent generating research questions."},
            {"role": "user", "content": "Company: Infosys"},
        ],
    )
    assert len(plan["questions"]) == 3

    c1, _ = client.complete_json(
        "critic",
        [
            {"role": "system", "content": "You are the critic agent grading against a rubric."},
            {"role": "user", "content": "Company: Infosys\nDraft: ..."},
        ],
    )
    c2, _ = client.complete_json(
        "critic",
        [
            {"role": "system", "content": "You are the critic agent grading against a rubric."},
            {"role": "user", "content": "Company: Infosys\nDraft: ..."},
        ],
    )
    assert c1["overall"] == 5.0 and c1["verdict"] == "revise"
    assert c2["overall"] == 8.5 and c2["verdict"] == "pass"
