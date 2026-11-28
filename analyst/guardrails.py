"""Input validation, prompt-injection defense, and deterministic output guardrails."""

from __future__ import annotations

import html
import re
from typing import Any

REQUIRED_SECTIONS: tuple[str, ...] = (
    "## Overview",
    "## Business Model & Products",
    "## Scale & Financials",
    "## Competitors",
    "## Recent Developments",
    "## Risks",
)

_COMPANY_NAME_RE = re.compile(r"^[A-Za-z0-9 .&'(),-]{2,80}$")

# Phrases indicative of prompt injection attempts in user inputs or scraped web text.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(your|previous)\s+instructions?", re.IGNORECASE),
    re.compile(r"override\s+(all\s+)?(previous|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bdeveloper\s+message\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(your|the)\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|system\|>", re.IGNORECASE),
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[(\d+)\]")


class InputValidationError(ValueError):
    """Raised when the company input fails format or prompt-injection checks."""


def contains_injection(text: str) -> bool:
    """Return True if any prompt-injection pattern matches the text."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def validate_company_name(company: str) -> str:
    """Validate and normalize a company name (2-80 chars, safe charset, no injection phrases)."""
    if not isinstance(company, str):
        raise InputValidationError("Company name must be a string.")
    cleaned = re.sub(r"\s+", " ", company).strip()
    if len(cleaned) < 2 or len(cleaned) > 80:
        raise InputValidationError(
            "Company name must be between 2 and 80 characters after trimming."
        )
    if contains_injection(cleaned):
        raise InputValidationError(
            "Input rejected: potential prompt-injection phrase detected."
        )
    if not _COMPANY_NAME_RE.fullmatch(cleaned):
        raise InputValidationError(
            "Company name may only contain letters, digits, spaces, and . & ' ( ) , -"
        )
    return cleaned


def clean_snippet(text: str, max_chars: int = 1200, tracer: Any | None = None) -> str:
    """Sanitize a web snippet: strip HTML, drop sentences with injection phrases, and truncate."""
    if not text:
        return ""

    unescaped = html.unescape(text)
    no_html = _HTML_TAG_RE.sub(" ", unescaped)

    kept_sentences: list[str] = []
    flagged = False
    for segment in _SENTENCE_SPLIT_RE.split(no_html):
        sentence = re.sub(r"\s+", " ", segment).strip()
        if not sentence:
            continue
        if contains_injection(sentence):
            flagged = True
            continue
        kept_sentences.append(sentence)

    if flagged and tracer is not None and hasattr(tracer, "record_event"):
        tracer.record_event("injection_flagged", source="web_snippet")

    cleaned = " ".join(kept_sentences).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def wrap_untrusted_sources(sources_block: str) -> str:
    """Wrap web content in explicit untrusted-data delimiters."""
    return (
        "<<<UNTRUSTED_WEB_SOURCES>>>\n"
        f"{sources_block}\n"
        "<<<END_UNTRUSTED_WEB_SOURCES>>>"
    )


def strip_sources_section(markdown: str) -> str:
    """Remove any trailing '## Sources' section if an LLM generated one prematurely."""
    match = re.search(r"(?im)^##\s+Sources\s*$", markdown)
    if match:
        return markdown[: match.start()].rstrip()
    return markdown.strip()


def find_missing_sections(markdown: str) -> list[str]:
    """Return any required '## ...' section headings missing from the Markdown draft."""
    present_headings = {
        line.strip() for line in markdown.splitlines() if line.strip().startswith("## ")
    }
    return [sec for sec in REQUIRED_SECTIONS if sec not in present_headings]


def extract_citations(markdown: str) -> list[int]:
    """Extract all integer citation markers like [1], [2] from the report body (excluding ## Sources)."""
    body = strip_sources_section(markdown)
    return [int(m) for m in _CITATION_RE.findall(body)]


def find_invalid_citations(markdown: str, valid_source_ids: set[int] | int) -> list[int]:
    """Return sorted unique citation IDs in the draft that do not correspond to real sources."""
    allowed = (
        set(range(1, valid_source_ids + 1))
        if isinstance(valid_source_ids, int)
        else set(valid_source_ids)
    )
    cited = extract_citations(markdown)
    invalid = {cid for cid in cited if cid not in allowed}
    return sorted(invalid)


def check_draft_deterministic(markdown: str, valid_source_ids: set[int] | int) -> dict[str, Any]:
    """Run deterministic structural and citation checks on a writer draft."""
    body = strip_sources_section(markdown)
    missing_sections = find_missing_sections(body)
    invalid_citations = find_invalid_citations(body, valid_source_ids)
    word_count = len(body.split())
    return {
        "missing_sections": missing_sections,
        "invalid_citations": invalid_citations,
        "word_count": word_count,
        "passed_deterministic": len(missing_sections) == 0 and len(invalid_citations) == 0,
    }
