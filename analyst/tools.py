"""Free web search (DuckDuckGo + Wikipedia REST API) and source deduplication helpers."""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from ddgs import DDGS

from analyst.guardrails import clean_snippet

USER_AGENT = "AIAnalystCrew/0.1 (https://github.com/ai-analyst-crew; educational portfolio project)"


@dataclass(frozen=True)
class RawSource:
    """A sanitized web or Wikipedia source before global numbering."""

    title: str
    url: str
    snippet: str
    source_type: str = "web"


class SearchTool(Protocol):
    """Protocol for search tools so real web calls and offline test fakes share one interface."""

    def search_web(self, query: str, max_results: int = 4) -> list[RawSource]:
        ...

    def fetch_wikipedia_summary(self, company: str) -> RawSource | None:
        ...


class WebSearchTool:
    """Free search tool backed by DuckDuckGo (`ddgs`) and Wikipedia REST summary API."""

    def __init__(self, timeout: float = 10.0, tracer: Any | None = None) -> None:
        self.timeout = timeout
        self.tracer = tracer

    def search_web(self, query: str, max_results: int = 4) -> list[RawSource]:
        """Run a DuckDuckGo text search and sanitize every returned snippet."""
        results: list[RawSource] = []
        with DDGS(timeout=int(self.timeout)) as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
        for hit in hits:
            url = str(hit.get("href") or hit.get("url") or "").strip()
            title = str(hit.get("title") or url or "Untitled").strip()
            body = str(hit.get("body") or hit.get("snippet") or "").strip()
            cleaned = clean_snippet(body, tracer=self.tracer)
            if url and cleaned:
                results.append(
                    RawSource(title=title, url=url, snippet=cleaned, source_type="web")
                )
        return results

    def fetch_wikipedia_summary(self, company: str) -> RawSource | None:
        """Fetch the Wikipedia REST summary for a company with a compliant User-Agent."""
        slug = urllib.parse.quote(company.strip().replace(" ", "_"), safe="")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(url, headers=headers)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if data.get("type") == "disambiguation":
                return None
            extract = clean_snippet(str(data.get("extract") or ""), tracer=self.tracer)
            if not extract:
                return None
            page_url = (
                data.get("content_urls", {}).get("desktop", {}).get("page")
                or f"https://en.wikipedia.org/wiki/{slug}"
            )
            title = str(data.get("title") or company).strip()
            return RawSource(
                title=f"{title} - Wikipedia",
                url=str(page_url),
                snippet=extract,
                source_type="wikipedia",
            )
        except Exception as exc:
            if self.tracer is not None and hasattr(self.tracer, "record_event"):
                self.tracer.record_event("wikipedia_error", company=company, error=str(exc))
            return None


class FakeSearchTool:
    """Deterministic offline search tool for tests and mock runs."""

    def __init__(self, fail_queries_containing: str | None = None) -> None:
        self.fail_queries_containing = fail_queries_containing

    def search_web(self, query: str, max_results: int = 4) -> list[RawSource]:
        if self.fail_queries_containing and self.fail_queries_containing.lower() in query.lower():
            raise RuntimeError(f"Simulated search failure for query: {query}")

        base_slug = urllib.parse.quote(query.split()[0].lower(), safe="")
        candidates = [
            RawSource(
                title=f"Company Profile - {query[:40]}",
                url=f"https://example.com/{base_slug}/overview",
                snippet=clean_snippet(
                    f"Profile data for {query}. Founded with strong enterprise growth and global operations."
                ),
                source_type="web",
            ),
            RawSource(
                title=f"Financials & Market Analysis - {query[:30]}",
                url=f"https://example.com/{base_slug}/financials",
                snippet=clean_snippet(
                    f"Revenue, headcount, and competitor analysis for {query}."
                ),
                source_type="web",
            ),
        ]
        return candidates[:max_results]

    def fetch_wikipedia_summary(self, company: str) -> RawSource | None:
        slug = urllib.parse.quote(company.strip().replace(" ", "_"), safe="")
        return RawSource(
            title=f"{company} - Wikipedia",
            url=f"https://en.wikipedia.org/wiki/{slug}",
            snippet=clean_snippet(
                f"{company} is a major publicly known company providing products and services globally."
            ),
            source_type="wikipedia",
        )


def _normalize_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, parsed.query, ""))


def merge_and_dedup_sources(
    worker_outputs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge worker-local sources into one global 1-indexed list and remap all fact citations.

    Each item in `worker_outputs` has:
      - `sources`: list of dicts `{"local_id": int, "title": str, "url": str, "snippet": str, "source_type": str}`
      - `facts`: list of dicts `{"fact": str, "sources": list[int]}`
    """
    global_sources: list[dict[str, Any]] = []
    url_to_global_id: dict[str, int] = {}
    remapped_facts: list[dict[str, Any]] = []

    for worker in worker_outputs:
        local_to_global: dict[int, int] = {}
        for src in worker.get("sources", []):
            url = str(src.get("url") or "").strip()
            if not url:
                continue
            norm = _normalize_url(url)
            if norm not in url_to_global_id:
                gid = len(global_sources) + 1
                url_to_global_id[norm] = gid
                global_sources.append(
                    {
                        "id": gid,
                        "title": str(src.get("title") or "Untitled").strip(),
                        "url": url,
                        "snippet": str(src.get("snippet") or "").strip(),
                        "source_type": str(src.get("source_type") or "web"),
                    }
                )
            local_id = int(src["local_id"])
            local_to_global[local_id] = url_to_global_id[norm]

        for fact_item in worker.get("facts", []):
            fact_text = str(fact_item.get("fact") or "").strip()
            if not fact_text:
                continue
            mapped_ids: list[int] = []
            seen: set[int] = set()
            for lid in fact_item.get("sources", []):
                try:
                    gid = local_to_global.get(int(lid))
                except (TypeError, ValueError):
                    gid = None
                if gid is not None and gid not in seen:
                    seen.add(gid)
                    mapped_ids.append(gid)
            if mapped_ids:
                remapped_facts.append({"fact": fact_text, "sources": mapped_ids})

    return global_sources, remapped_facts
