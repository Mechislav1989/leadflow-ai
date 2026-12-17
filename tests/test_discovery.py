"""Discovery tests: seeds loading, multi-query search (DDG + Serper),
aggregation, dedup."""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path

import httpx
import pytest
import respx
from src.contracts import Candidate, DiscoverySource
from src.discovery.search import DuckDuckGoSearch, extract_real_url
from src.discovery.seeds import load_seeds
from src.discovery.serper import SerperSearch
from src.discovery.service import MultiSourceDiscovery
from src.exceptions import DiscoveryError
from src.resilience import RetryPolicy

from tests.conftest import make_candidate, read_fixture


def _write_seeds(tmp_path: Path, content: str) -> str:
    path = tmp_path / "seeds.txt"
    path.write_text(content, encoding="utf-8")
    return str(path)


class TestLoadSeeds:
    def test_happy_path(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "# comment\nhttps://a.com\nhttps://b.com\n")
        candidates = load_seeds(path)
        assert [c.domain for c in candidates] == ["a.com", "b.com"]
        assert all(c.discovered_via is DiscoverySource.SEED for c in candidates)

    def test_dedup_by_domain(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "https://a.com\nhttps://www.a.com\nhttps://a.com/x\n")
        candidates = load_seeds(path)
        assert len(candidates) == 1
        assert candidates[0].domain == "a.com"

    def test_invalid_lines_skipped(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "not a url\nhttps://b.com\nftp://x\n")
        candidates = load_seeds(path)
        assert [c.domain for c in candidates] == ["b.com"]

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(DiscoveryError):
            load_seeds(str(tmp_path / "nope.txt"))

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "# only comments\n\n")
        with pytest.raises(DiscoveryError):
            load_seeds(path)


class TestMultiSourceDiscovery:
    async def test_limit_applies(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "https://a.com\nhttps://b.com\nhttps://c.com\n")
        discovery = MultiSourceDiscovery(path)
        candidates = await discovery.discover(2)
        assert len(candidates) == 2

    async def test_excluded_domains_filtered_before_the_cut(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        """Known domains must not occupy candidate slots (ADR-009).

        The search pool is bigger than the limit (headroom), so after
        filtering out excluded domains the batch is still full.
        """

        class PoolSearch:
            def __init__(self) -> None:
                self.requested_limits: list[int] = []

            async def search(self, limit: int) -> list[Candidate]:
                self.requested_limits.append(limit)
                domains = [f"shop{i}.com" for i in range(limit)]
                return [make_candidate(f"https://{d}") for d in domains]

        pool = PoolSearch()
        discovery = MultiSourceDiscovery(str(tmp_path / "nope.txt"), search=pool)
        candidates = await discovery.discover(5, exclude_domains={"shop0.com", "shop1.com"})

        assert len(candidates) == 5  # full batch of NEW candidates
        assert {c.domain for c in candidates} == {f"shop{i}.com" for i in range(2, 7)}
        assert pool.requested_limits == [15]  # limit x SEARCH_HEADROOM

    async def test_seeds_also_filtered_by_exclusion(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "https://a.com\nhttps://b.com\n")
        discovery = MultiSourceDiscovery(path)
        candidates = await discovery.discover(5, exclude_domains={"a.com"})
        assert [c.domain for c in candidates] == ["b.com"]

    @respx.mock
    async def test_search_results_come_first_and_are_deduped(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        # shop-x is both in seeds and search results -> kept once, as SEARCH
        path = _write_seeds(tmp_path, "https://shop-x.example.com\nhttps://seed-only.com\n")
        respx_mock = respx.get(url__startswith="https://html.duckduckgo.com").mock(
            return_value=httpx.Response(200, text=read_fixture("ddg.html"))
        )
        search = DuckDuckGoSearch(http_client, ["test query"], min_interval_seconds=0)
        discovery = MultiSourceDiscovery(path, search=search)
        candidates = await discovery.discover(10)
        assert respx_mock.called
        # search results first (shop-x as search), seeds fill the rest
        domains = [c.domain for c in candidates]
        assert sorted(domains) == ["seed-only.com", "shop-x.example.com", "shop-y.example.com"]
        assert domains[0] == "shop-x.example.com"
        assert candidates[0].discovered_via is DiscoverySource.SEARCH
        assert candidates[0].source_query == "test query"

    async def test_missing_seeds_file_is_tolerated_with_search(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        class FakeSearch:
            async def search(self, limit: int) -> list[Candidate]:
                return [make_candidate("https://search-found.com")]

        discovery = MultiSourceDiscovery(str(tmp_path / "nope.txt"), search=FakeSearch())
        candidates = await discovery.discover(5)
        assert [c.domain for c in candidates] == ["search-found.com"]

    async def test_no_sources_at_all_raises(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        discovery = MultiSourceDiscovery(str(tmp_path / "nope.txt"))
        with pytest.raises(DiscoveryError, match="no candidates"):
            await discovery.discover(5)

    async def test_search_failure_falls_back_to_seeds(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        path = _write_seeds(tmp_path, "https://a.com\n")

        class FailingSearch(DuckDuckGoSearch):
            async def search(self, limit: int) -> list[Candidate]:
                raise DiscoveryError("boom")

        discovery = MultiSourceDiscovery(path, search=FailingSearch(http_client, ["q"]))
        candidates = await discovery.discover(5)
        assert [c.domain for c in candidates] == ["a.com"]


_FAST_RETRY = RetryPolicy(attempts=3, initial_wait=0.0, max_wait=0.0)


class TestInterleaveRoundRobin:
    def test_merges_by_position(self) -> None:
        from src.discovery.search import interleave_round_robin

        group_a = [make_candidate("https://a1.com"), make_candidate("https://a2.com")]
        group_b = [make_candidate("https://b1.com")]
        merged = interleave_round_robin([group_a, group_b])
        assert [c.domain for c in merged] == ["a1.com", "b1.com", "a2.com"]

    def test_empty_groups(self) -> None:
        from src.discovery.search import interleave_round_robin

        assert interleave_round_robin([]) == []
        assert interleave_round_robin([[], []]) == []


class TestDuckDuckGoSearch:
    @respx.mock
    async def test_all_queries_run_even_when_limit_is_small(
        self, http_client: httpx.AsyncClient
    ) -> None:
        """Diversity: every query runs, the batch is not filled by query #1."""
        route = respx.get(url__startswith="https://html.duckduckgo.com").mock(
            return_value=httpx.Response(200, text=read_fixture("ddg.html"))
        )
        search = DuckDuckGoSearch(http_client, ["query one", "query two"], min_interval_seconds=0)
        candidates = await search.search(limit=1)
        assert len(candidates) == 1
        assert route.call_count == 2  # both queries contributed their page

    @respx.mock
    async def test_results_merged_round_robin_across_queries(
        self, http_client: httpx.AsyncClient
    ) -> None:
        def page_for(domain: str) -> str:
            return (
                '<html><body><a class="result__a" href="https://duckduckgo.com/l/'
                f'?uddg=https%3A%2F%2F{domain}%2F&amp;rut=x">link</a></body></html>'
            )

        def handler(request: httpx.Request) -> httpx.Response:
            if "q=one" in str(request.url):
                return httpx.Response(200, text=page_for("aaa.example.com"))
            return httpx.Response(200, text=page_for("bbb.example.com"))

        respx.get(url__startswith="https://html.duckduckgo.com").mock(side_effect=handler)
        search = DuckDuckGoSearch(http_client, ["one", "two"], min_interval_seconds=0)
        candidates = await search.search(limit=10)
        # one candidate per query, alternating source attribution
        assert [c.source_query for c in candidates] == ["one", "two"]
        assert [c.domain for c in candidates] == ["aaa.example.com", "bbb.example.com"]

    @respx.mock
    async def test_empty_query_logged_not_fatal(self, http_client: httpx.AsyncClient) -> None:
        empty = "<html><body>no results (captcha?)</body></html>"

        def handler(request: httpx.Request) -> httpx.Response:
            if "q=good" in str(request.url):
                return httpx.Response(200, text=read_fixture("ddg.html"))
            return httpx.Response(200, text=empty)

        respx.get(url__startswith="https://html.duckduckgo.com").mock(side_effect=handler)
        search = DuckDuckGoSearch(http_client, ["empty", "good"], min_interval_seconds=0)
        groups = await search.search_all(per_query_limit=10)
        assert [c.domain for c in groups[0]] == []  # captcha/empty page: no results
        assert [c.domain for c in groups[1]] == ["shop-x.example.com", "shop-y.example.com"]

    @respx.mock
    async def test_second_query_used_when_first_page_insufficient(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.get(url__startswith="https://html.duckduckgo.com").mock(
            return_value=httpx.Response(200, text=read_fixture("ddg.html"))
        )
        search = DuckDuckGoSearch(http_client, ["query one", "query two"], min_interval_seconds=0)
        # the fixture has 2 unique domains per page; both queries return
        # the same domains -> globally deduped, first finder wins
        candidates = await search.search(limit=3)
        assert len(candidates) == 2
        assert route.call_count == 2
        assert {c.source_query for c in candidates} == {"query one"}  # first finder wins

    @respx.mock
    async def test_one_failing_query_does_not_kill_others(
        self, http_client: httpx.AsyncClient
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "q=fail" in str(request.url):
                return httpx.Response(500)
            return httpx.Response(200, text=read_fixture("ddg.html"))

        respx.get(url__startswith="https://html.duckduckgo.com").mock(side_effect=handler)
        search = DuckDuckGoSearch(
            http_client, ["fail", "good"], min_interval_seconds=0, retry_policy=_FAST_RETRY
        )
        candidates = await search.search(limit=10)
        assert [c.domain for c in candidates] == ["shop-x.example.com", "shop-y.example.com"]

    @respx.mock
    async def test_rate_limited_query_is_retried(self, http_client: httpx.AsyncClient) -> None:
        # 429 (throttled) is transient: first attempt rejected, retry succeeds
        route = respx.get(url__startswith="https://html.duckduckgo.com")
        route.side_effect = [
            httpx.Response(429),
            httpx.Response(200, text=read_fixture("ddg.html")),
        ]
        search = DuckDuckGoSearch(
            http_client, ["query"], min_interval_seconds=0, retry_policy=_FAST_RETRY
        )
        candidates = await search.search(limit=10)
        assert route.call_count == 2
        assert [c.domain for c in candidates] == ["shop-x.example.com", "shop-y.example.com"]

    @respx.mock
    async def test_persistent_500_exhausts_retries(self, http_client: httpx.AsyncClient) -> None:
        route = respx.get(url__startswith="https://html.duckduckgo.com").mock(
            return_value=httpx.Response(500)
        )
        search = DuckDuckGoSearch(
            http_client, ["query"], min_interval_seconds=0, retry_policy=_FAST_RETRY
        )
        candidates = await search.search(limit=10)
        assert candidates == []
        assert route.call_count == 3  # attempts exhausted, no results

    def test_empty_queries_rejected(self, http_client: httpx.AsyncClient) -> None:
        with pytest.raises(DiscoveryError):
            DuckDuckGoSearch(http_client, [])


class TestExtractRealUrl:
    def test_unwraps_uddg(self) -> None:
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fshop-x.example.com%2F&rut=abc"
        assert extract_real_url(href) == "https://shop-x.example.com/"

    def test_direct_http_url(self) -> None:
        assert extract_real_url("https://a.com/") == "https://a.com/"

    def test_relative_url_rejected(self) -> None:
        assert extract_real_url("/some/path") is None


class TestSerperSearch:
    """serper.dev backend: direct Google links, one POST per query."""

    def _payload(self, domains: list[str]) -> dict[str, object]:
        return {
            "organic": [
                {"title": f"{domain}", "link": f"https://{domain}/", "position": i}
                for i, domain in enumerate(domains, start=1)
            ]
        }

    @respx.mock
    async def test_results_parsed_with_query_attribution(
        self, http_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(url__startswith="https://google.serper.dev/search").mock(
            return_value=httpx.Response(200, json=self._payload(["shop-a.example.com"]))
        )
        search = SerperSearch(http_client, "key", ["sklep woocommerce"], retry_policy=_FAST_RETRY)
        candidates = await search.search(limit=10)
        assert [c.domain for c in candidates] == ["shop-a.example.com"]
        assert candidates[0].source_query == "sklep woocommerce"
        request = route.calls[0].request
        assert request.headers["X-API-KEY"] == "key"

    @respx.mock
    async def test_queries_merged_round_robin(self, http_client: httpx.AsyncClient) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if body["q"] == "one":
                return httpx.Response(200, json=self._payload(["aaa.example.com"]))
            return httpx.Response(200, json=self._payload(["bbb.example.com"]))

        respx.post(url__startswith="https://google.serper.dev/search").mock(side_effect=handler)
        search = SerperSearch(http_client, "key", ["one", "two"], retry_policy=_FAST_RETRY)
        candidates = await search.search(limit=10)
        assert [c.source_query for c in candidates] == ["one", "two"]

    @respx.mock
    async def test_one_failing_query_does_not_kill_others(
        self, http_client: httpx.AsyncClient
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if body["q"] == "fail":
                return httpx.Response(500)
            return httpx.Response(200, json=self._payload(["shop-b.example.com"]))

        respx.post(url__startswith="https://google.serper.dev/search").mock(side_effect=handler)
        search = SerperSearch(http_client, "key", ["fail", "good"], retry_policy=_FAST_RETRY)
        candidates = await search.search(limit=10)
        assert [c.domain for c in candidates] == ["shop-b.example.com"]

    @respx.mock
    async def test_non_json_body_raises_per_query(self, http_client: httpx.AsyncClient) -> None:
        respx.post(url__startswith="https://google.serper.dev/search").mock(
            return_value=httpx.Response(200, text="not json")
        )
        search = SerperSearch(http_client, "key", ["q"], retry_policy=_FAST_RETRY)
        candidates = await search.search(limit=10)  # logged + skipped, not raised
        assert candidates == []

    @respx.mock
    async def test_non_http_links_skipped(self, http_client: httpx.AsyncClient) -> None:
        payload = {
            "organic": [
                {"title": "x", "link": "javascript:alert(1)"},
                {"title": "y", "link": "https://good.example.com/"},
                {"title": "z", "link": None},
            ]
        }
        respx.post(url__startswith="https://google.serper.dev/search").mock(
            return_value=httpx.Response(200, json=payload)
        )
        search = SerperSearch(http_client, "key", ["q"], retry_policy=_FAST_RETRY)
        candidates = await search.search(limit=10)
        assert [c.domain for c in candidates] == ["good.example.com"]

    def test_requires_api_key_and_queries(self, http_client: httpx.AsyncClient) -> None:
        with pytest.raises(DiscoveryError):
            SerperSearch(http_client, "", ["q"])
        with pytest.raises(DiscoveryError):
            SerperSearch(http_client, "key", [])


class TestCandidateInvariant:
    def test_domain_must_match_url_host(self) -> None:
        from datetime import datetime

        from pydantic import ValidationError
        from src.contracts import Candidate

        with pytest.raises(ValidationError):
            Candidate(
                url="https://a.com",
                domain="b.com",
                discovered_via=DiscoverySource.SEED,
                discovered_at=datetime.now(UTC),
            )

    def test_www_stripped(self) -> None:
        assert make_candidate("https://www.shop.com").domain == "shop.com"
