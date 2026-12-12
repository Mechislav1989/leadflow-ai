"""Discovery tests: seeds loading, dedup, DuckDuckGo parsing."""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

import httpx
import pytest
import respx
from src.contracts import Candidate, DiscoverySource
from src.discovery.search import DuckDuckGoSearch, extract_real_url
from src.discovery.seeds import load_seeds
from src.discovery.service import SeedDiscovery
from src.exceptions import DiscoveryError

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


class TestSeedDiscovery:
    async def test_limit_applies(self, tmp_path: Path) -> None:
        path = _write_seeds(tmp_path, "https://a.com\nhttps://b.com\nhttps://c.com\n")
        discovery = SeedDiscovery(path)
        candidates = await discovery.discover(2)
        assert len(candidates) == 2

    @respx.mock
    async def test_search_results_merged_and_deduped(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        path = _write_seeds(tmp_path, "https://shop-x.example.com\n")
        respx_mock = respx.get(url__startswith="https://html.duckduckgo.com").mock(
            return_value=httpx.Response(200, text=read_fixture("ddg.html"))
        )
        search = DuckDuckGoSearch(http_client, "test query", min_interval_seconds=0)
        discovery = SeedDiscovery(path, search=search)
        candidates = await discovery.discover(10)
        assert respx_mock.called
        # shop-x comes from seeds, search adds shop-y; junk links are dropped
        assert sorted(c.domain for c in candidates) == [
            "shop-x.example.com",
            "shop-y.example.com",
        ]
        assert candidates[1].discovered_via is DiscoverySource.SEARCH

    async def test_search_failure_does_not_break_discovery(
        self, tmp_path: Path, http_client: httpx.AsyncClient
    ) -> None:
        path = _write_seeds(tmp_path, "https://a.com\n")

        class FailingSearch(DuckDuckGoSearch):
            async def search(self, limit: int) -> list[Candidate]:
                raise DiscoveryError("boom")

        discovery = SeedDiscovery(path, search=FailingSearch(http_client, "q"))
        candidates = await discovery.discover(5)
        assert [c.domain for c in candidates] == ["a.com"]


class TestExtractRealUrl:
    def test_unwraps_uddg(self) -> None:
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fshop-x.example.com%2F&rut=abc"
        assert extract_real_url(href) == "https://shop-x.example.com/"

    def test_direct_http_url(self) -> None:
        assert extract_real_url("https://a.com/") == "https://a.com/"

    def test_relative_url_rejected(self) -> None:
        assert extract_real_url("/some/path") is None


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
