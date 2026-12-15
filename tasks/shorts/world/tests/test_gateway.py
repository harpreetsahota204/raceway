"""Tests the gateway's promises: dry run by default, cache, budget, ledger.

These are the guarantees that make it safe to build the pipeline before
spending anything, so each one gets a direct test. A local fake stands in for
any paid backend; the gateway never knows the difference.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from studio.cache import Cache, request_key
from studio.gateway import BudgetExceeded, Gateway
from studio.ledger import Ledger
from studio.providers.base import GenerationRequest, ProviderError


class FakeProvider:
    """A deterministic local provider: writes a placeholder and "charges" its price."""

    name = "fake"

    def __init__(self, price_usd: float = 0.04) -> None:
        """Creates the fake; ``price_usd`` is both its estimate and its charge."""
        self.price_usd = price_usd
        self.calls = 0

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns the flat price for every request."""
        return self.price_usd

    def extension(self, request: GenerationRequest) -> str:
        """Returns the output extension for the request's kind."""
        return "png" if request.kind == "image" else "mp4"

    def generate(self, request: GenerationRequest, scratch: Path) -> float:
        """Writes a placeholder output and returns the charge."""
        self.calls += 1
        scratch.write_bytes(b"fake output")
        return self.price_usd


def _request(prompt: str = "a bar at night", **params: int | list[int]) -> GenerationRequest:
    """Builds a small image request; ``params`` override the 64x64 default size."""
    return GenerationRequest(
        kind="image",
        model="fake-1",
        prompt=prompt,
        stage="keyframes",
        params={"size": [64, 64], **params},
    )


def _gateway(tmp_path: Path, budget: float = 1.0, spend: bool = True) -> Gateway:
    """Builds a gateway with its cache and ledger inside ``tmp_path``."""
    return Gateway(Cache(tmp_path / "cache"), Ledger(tmp_path / "ledger.jsonl"), budget, spend)


def test_dry_run_is_default_and_calls_nothing(tmp_path: Path) -> None:
    """A gateway built without ``spend`` never reaches the provider or the ledger."""
    gateway = Gateway(Cache(tmp_path / "cache"), Ledger(tmp_path / "ledger.jsonl"), 1.0)
    provider = FakeProvider(price_usd=0.04)

    result = gateway.run(_request(), provider)

    assert result.status == "dry_run"
    assert result.estimate_usd == pytest.approx(0.04)
    assert result.path is None
    assert provider.calls == 0
    assert gateway.ledger.entries() == []


def test_generate_then_cache_hit_is_free(tmp_path: Path) -> None:
    """The second identical request is served from cache without calling the provider."""
    gateway = _gateway(tmp_path)
    provider = FakeProvider(price_usd=0.04)

    first = gateway.run(_request(), provider)
    second = gateway.run(_request(), provider)

    assert first.status == "generated" and first.path is not None and first.path.exists()
    assert second.status == "cached" and second.path == first.path
    assert second.cost_usd == 0.0
    assert provider.calls == 1
    assert gateway.ledger.spent_usd() == pytest.approx(0.04)
    assert (first.path.parent / "request.json").exists()


def test_cache_survives_a_new_gateway(tmp_path: Path) -> None:
    """A later session (new gateway, even in dry run) still sees earlier outputs."""
    _gateway(tmp_path).run(_request(), FakeProvider())
    result = _gateway(tmp_path, spend=False).run(_request(), FakeProvider())
    assert result.status == "cached"


def test_budget_blocks_before_calling(tmp_path: Path) -> None:
    """A call that would exceed the budget is refused and never reaches the provider."""
    gateway = _gateway(tmp_path, budget=0.10)
    provider = FakeProvider(price_usd=0.06)

    gateway.run(_request("one"), provider)
    with pytest.raises(BudgetExceeded):
        gateway.run(_request("two"), provider)

    assert provider.calls == 1
    assert gateway.ledger.spent_usd() == pytest.approx(0.06)


def test_failure_is_logged_at_estimate_and_reraised(tmp_path: Path) -> None:
    """A failing call is charged at its estimate, leaves no cache entry, and re-raises."""
    gateway = _gateway(tmp_path)
    video = GenerationRequest(kind="video", model="fake-1", prompt="pan", stage="motion")

    class FailingVideo(FakeProvider):
        """A fake that accepts video requests and then fails them."""

        def extension(self, request: GenerationRequest) -> str:
            """Returns ``mp4`` so the gateway gets as far as calling ``generate``."""
            return "mp4"

        def generate(self, request: GenerationRequest, scratch: Path) -> float:
            """Raises instead of producing output."""
            raise ProviderError("video is not built yet")

    with pytest.raises(ProviderError):
        gateway.run(video, FailingVideo(price_usd=0.5))

    [entry] = gateway.ledger.entries()
    assert entry["status"] == "failed" and entry["cost_usd"] == pytest.approx(0.5)
    assert entry["error"] is not None and "video" in entry["error"]
    assert gateway.cache.get(request_key("fake", video)) is None


def test_key_tracks_content_not_paths_or_stage(tmp_path: Path) -> None:
    """Keys change with prompt, params or input bytes; not with input path or stage."""
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    first.write_bytes(b"same pixels")
    second.write_bytes(b"same pixels")

    def keyed(path: Path, stage: str = "keyframes") -> str:
        """Returns the key of a request with one reference input."""
        request = GenerationRequest(
            kind="image", model="m", prompt="p", stage=stage, inputs=(path,)
        )
        return request_key("fake", request)

    assert keyed(first) == keyed(second) == keyed(first, stage="cast")
    second.write_bytes(b"different pixels")
    assert keyed(first) != keyed(second)
    assert request_key("fake", _request()) != request_key("fake", _request(size=[32, 32]))
    assert request_key("fake", _request()) != request_key("other", _request())
