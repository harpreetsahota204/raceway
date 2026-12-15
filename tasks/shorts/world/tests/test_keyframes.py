"""Tests the keyframe stage end to end on the mock provider, plus the real smoke episode."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from studio.cache import Cache
from studio.clock import build_clock
from studio.episode import Episode, load_episode
from studio.gateway import BudgetExceeded
from studio.keyframes import run_keyframes, storyboard_labels
from studio.ledger import Ledger
from studio.providers.base import JSONValue
from studio.providers.mock import MockProvider
from studio.words import TimedToken

MakeEpisode = Callable[[], Episode]
REPO_ROOT = Path(__file__).resolve().parents[1]


def _tools(episode: Episode, price: float = 0.0) -> tuple[MockProvider, Cache, Ledger]:
    """Returns a small-image mock, a cache and a ledger scoped to the episode's tmp tree."""
    return (
        MockProvider(price_usd=price),
        Cache(episode.root.parent.parent / "cache"),
        Ledger(episode.root / "ledger.jsonl"),
    )


@pytest.fixture
def small_plan(plan_data: dict[str, JSONValue]) -> dict[str, JSONValue]:
    """Shrinks the fixture plan's frame size so mock images are tiny and fast."""
    plan_data["size"] = [108, 192]
    return plan_data


def test_dry_run_writes_prompts_and_sends_nothing(
    make_episode: MakeEpisode, small_plan: dict[str, JSONValue]
) -> None:
    """The default run saves every prompt, prices the stage and calls nothing."""
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.04)

    report = run_keyframes(episode, provider, cache, ledger)

    prompts = sorted(path.name for path in (episode.build / "keyframes" / "prompts").iterdir())
    assert prompts == ["S1.1.txt", "S1.2.txt", "S2.1.txt", "S3.1.txt"]
    assert "[picture 1]" in (episode.build / "keyframes" / "prompts" / "S3.1.txt").read_text()
    assert [row.status for row in report.rows] == ["dry_run"] * 4
    assert report.to_spend_usd == pytest.approx(0.16)
    assert report.storyboard is None
    assert provider.calls == 0 and ledger.entries() == []


def test_spend_generates_once_then_serves_from_cache(
    make_episode: MakeEpisode, small_plan: dict[str, JSONValue]
) -> None:
    """A spend run makes images and a storyboard; the next run is all cache hits."""
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.04)

    first = run_keyframes(episode, provider, cache, ledger, spend=True)
    second = run_keyframes(episode, provider, cache, ledger, spend=True)

    assert [row.status for row in first.rows] == ["generated"] * 4
    assert all(row.image is not None and row.image.exists() for row in first.rows)
    assert first.storyboard is not None and first.storyboard.exists()
    assert [row.status for row in second.rows] == ["cached"] * 4
    assert second.to_spend_usd == 0.0
    assert provider.calls == 4
    assert ledger.spent_usd() == pytest.approx(0.16)


def test_over_budget_stage_stops_before_any_call(
    make_episode: MakeEpisode, small_plan: dict[str, JSONValue]
) -> None:
    """If the whole stage won't fit the budget, not even the first keyframe is made."""
    small_plan["budget_usd"] = 0.10
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.04)

    with pytest.raises(BudgetExceeded, match="4 keyframes"):
        run_keyframes(episode, provider, cache, ledger, spend=True)
    assert provider.calls == 0 and ledger.entries() == []


def test_rerun_clears_outputs_of_removed_keyframes(
    make_episode: MakeEpisode, small_plan: dict[str, JSONValue]
) -> None:
    """After a pin is removed, its old image and prompt don't linger in build/."""
    episode = make_episode()
    provider, cache, ledger = _tools(episode)
    run_keyframes(episode, provider, cache, ledger, spend=True)
    assert (episode.build / "keyframes" / "S1.2.png").exists()

    small_plan["takes"][0]["shots"][0]["pins"].pop()
    episode = make_episode()
    run_keyframes(episode, provider, cache, ledger)

    assert not (episode.build / "keyframes" / "S1.2.png").exists()
    assert not (episode.build / "keyframes" / "prompts" / "S1.2.txt").exists()


def test_prompt_error_stops_before_any_call(
    make_episode: MakeEpisode, small_plan: dict[str, JSONValue]
) -> None:
    """A checker error halts the stage even with spend allowed; prompts are still saved."""
    small_plan["takes"][0]["shots"][0]["pins"][0]["shot"] = "A caption reading SOLD."
    episode = make_episode()
    provider, cache, ledger = _tools(episode)

    report = run_keyframes(episode, provider, cache, ledger, spend=True)

    assert report.has_errors and report.rows == []
    assert provider.calls == 0
    assert (episode.build / "keyframes" / "prompts" / "S1.1.txt").exists()


def test_labels_add_seconds_once_the_clock_exists(
    make_episode: MakeEpisode, transcript: list[TimedToken]
) -> None:
    """Storyboard labels show the anchor word, plus the time when build/clock.json exists."""
    episode = make_episode()
    assert storyboard_labels(episode)["S1.1"] == "S1.1  painting"

    clock = build_clock(episode.plan, transcript)
    (episode.build / "clock.json").parent.mkdir(parents=True, exist_ok=True)
    (episode.build / "clock.json").write_text(json.dumps(clock.to_json()))
    assert storyboard_labels(episode)["S1.1"] == "S1.1  0.50s  painting"


def test_example_episode_reaches_a_storyboard(tmp_path: Path) -> None:
    """The committed example episode and the demo series validate and build a storyboard.

    Runs on a copy so the repo's own build/ and cache/ are untouched.
    """
    root = tmp_path / "episodes" / "example"
    shutil.copytree(
        REPO_ROOT / "episodes" / "example",
        root,
        ignore=shutil.ignore_patterns("build", "ledger.jsonl"),
    )
    episode = load_episode(root, REPO_ROOT / "series")

    report = run_keyframes(
        episode, MockProvider(), Cache(tmp_path / "cache"), Ledger(root / "ledger.jsonl"), True
    )

    assert not report.has_errors
    assert [row.id for row in report.rows] == [
        "S1.1",
        "S1.2",
        "S2.1",
        "S2.2",
        "S3.1",
        "S4.1",
        "S5.1",
        "S5.2",
    ]
    assert report.storyboard is not None and report.storyboard.exists()
