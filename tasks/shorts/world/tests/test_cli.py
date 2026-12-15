"""Tests which image provider the CLI picks for an episode.

The point of the precedence is safety: an episode can pin itself to the free
mock so ``--spend`` on a test episode never reaches a paid backend, while the
``--provider`` flag still allows a deliberate override.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from studio.cli import resolve_provider_name
from studio.episode import Episode, load_episode
from studio.providers.base import JSONValue

REPO_ROOT = Path(__file__).resolve().parents[1]


def _with_series_provider(series_data: dict[str, JSONValue], name: str) -> None:
    """Sets the series' image provider in the fixture data (mutates it in place)."""
    series_data["models"]["image"]["provider"] = name  # type: ignore[index]


def test_series_provider_is_the_default(
    make_episode: Callable[[], Episode], series_data: dict[str, JSONValue]
) -> None:
    """With no episode or flag override, the series' choice is used."""
    _with_series_provider(series_data, "hf-fal-ai")
    assert resolve_provider_name(make_episode(), None) == "hf-fal-ai"


def test_episode_provider_overrides_series(
    make_episode: Callable[[], Episode],
    plan_data: dict[str, JSONValue],
    series_data: dict[str, JSONValue],
) -> None:
    """An episode's ``provider:`` wins over the series."""
    _with_series_provider(series_data, "hf-fal-ai")
    plan_data["provider"] = "mock"
    assert resolve_provider_name(make_episode(), None) == "mock"


def test_flag_overrides_episode(
    make_episode: Callable[[], Episode], plan_data: dict[str, JSONValue]
) -> None:
    """``--provider`` wins over the episode, for a deliberate real run."""
    plan_data["provider"] = "mock"
    assert resolve_provider_name(make_episode(), "hf-fal-ai") == "hf-fal-ai"


def test_example_episode_is_pinned_to_mock() -> None:
    """The committed example episode can't spend real money without ``--provider``."""
    episode = load_episode(REPO_ROOT / "episodes" / "example", REPO_ROOT / "series")
    assert episode.plan.provider == "mock"  # the episode pins itself, not just the series
    assert resolve_provider_name(episode, None) == "mock"
