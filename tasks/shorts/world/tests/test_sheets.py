"""Tests the character sheet stage on the mock provider."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from PIL import Image

from studio.cache import Cache
from studio.episode import Episode, EpisodeError
from studio.gateway import BudgetExceeded
from studio.ledger import Ledger
from studio.prompts import SHEET_SIZE
from studio.providers.base import GenerationRequest, JSONValue
from studio.providers.mock import MockProvider
from studio.sheets import run_sheets, sheet_targets

MakeEpisode = Callable[[], Episode]


def _tools(episode: Episode, price: float = 0.0) -> tuple[MockProvider, Cache, Ledger]:
    """Returns a mock, a cache and a ledger scoped to the episode's tmp tree."""
    return (
        MockProvider(price_usd=price),
        Cache(episode.root.parent.parent / "cache"),
        Ledger(episode.root / "ledger.jsonl"),
    )


@pytest.fixture
def unapproved(series_data: dict[str, JSONValue]) -> dict[str, JSONValue]:
    """Makes Ian a character with a likeness picture but no approved sheet yet."""
    series_data["cast"]["ian"].update(sheet=None, references=["cast/ian.png"])
    return series_data


def test_default_targets_skip_approved_sheets(
    make_episode: MakeEpisode, series_data: dict[str, JSONValue]
) -> None:
    """Without --cast, only characters in shots with no approved sheet are drawn."""
    assert sheet_targets(make_episode()) == []
    series_data["cast"]["ian"]["sheet"] = None
    assert sheet_targets(make_episode()) == ["ian"]


def test_explicit_cast_redraws_and_rejects_unknown(make_episode: MakeEpisode) -> None:
    """--cast draws a character even with a sheet; an unknown id is an error."""
    episode = make_episode()
    assert sheet_targets(episode, ["ian", "ian"]) == ["ian"]
    with pytest.raises(EpisodeError, match="unknown cast: zed"):
        sheet_targets(episode, ["zed"])


def test_dry_run_writes_the_prompt_and_prices_every_seed(
    make_episode: MakeEpisode, unapproved: dict[str, JSONValue]
) -> None:
    """The prompt attaches the likeness picture with its role; nothing is sent."""
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.05)

    report = run_sheets(episode, provider, cache, ledger)

    prompt = (episode.build / "sheets" / "ian" / "prompt.txt").read_text()
    assert prompt.startswith(f"[picture 1] {episode.series_dir / 'cast' / 'ian.png'}")
    assert "Character sheet: the same character drawn four times" in prompt
    assert "Picture 1 shows what Ian looks like" in prompt
    assert [(row.seed, row.status) for row in report.rows] == [
        (1, "dry_run"),
        (2, "dry_run"),
        (3, "dry_run"),
    ]
    assert report.to_spend_usd == pytest.approx(0.15)
    assert provider.calls == 0 and ledger.entries() == []


def test_spend_makes_candidates_and_a_grid_then_caches(
    make_episode: MakeEpisode, unapproved: dict[str, JSONValue]
) -> None:
    """Each seed is its own call and file; a rerun is all cache hits."""
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.05)

    first = run_sheets(episode, provider, cache, ledger, candidates=2, spend=True)
    second = run_sheets(episode, provider, cache, ledger, candidates=2, spend=True)

    images = [row.image for row in first.rows]
    assert images == [episode.build / "sheets" / "ian" / f"candidate-{n}.png" for n in (1, 2)]
    assert all(image is not None and Image.open(image).size == SHEET_SIZE for image in images)
    assert first.grid is not None and first.grid.exists()
    assert [row.status for row in second.rows] == ["cached", "cached"]
    assert provider.calls == 2
    assert ledger.spend_by_stage() == {"sheets": pytest.approx(0.10)}


def test_over_budget_stops_before_any_call(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue], unapproved: dict[str, JSONValue]
) -> None:
    """Three $0.50 candidates don't fit a $1 budget, so none is made."""
    plan_data["budget_usd"] = 1.0
    episode = make_episode()
    provider, cache, ledger = _tools(episode, price=0.5)

    with pytest.raises(BudgetExceeded, match="3 sheets"):
        run_sheets(episode, provider, cache, ledger, spend=True)
    assert provider.calls == 0


def test_style_words_in_char_stop_the_stage(
    make_episode: MakeEpisode, unapproved: dict[str, JSONValue]
) -> None:
    """The CHAR block is checked like a keyframe's; errors mean nothing is sent."""
    unapproved["cast"]["ian"]["block"] = "A man drawn with thick ink outlines."
    episode = make_episode()
    provider, cache, ledger = _tools(episode)

    report = run_sheets(episode, provider, cache, ledger, spend=True)

    assert report.has_errors and report.rows == []
    assert provider.calls == 0


def test_candidates_must_be_positive(make_episode: MakeEpisode) -> None:
    """Zero candidates is a usage error, not an empty success."""
    episode = make_episode()
    with pytest.raises(ValueError, match="at least 1"):
        run_sheets(episode, *_tools(episode), candidates=0)


def test_task_leads_and_model_override_reaches_the_provider(
    make_episode: MakeEpisode, unapproved: dict[str, JSONValue]
) -> None:
    """The make-a-new-picture task opens the prompt; --model replaces the series model."""
    episode = make_episode()
    _, cache, ledger = _tools(episode)
    models: list[str] = []

    class Recording(MockProvider):
        """A mock that remembers which model each priced request named."""

        def estimate_usd(self, request: GenerationRequest) -> float:
            """Records the model, then prices as the mock does."""
            models.append(request.model)
            return super().estimate_usd(request)

    run_sheets(episode, Recording(), cache, ledger, candidates=1, model="other-model")

    prompt = (episode.build / "sheets" / "ian" / "prompt.txt").read_text()
    order = ["Make a new picture", "Character sheet:", "Characters:", "Drawing style:"]
    positions = [prompt.index(marker) for marker in order]
    assert positions == sorted(positions)
    assert models == ["other-model"]
