"""Tests that a plan and its series are merged and cross-checked correctly."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from studio.episode import Episode, EpisodeError
from studio.providers.base import JSONValue

MakeEpisode = Callable[[], Episode]


def _png(path: Path) -> None:
    """Writes a tiny real PNG at ``path``, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)


def test_lookups_resolve_series_and_episode_ids(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue], tmp_path: Path
) -> None:
    """Series cast sheets resolve against the series folder, episode cast against the episode."""
    plan_data["cast"] = {
        "rosa": {"name": "Rosa", "block": "A baker.", "sheet": "rosa.png", "references": ["r.jpg"]}
    }
    _png(tmp_path / "episodes" / "ep" / "rosa.png")
    _png(tmp_path / "episodes" / "ep" / "r.jpg")
    episode = make_episode()

    ian, ian_sheet = episode.cast_member("ian")
    rosa, rosa_sheet = episode.cast_member("rosa")
    assert ian.name == "Ian" and ian_sheet == episode.series_dir / "cast" / "ian.png"
    assert rosa.name == "Rosa" and rosa_sheet == episode.root / "rosa.png"
    assert episode.cast_references("rosa") == (episode.root / "r.jpg",)
    assert episode.cast_references("ian") == ()
    assert episode.set_sentence("bar") == "A brasserie at night."
    assert [ref.id for ref in episode.pins()] == ["S1.1", "S1.2", "S2.1", "S3.1"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda plan, series: plan["takes"][1].update(set="moon"), "unknown set 'moon'"),
        (lambda plan, series: plan["takes"][1]["shots"][0].update(cast=["zed"]), "unknown cast"),
        (lambda plan, series: plan.update(sets={"bar": "Another bar."}), "set ids defined in both"),
        (lambda plan, series: plan.update(series="missing"), "has no series.yaml"),
        (
            lambda plan, series: series["cast"]["ian"].update(references=["me.png"]),
            "cast ian: no file .*me.png",
        ),
        (lambda plan, series: series["cast"]["ian"].update(sheet="gone.png"), "no file"),
    ],
    ids=["unknown-set", "unknown-cast", "id-clash", "missing-series", "no-reference", "no-sheet"],
)
def test_broken_references_are_rejected(
    make_episode: MakeEpisode,
    plan_data: dict[str, JSONValue],
    series_data: dict[str, JSONValue],
    mutate: Callable[[dict[str, JSONValue], dict[str, JSONValue]], object],
    message: str,
) -> None:
    """Each broken cross-reference fails at load time and names the problem."""
    mutate(plan_data, series_data)
    with pytest.raises(EpisodeError, match=message):
        make_episode()


def test_pin_cast_must_come_from_the_shot(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue]
) -> None:
    """A keyframe can narrow the shot's cast but not add someone new."""
    plan_data["takes"][0]["shots"][0]["pins"][0]["cast"] = ["ian"]
    with pytest.raises(ValidationError, match="not in the shot's cast"):
        make_episode()


def test_series_rejects_bad_palette_and_banned_case(
    make_episode: MakeEpisode, series_data: dict[str, JSONValue]
) -> None:
    """Palette entries must be hex codes; banned phrases must be lowercase to match."""
    series_data["palette"] = {"teal": "tealish"}
    with pytest.raises(ValidationError, match="#RRGGBB"):
        make_episode()
    series_data["palette"] = {}
    series_data["banned"] = ["Lens Flare"]
    with pytest.raises(ValidationError, match="lowercase"):
        make_episode()


def test_text_model_is_used_only_without_references(
    make_episode: MakeEpisode, series_data: dict[str, JSONValue]
) -> None:
    """A frame with reference pictures uses ``model``; one without uses ``text_model``."""
    series_data["models"]["image"]["text_model"] = "mock-text"
    choice = make_episode().series.models.image
    assert (choice.model_for(2), choice.model_for(0)) == ("mock-1", "mock-text")

    del series_data["models"]["image"]["text_model"]
    assert make_episode().series.models.image.model_for(0) == "mock-1"
