"""Tests prompt assembly (block order, lens, references) and the prompt checker."""

from __future__ import annotations

from collections.abc import Callable

from studio.episode import Episode
from studio.prompts import AssembledPrompt, check_prompt, keyframe_prompt
from studio.providers.base import JSONValue

MakeEpisode = Callable[[], Episode]


def _prompt(episode: Episode, pin_id: str) -> AssembledPrompt:
    """Assembles the prompt for one keyframe id."""
    [ref] = [ref for ref in episode.pins() if ref.id == pin_id]
    return keyframe_prompt(episode, ref)


def _shot_pin(plan: dict[str, JSONValue], take: int, shot: int) -> dict[str, JSONValue]:
    """Returns the first pin of a shot in the raw plan data, for mutation."""
    return plan["takes"][take]["shots"][shot]["pins"][0]


def test_blocks_appear_in_order_with_references(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue]
) -> None:
    """LOOK, characters, setting, shot, then one role line per attached sheet."""
    episode = make_episode()
    prompt = _prompt(episode, "S3.1")

    order = ["Flat ink look.", "Characters:\n- Ian:", "Setting: A brasserie", "Shot: Vertical"]
    positions = [prompt.text.index(marker) for marker in order]
    assert positions == sorted(positions)
    assert prompt.inputs == (episode.series_dir / "cast" / "ian.png",)
    assert "Picture 1 is the character sheet for Ian" in prompt.text
    assert "not a frame" in prompt.text
    assert "Soft blurred background." not in prompt.text  # not a close-up


def test_close_up_adds_lens_and_pin_cast_narrows_characters(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue]
) -> None:
    """A close-up gets the LENS block; a pin cast of [] drops the shot's characters."""
    plan_data["takes"][1]["shots"][0]["pins"][0].update(close=True, cast=[])
    prompt = _prompt(make_episode(), "S3.1")
    assert "Soft blurred background." in prompt.text
    assert "Characters:" not in prompt.text and prompt.inputs == ()


def test_clean_prompt_has_no_issues(make_episode: MakeEpisode) -> None:
    """The fixture plan's prompts pass the checker."""
    episode = make_episode()
    for ref in episode.pins():
        prompt = keyframe_prompt(episode, ref)
        assert check_prompt(prompt, episode.series.palette, episode.series.banned) == []


def test_checker_flags_each_rule(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue], series_data: dict[str, JSONValue]
) -> None:
    """Style words in CHAR, text requests, banned phrases, unpinned colours, missing sheets."""
    series_data["cast"]["ian"].update(block="A man drawn with thick ink outlines.", sheet=None)
    _shot_pin(plan_data, 1, 0)["shot"] = (
        "Ian holds a sign with a title on it. A lens flare behind him. A teal coat."
    )
    episode = make_episode()
    issues = check_prompt(_prompt(episode, "S3.1"), episode.series.palette, episode.series.banned)
    found = {(issue.level, issue.where, issue.message.split(":")[0]) for issue in issues}

    assert ("error", "CHAR ian", "style word 'ink'") in found
    assert ("error", "CHAR ian", "style word 'outlines'") in found
    assert ("error", "SHOT S3.1", "asks for 'title'") in found
    assert ("error", "SHOT S3.1", "banned by the series") in found
    assert ("warning", "CHAR ian", "no approved sheet; the face will drift between frames") in {
        (issue.level, issue.where, issue.message) for issue in issues
    }
    [colour] = [issue for issue in issues if "colour 'teal'" in issue.message]
    assert colour.level == "warning" and "#2EC4B6" in colour.message


def test_style_words_are_allowed_outside_char_and_hex_pins_colour(
    make_episode: MakeEpisode, plan_data: dict[str, JSONValue]
) -> None:
    """'Lighting' is fine in a SHOT; a colour with a hex in its sentence isn't flagged."""
    _shot_pin(plan_data, 1, 0)["shot"] = "Warm lighting on Ian's teal (#2EC4B6) scarf."
    episode = make_episode()
    issues = check_prompt(_prompt(episode, "S3.1"), episode.series.palette, episode.series.banned)
    assert issues == []
