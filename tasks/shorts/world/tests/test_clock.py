"""Tests the clock: tiling, anchor frames, tolerance to ASR errors, and failures.

The fixture transcript speaks one word every 0.5 s (15 frames at 30 fps), so
word ``i`` starts on frame ``15 * i`` and every expected frame below is exact.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from studio.clock import ClockError, build_clock
from studio.plan import Plan
from studio.providers.base import JSONValue
from studio.words import TimedToken, tokenize

Hear = Callable[..., list[TimedToken]]


def test_shots_tile_and_anchors_land_on_their_words(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """Shots cover the film without gaps; pins and cues sit on their anchor words."""
    clock = build_clock(Plan.model_validate(plan_data), transcript)
    shots = [shot for take in clock.takes for shot in take.shots]

    # Words: this(0) painting(1) sold for a fortune(5) its(6) name(7) is a joke(10)
    # montreal(11) 2014(12). Last word ends at 6.5 s; tail 1 s -> 7.5 s = 225 frames.
    assert [(s.start, s.end) for s in shots] == [(0, 90), (90, 165), (165, 225)]
    assert clock.duration_frames == 225
    assert [pin.frame for pin in shots[0].pins] == [15, 75]
    assert shots[0].sfx[0].frame == 75
    assert shots[1].pins[0].frame == 105
    assert (clock.takes[0].start, clock.takes[0].end) == (0, 165)
    assert clock.takes[0].join_out == {"type": "zin", "frames": 4}
    assert clock.takes[1].join_out is None
    assert clock.match_ratio == 1.0


def test_lead_in_shifts_everything_but_the_first_shot_start(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """With 1 s of picture before the voice, every voice-anchored frame moves 30 frames."""
    plan_data["lead_in"] = 1.0
    clock = build_clock(Plan.model_validate(plan_data), transcript)
    first = clock.takes[0].shots[0]
    assert first.start == 0
    assert [pin.frame for pin in first.pins] == [45, 105]
    assert clock.duration_frames == 255


def test_misheard_word_keeps_timing_and_warns(
    plan_data: dict[str, JSONValue], hear: Hear, narration: str
) -> None:
    """An anchor word the ASR got wrong still gets its slot's time, flagged as unheard."""
    words = hear(narration.replace("painting", "pointing"))
    clock = build_clock(Plan.model_validate(plan_data), words)

    pin = clock.takes[0].shots[0].pins[0]
    assert pin.frame == 15 and pin.heard is False
    assert any("'painting'" in warning for warning in clock.warnings)


def test_numbers_spoken_as_words_are_interpolated(
    plan_data: dict[str, JSONValue], hear: Hear, narration: str
) -> None:
    """'2014' heard as 'twenty fourteen' changes token count; the gap is interpolated."""
    words = hear(narration.replace("2014.", "twenty fourteen."))
    clock = build_clock(Plan.model_validate(plan_data), words)
    # 12 of 13 script tokens heard verbatim; the run still times and the film still ends.
    assert clock.match_ratio == pytest.approx(12 / 13, abs=1e-4)
    assert clock.duration_frames == round((14 * 0.5 + 1.0) * 30)


def test_wrong_voice_is_refused(plan_data: dict[str, JSONValue], hear: Hear) -> None:
    """A transcript of different words stops the clock and names what's missing."""
    words = hear("completely different words here")
    with pytest.raises(ClockError, match="were heard"):
        build_clock(Plan.model_validate(plan_data), words)


def test_offset_outside_shot_is_refused(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """An offset that pushes a pin past its shot's end is a plan error."""
    plan_data["takes"][0]["shots"][1]["pins"][0]["at"]["offset"] = 5.0
    with pytest.raises(ClockError, match="outside the shot"):
        build_clock(Plan.model_validate(plan_data), transcript)


def test_out_of_order_pins_are_refused(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """Pins listed in a different order than they're spoken are a plan error."""
    plan_data["takes"][0]["shots"][0]["pins"].reverse()
    with pytest.raises(ClockError, match="narration order"):
        build_clock(Plan.model_validate(plan_data), transcript)


def test_long_stretch_without_keyframe_warns(
    plan_data: dict[str, JSONValue], hear: Hear, narration: str
) -> None:
    """Slow narration that leaves > 3 s between keyframes produces a warning."""
    words = hear(narration, per_word=0.5, gap=0.5)
    clock = build_clock(Plan.model_validate(plan_data), words)
    assert any("no new keyframe" in warning for warning in clock.warnings)


def test_tokenize_matches_asr_style_text() -> None:
    """Case, punctuation and apostrophes don't affect matching."""
    assert tokenize("His girlfriend's asleep. Bel ami!") == [
        "his",
        "girlfriends",
        "asleep",
        "bel",
        "ami",
    ]
    assert tokenize("deep-learning, 2014") == ["deep", "learning", "2014"]
