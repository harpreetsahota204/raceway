"""Tests caption building from plan words + voice timings, and SRT/ASS output."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from studio.captions import (
    MAX_WORDS_PER_CAPTION,
    Caption,
    ass_timestamp,
    build_captions,
    srt_timestamp,
    to_ass,
    to_srt,
)
from studio.plan import Plan
from studio.providers.base import JSONValue
from studio.words import TimedToken

Hear = Callable[..., list[TimedToken]]


def test_captions_cover_each_shot_with_exact_times(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """The fixture's three shots become three captions on exact frames."""
    plan = Plan.model_validate(plan_data)
    captions = build_captions(plan, transcript)

    assert [caption.text for caption in captions] == [
        "This painting sold for a fortune.",
        "Its name is a joke.",
        "Montreal, 2014.",
    ]
    assert [(caption.start, caption.end) for caption in captions] == [
        (0.0, 3.0),
        (3.0, 5.5),
        (5.5, 6.6),
    ]
    assert [(caption.frame_in, caption.frame_out) for caption in captions] == [
        (0, 90),
        (90, 165),
        (165, 198),
    ]
    # The final caption's 0.3 s/word + 0.5 s hold extends past its last word.
    assert captions[-1].end > 6.5
    assert all(
        len(caption.text.split()) <= MAX_WORDS_PER_CAPTION for caption in captions
    )


def test_lead_in_shifts_captions_into_film_time(
    plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """With 1 s of lead-in picture, captions and frames start 1 s later."""
    plan_data["lead_in"] = 1.0
    captions = build_captions(Plan.model_validate(plan_data), transcript)
    assert captions[0].start == 1.0
    assert captions[0].frame_in == 30
    assert captions[1].frame_in == 120


def test_misheard_word_keeps_its_caption_time(
    plan_data: dict[str, JSONValue], hear: Hear, narration: str
) -> None:
    """A word the ASR misheard still lands in the right caption at the right time."""
    words = hear(narration.replace("painting", "pointing"))
    captions = build_captions(Plan.model_validate(plan_data), words)
    assert captions[0].text == "This painting sold for a fortune."
    assert (captions[0].start, captions[0].end) == (0.0, 3.0)


def test_multi_token_words_span_all_their_tokens(
    plan_data: dict[str, JSONValue], hear: Hear
) -> None:
    """A hyphenated display word keeps its spelling and covers both token times."""
    shots = plan_data["takes"][0]["shots"] + plan_data["takes"][1]["shots"]
    shots[0]["words"] = "A well-known fact."
    shots[0]["pins"] = [{"at": {"word": "known"}, "shot": "x"}]
    shots[0]["sfx"] = []
    shots[1]["words"] = "Yes."
    shots[1]["pins"] = [{"at": {"word": "yes"}, "shot": "x"}]
    shots[2]["words"] = "No."
    shots[2]["pins"] = [{"at": {"word": "no"}, "shot": "x"}]
    words = hear("A well known fact. Yes. No.")
    captions = build_captions(Plan.model_validate(plan_data), words)
    assert captions[0].text == "A well-known fact."
    assert captions[0].end == 2.0
    assert captions[1].text == "Yes."


def test_long_shots_split_on_length_and_punctuation(
    plan_data: dict[str, JSONValue], hear: Hear
) -> None:
    """A long shot chunks into readable cues without crossing a shot boundary."""
    text = "one two three four five six seven, eight nine ten eleven twelve thirteen."
    plan_data["takes"][0]["shots"][0]["words"] = text
    plan_data["takes"][0]["shots"][0]["pins"] = [{"at": {"word": "one"}, "shot": "x"}]
    plan_data["takes"][0]["shots"][0]["sfx"] = []
    plan_data["takes"][0]["shots"][1]["words"] = "Last."
    plan_data["takes"][0]["shots"][1]["pins"] = [{"at": {"word": "last"}, "shot": "x"}]
    plan_data["takes"][1]["shots"][0]["words"] = "Done."
    plan_data["takes"][1]["shots"][0]["pins"] = [{"at": {"word": "done"}, "shot": "x"}]
    words = hear(f"{text} Last. Done.")
    captions = build_captions(Plan.model_validate(plan_data), words)
    assert all(len(caption.text.split()) <= MAX_WORDS_PER_CAPTION for caption in captions)
    assert captions[0].text == "one two three four five six"
    assert captions[-1].text == "Done."
    assert all(a.end <= b.start + 1e-9 for a, b in zip(captions, captions[1:], strict=False))


def test_empty_word_timings_are_refused(plan_data: dict[str, JSONValue]) -> None:
    """Without any heard words there is nothing to time captions against."""
    with pytest.raises(ValueError, match="no word timings"):
        build_captions(Plan.model_validate(plan_data), [])


def test_srt_timestamp_and_document() -> None:
    """SRT timestamps carry milliseconds and cues are numbered from one."""
    assert srt_timestamp(0.0) == "00:00:00,000"
    assert srt_timestamp(3661.5) == "01:01:01,500"
    caption = Caption("Hello world.", 1.25, 2.5, 38, 75)
    assert to_srt([caption]) == (
        "1\n00:00:01,250 --> 00:00:02,500\nHello world.\n"
    )
    assert to_srt([]) == ""


def test_ass_timestamp_and_document() -> None:
    """ASS output has the script header and one dialogue line per caption."""
    assert ass_timestamp(0.0) == "0:00:00.00"
    assert ass_timestamp(61.236) == "0:01:01.24"
    captions = [
        Caption("Hello {world}.", 1.25, 2.5, 38, 75),
        Caption("Bye.", 2.5, 3.0, 75, 90),
    ]
    document = to_ass(captions, size=(720, 1280), font="Inter", font_size=48)
    assert "PlayResX: 720" in document and "PlayResY: 1280" in document
    assert "Style: Default,Inter,48," in document
    dialogue = [line for line in document.splitlines() if line.startswith("Dialogue:")]
    assert dialogue == [
        "Dialogue: 0,0:00:01.25,0:00:02.50,Default,,0,0,0,,Hello (world).",
        "Dialogue: 0,0:00:02.50,0:00:03.00,Default,,0,0,0,,Bye.",
    ]
