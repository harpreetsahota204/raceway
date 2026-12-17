"""Turns a plan plus measured voice timings into the film's frame clock.

This is the master clock (DESIGN.md §5-6): every later stage (pin times,
clip lengths, joins, captions, sound) reads frame numbers from it instead of
timing anything by hand. Re-recording the voice and re-running the clock
re-times the whole film.

How it works:

1. The plan's shot words are tokenized and aligned to the transcript with a
   sequence diff, so a few misheard words don't break the alignment.
2. A misheard word takes the time of the word heard in its place; script
   tokens with no counterpart get times interpolated between their neighbours.
3. Shots start on their first word and run until the next shot starts, so
   shots tile the film with no gaps. Pins and cues resolve to their anchor word.

Entry point: ``build_clock``. Called by ``studio clock`` (``studio.cli``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path

from studio.plan import Anchor, Plan
from studio.providers.base import JSONValue
from studio.words import TimedToken, tokenize

# Below this share of script words found verbatim in the transcript, the voice
# and the plan disagree (wrong take, edited script): stop rather than mis-time.
MIN_MATCH = 0.85
# A planned new picture at least every 3 s. The source posts ask for something
# new every ~1-2 s; the renderer animates between pins, so 3 s between
# pins is the warning line, not the target.
MAX_PIN_GAP_S = 3.0
# Shots shorter than this rarely read on a phone; warn, don't fail.
MIN_SHOT_S = 0.5


class ClockError(ValueError):
    """Raised when the plan can't be timed against the voice."""


@dataclass(frozen=True)
class TimedPin:
    """A keyframe with its frame number.

    Attributes:
        frame: frame index from film start.
        shot: the pin's shot text: what the frame shows at that moment.
        anchor: the narration word it hangs on.
        heard: False if the anchor word wasn't heard verbatim: its time came from a
            misheard word in the same slot, or was interpolated between neighbours.
    """

    frame: int
    shot: str
    anchor: str
    heard: bool


@dataclass(frozen=True)
class TimedCue:
    """A sound cue with its frame number.

    Attributes:
        frame: frame index from film start.
        cue: sound name.
        heard: False if the anchor word wasn't heard verbatim: its time came from a
            misheard word in the same slot, or was interpolated between neighbours.
    """

    frame: int
    cue: str
    heard: bool


@dataclass(frozen=True)
class TimedShot:
    """A shot with its frame range ``[start, end)``.

    Attributes:
        id: shot id from the plan.
        start: first frame.
        end: one past the last frame.
        pins: keyframes in order.
        sfx: sound cues in order.
    """

    id: str
    start: int
    end: int
    pins: list[TimedPin]
    sfx: list[TimedCue]


@dataclass(frozen=True)
class TimedTake:
    """A take (one video clip) with its frame range ``[start, end)``.

    Attributes:
        id: take id from the plan.
        set: setting id.
        start: first frame.
        end: one past the last frame.
        join_out: ``{"type", "frames"}`` into the next take, or ``None`` for the last.
        shots: the take's shots in order.
    """

    id: str
    set: str
    start: int
    end: int
    join_out: dict[str, JSONValue] | None
    shots: list[TimedShot]


@dataclass(frozen=True)
class Clock:
    """The timed film.

    Attributes:
        fps: frames per second.
        size: ``(width, height)`` in pixels.
        duration_frames: total frames; the last frame index is ``duration_frames - 1``.
        match_ratio: share of script tokens heard verbatim in the voice (0-1).
        takes: the film in order.
        warnings: craft problems worth a look that don't stop the build.
    """

    fps: int
    size: tuple[int, int]
    duration_frames: int
    match_ratio: float
    takes: list[TimedTake]
    warnings: list[str]

    def to_json(self) -> dict[str, JSONValue]:
        """Returns the clock as plain JSON-ready data."""
        return asdict(self)


def load_clock(path: Path) -> Clock:
    """Reads a ``build/clock.json`` written by ``Clock.to_json``.

    Args:
        path: the clock JSON file.

    Returns:
        The timed film, with its frame ranges and pin/cue frames intact.

    Raises:
        ValueError: the file isn't a clock object (missing keys or wrong shape).
    """
    try:
        data = json.loads(path.read_text())
        takes = [
            TimedTake(
                take["id"],
                take["set"],
                take["start"],
                take["end"],
                take["join_out"],
                [
                    TimedShot(
                        shot["id"],
                        shot["start"],
                        shot["end"],
                        [
                            TimedPin(pin["frame"], pin["shot"], pin["anchor"], pin["heard"])
                            for pin in shot["pins"]
                        ],
                        [
                            TimedCue(cue["frame"], cue["cue"], cue["heard"])
                            for cue in shot["sfx"]
                        ],
                    )
                    for shot in take["shots"]
                ],
            )
            for take in data["takes"]
        ]
        return Clock(
            data["fps"],
            (data["size"][0], data["size"][1]),
            data["duration_frames"],
            data["match_ratio"],
            takes,
            list(data["warnings"]),
        )
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(f"{path}: not a clock file ({error})") from error


def build_clock(plan: Plan, heard: list[TimedToken]) -> Clock:
    """Times every take, shot, pin and cue of a plan against the measured voice.

    Args:
        plan: the validated episode plan.
        heard: the voice transcript as timed tokens (``studio.words.load_words``).

    Returns:
        The frame clock.

    Raises:
        ClockError: the voice doesn't match the plan's words, a shot would have
            no length, or a pin/cue lands outside its shot or out of order.
    """
    shots = plan.shots()

    # 1. Flatten the narration into tokens, remembering each shot's token range.
    script: list[str] = []
    token_ranges: list[range] = []
    for shot in shots:
        tokens = tokenize(shot.words)
        token_ranges.append(range(len(script), len(script) + len(tokens)))
        script.extend(tokens)

    # 2. Align to the transcript; fail early if the voice says something else.
    spans, verbatim = _align(script, heard)
    match_ratio = sum(verbatim) / len(script)
    if match_ratio < MIN_MATCH:
        missing = _unheard_phrases(script, verbatim)
        raise ClockError(
            f"only {match_ratio:.0%} of the plan's words were heard in the voice "
            f"(need {MIN_MATCH:.0%}). Not heard: {missing}"
        )

    def to_frame(seconds: float) -> int:
        """Converts voice-file seconds to a film frame, applying the lead-in."""
        return round((plan.lead_in + seconds) * plan.fps)

    # 3. Shot ranges: each starts on its first word (the first at frame 0) and
    #    ends where the next begins; the last ends at the final word plus tail.
    starts = [0] + [to_frame(spans[shot_range.start][0]) for shot_range in token_ranges[1:]]
    duration = to_frame(spans[-1][1] + plan.tail)
    ends = starts[1:] + [duration]

    warnings: list[str] = []
    timed_shots: dict[str, TimedShot] = {}
    for index, shot in enumerate(shots):
        start, end = starts[index], ends[index]
        if end <= start:
            raise ClockError(f"shot {shot.id} has no length; its words overlap the next shot")
        if (end - start) / plan.fps < MIN_SHOT_S:
            warnings.append(f"{shot.id}: only {(end - start) / plan.fps:.2f} s long")

        token_range = token_ranges[index]
        pins: list[TimedPin] = []
        for pin in shot.pins:
            position = _nth_position(script, token_range, pin.at)
            frame = _anchor_frame(shot.id, pin.at, spans[position][0], to_frame, start, end)
            pins.append(TimedPin(frame, pin.shot, pin.at.word, verbatim[position]))
        cues: list[TimedCue] = []
        for cue in shot.sfx:
            position = _nth_position(script, token_range, cue.at)
            frame = _anchor_frame(shot.id, cue.at, spans[position][0], to_frame, start, end)
            cues.append(TimedCue(frame, cue.cue, verbatim[position]))

        # The renderer moves through pins in order; out-of-order pins are a plan bug.
        frames = [pin.frame for pin in pins]
        if frames != sorted(frames):
            raise ClockError(f"shot {shot.id}: pins are not in narration order")
        warnings += _pin_gap_warnings(shot.id, start, end, frames, plan.fps)
        warnings += [
            f"{shot.id}: anchor {pin.anchor!r} wasn't heard verbatim; check its timing"
            for pin in pins
            if not pin.heard
        ]
        timed_shots[shot.id] = TimedShot(shot.id, start, end, pins, cues)

    # 4. Group timed shots back into takes.
    takes = []
    for take in plan.takes:
        members = [timed_shots[shot.id] for shot in take.shots]
        join = take.join_out.model_dump() if take.join_out else None
        takes.append(TimedTake(take.id, take.set, members[0].start, members[-1].end, join, members))

    return Clock(plan.fps, plan.size, duration, round(match_ratio, 4), takes, warnings)


def _anchor_frame(
    shot_id: str,
    anchor: Anchor,
    word_start: float,
    to_frame: Callable[[float], int],
    start: int,
    end: int,
) -> int:
    """Returns the frame of an anchor and checks it falls inside its shot.

    Args:
        shot_id: for the error message.
        anchor: the pin or cue anchor.
        word_start: when the anchor word starts, in voice-file seconds.
        to_frame: converts voice-file seconds to film frames.
        start: the shot's first frame.
        end: one past the shot's last frame.

    Raises:
        ClockError: the anchor plus its offset lands outside ``[start, end)``.
    """
    frame = to_frame(word_start + anchor.offset)
    if not start <= frame < end:
        raise ClockError(
            f"shot {shot_id}: anchor {anchor.word!r} lands on frame {frame}, "
            f"outside the shot [{start}, {end})"
        )
    return frame


def _align(
    script: list[str], heard: list[TimedToken]
) -> tuple[list[tuple[float, float]], list[bool]]:
    """Assigns a ``(start, end)`` time in seconds to every script token.

    Args:
        script: the plan's narration tokens.
        heard: the transcript's timed tokens.

    Returns:
        A span per script token, and per token whether it was heard verbatim.
        Same-length substitutions (a misheard word in place) take the heard
        word's time but don't count as verbatim; anything else is interpolated.
    """
    times: list[tuple[float, float] | None] = [None] * len(script)
    verbatim = [False] * len(script)
    matcher = SequenceMatcher(None, script, [token.token for token in heard], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for offset in range(i2 - i1):
                times[i1 + offset] = (heard[j1 + offset].start, heard[j1 + offset].end)
                verbatim[i1 + offset] = tag == "equal"

    # Interpolate each run of untimed tokens evenly between its timed neighbours.
    index = 0
    while index < len(times):
        if times[index] is not None:
            index += 1
            continue
        run_start = index
        while index < len(times) and times[index] is None:
            index += 1
        previous = times[run_start - 1] if run_start > 0 else None
        following = times[index] if index < len(times) else None
        left = previous[1] if previous else (heard[0].start if heard else 0.0)
        right = following[0] if following else (heard[-1].end if heard else left)
        step = max(right - left, 0.0) / (index - run_start)
        for k in range(index - run_start):
            times[run_start + k] = (left + k * step, left + (k + 1) * step)

    # Every slot is filled by now; the filter only narrows the type for the checker.
    return [span for span in times if span is not None], verbatim


def _unheard_phrases(script: list[str], verbatim: list[bool], limit: int = 5) -> str:
    """Summarizes runs of script tokens that weren't heard, for an error message."""
    phrases: list[str] = []
    run: list[str] = []
    for token, ok in zip(script, verbatim, strict=True):
        if not ok:
            run.append(token)
        elif run:
            phrases.append(" ".join(run))
            run = []
    if run:
        phrases.append(" ".join(run))
    shown = "; ".join(f'"{phrase}"' for phrase in phrases[:limit])
    return shown + (f" (+{len(phrases) - limit} more)" if len(phrases) > limit else "")


def _nth_position(script: list[str], token_range: range, anchor: Anchor) -> int:
    """Returns the script index of the anchor's nth occurrence within a shot.

    Plan validation already guarantees the occurrence exists.
    """
    target = tokenize(anchor.word)[0]
    positions = [index for index in token_range if script[index] == target]
    return positions[anchor.nth - 1]


def _pin_gap_warnings(shot_id: str, start: int, end: int, frames: list[int], fps: int) -> list[str]:
    """Warns about stretches longer than ``MAX_PIN_GAP_S`` with no new keyframe."""
    marks = [start, *frames, end]
    return [
        f"{shot_id}: {(b - a) / fps:.1f} s with no new keyframe ({a / fps:.1f}-{b / fps:.1f} s)"
        for a, b in pairwise(marks)
        if (b - a) / fps > MAX_PIN_GAP_S
    ]
