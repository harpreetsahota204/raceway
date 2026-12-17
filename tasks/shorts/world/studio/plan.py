"""Schema for ``plan.yaml``, the one hand-edited planning file of an episode.

A plan is a list of **takes** (one continuous camera move = one video clip),
each holding **shots** (one idea each). A shot owns a stretch of narration and
the **pins** (keyframes) and **sfx** cues inside it. Nothing carries a time in
seconds: pins and cues are anchored to narration words, and ``studio.clock``
turns them into frames once the voice has been measured.

Validation is strict (unknown keys are errors) because a typo in a hand-edited
file should fail here, not as a wrong frame deep in the render.
Entry point: ``load_plan``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from studio.series import CastMember
from studio.words import tokenize

# Frame counts a join may overlap on each side; 4-6 is the working range from
# the source posts, 12 (0.4 s at 30 fps) is the ceiling before a join drags.
MAX_JOIN_FRAMES = 12


class _Strict(BaseModel):
    """Base model that rejects unknown keys and is immutable after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Anchor(_Strict):
    """A moment in the narration: the ``nth`` occurrence of ``word`` in the shot.

    Attributes:
        word: a single narration word, matched case- and punctuation-insensitively.
        offset: seconds after that word starts (may be negative).
        nth: which occurrence within the shot's words, counting from 1.
    """

    word: str
    offset: float = 0.0
    nth: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _single_token(self) -> Self:
        """Rejects anchors that aren't exactly one word after tokenizing."""
        if len(tokenize(self.word)) != 1:
            raise ValueError(f"anchor word must be one word, got {self.word!r}")
        return self


class Pin(_Strict):
    """A scene state the renderer must hit: what the frame shows, and when.

    Attributes:
        at: the narration moment the frame belongs to.
        shot: framing, pose and action for this frame, as the renderer draws it.
        close: True for a close-up; adds the series lens treatment so the background
            becomes a soft separate layer behind the crisp character.
        cast: who is in this frame, when it's fewer than the whole shot (a
            close-up on one person). ``None`` means everyone in the shot.
    """

    at: Anchor
    shot: str = Field(min_length=1)
    close: bool = False
    cast: list[str] | None = None


class Cue(_Strict):
    """A sound effect placed on a narration moment.

    Attributes:
        at: the narration moment.
        cue: sound name from the sound stage's library, e.g. ``gavel``.
    """

    at: Anchor
    cue: str = Field(min_length=1)


class Join(_Strict):
    """The camera-move transition from one take into the next.

    Attributes:
        type: ``cut`` (hard cut), ``zin``/``zout`` (push in / pull out), ``whip``
            (whip pan) or ``match`` (shared shape and position across the join).
        frames: overlap frames on each side; 0 for a cut, 1..12 otherwise.
    """

    type: Literal["cut", "zin", "zout", "whip", "match"]
    frames: int = 4

    @model_validator(mode="after")
    def _frames_fit_type(self) -> Self:
        """Requires 0 frames for a cut and 1..MAX_JOIN_FRAMES for camera moves."""
        if self.type == "cut" and self.frames != 0:
            raise ValueError("a cut has no overlap; set frames: 0")
        if self.type != "cut" and not 1 <= self.frames <= MAX_JOIN_FRAMES:
            raise ValueError(f"{self.type} join needs 1..{MAX_JOIN_FRAMES} frames")
        return self


class Voice(_Strict):
    """How one speaker sounds: a preset voice plus optional style direction.

    The episode's author chooses freely among the local Qwen3-TTS CustomVoice
    model's preset speakers, per character.

    Attributes:
        speaker: preset speaker id, e.g. ``ryan``, ``vivian``, ``sohee``.
        instruct: optional natural-language style direction, e.g. "Speak slowly
            and calmly, like a documentary narrator."
        language: model language code (``English``, ``Auto``, ...).
    """

    speaker: str = Field(min_length=1)
    instruct: str | None = None
    language: str = "English"


class Shot(_Strict):
    """One idea on screen, covering a contiguous stretch of narration.

    Attributes:
        id: unique across the plan, e.g. ``S4``.
        words: the exact narration this shot covers; shots in order must add up
            to the whole narration.
        idea: the single new thing the viewer learns or sees.
        camera: the camera move during the shot.
        cast: character ids that appear (from the series cast).
        speaker: who narrates this shot: a key in ``plan.voices`` (default
            ``narrator``).
        pins: keyframes, at least one, in narration order.
        sfx: sound cues inside the shot.
    """

    id: str = Field(min_length=1)
    words: str = Field(min_length=1)
    idea: str = Field(min_length=1)
    camera: str = Field(min_length=1)
    cast: list[str] = Field(default_factory=list)
    speaker: str = Field(default="narrator", min_length=1)
    pins: list[Pin] = Field(min_length=1)
    sfx: list[Cue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _anchors_exist(self) -> Self:
        """Checks words, anchors, and that each pin's cast is drawn from the shot's."""
        tokens = tokenize(self.words)
        if not tokens:
            raise ValueError(f"shot {self.id}: words contain no speakable words")
        for pin in self.pins:
            extra = sorted(set(pin.cast or []) - set(self.cast))
            if extra:
                raise ValueError(f"shot {self.id}: pin cast {extra} is not in the shot's cast")
        for anchor in [pin.at for pin in self.pins] + [cue.at for cue in self.sfx]:
            target = tokenize(anchor.word)[0]
            if tokens.count(target) < anchor.nth:
                raise ValueError(
                    f"shot {self.id}: anchor {anchor.word!r} (occurrence {anchor.nth}) "
                    "is not in this shot's words"
                )
        return self


class Take(_Strict):
    """One continuous camera move, rendered as one video clip.

    Attributes:
        id: unique across the plan, e.g. ``T2``.
        set: setting id (from the series or episode sets).
        shots: one or more shots, in order.
        join_out: transition into the next take; must be omitted on the last take.
    """

    id: str = Field(min_length=1)
    set: str = Field(min_length=1)
    shots: list[Shot] = Field(min_length=1)
    join_out: Join | None = None


class Plan(_Strict):
    """A whole episode plan.

    Attributes:
        series: name of the folder under ``series/`` this episode belongs to.
        fps: frame rate, locked per series.
        size: ``[width, height]`` in pixels.
        budget_usd: hard cap on model spend for the episode (enforced by the gateway).
        lead_in: seconds of picture before the voice starts.
        tail: seconds of picture after the last word.
        cast: characters that appear only in this episode, by id; sheet paths
            are relative to the episode folder.
        sets: settings used only in this episode, by id, one sentence each.
        voices: who speaks the narration, by speaker id (e.g. ``narrator`` or a
            cast id) -> voice; the episode's author chooses any preset voice.
        takes: the film, in order.
    """

    series: str = Field(min_length=1)
    fps: Literal[24, 25, 30, 60] = 30
    size: tuple[int, int] = (1080, 1920)
    budget_usd: float = Field(ge=0)
    lead_in: float = Field(default=0.0, ge=0)
    tail: float = Field(default=1.0, ge=0)
    cast: dict[str, CastMember] = Field(default_factory=dict)
    sets: dict[str, str] = Field(default_factory=dict)
    voices: dict[str, Voice] = Field(default_factory=dict)
    takes: list[Take] = Field(min_length=1)

    @model_validator(mode="after")
    def _structure(self) -> Self:
        """Checks unique ids, joins between takes, and that shot speakers have voices."""
        ids = [take.id for take in self.takes] + [shot.id for shot in self.shots()]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate ids: {', '.join(duplicates)}")

        for take in self.takes[:-1]:
            if take.join_out is None:
                raise ValueError(f"take {take.id} needs a join_out into the next take")
        if self.takes[-1].join_out is not None:
            raise ValueError(f"last take {self.takes[-1].id} must not have a join_out")

        for shot in self.shots():
            if shot.speaker not in self.voices:
                raise ValueError(f"shot {shot.id}: speaker {shot.speaker!r} is not in voices")
        return self

    def shots(self) -> list[Shot]:
        """Returns every shot in film order, across takes."""
        return [shot for take in self.takes for shot in take.shots]


def load_plan(path: Path) -> Plan:
    """Loads and validates a ``plan.yaml``.

    Args:
        path: the YAML file.

    Returns:
        The validated plan.

    Raises:
        pydantic.ValidationError: the plan breaks the schema; the message names the field.
        yaml.YAMLError: the file isn't valid YAML.
    """
    return Plan.model_validate(yaml.safe_load(path.read_text()))
