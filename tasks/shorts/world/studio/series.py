"""Schema for ``series/<name>/series.yaml``: the identity shared by every episode.

A series holds what must stay identical across episodes so the channel looks
like one thing: the LOOK prompt block, the close-up LENS block, the palette,
the banned list, which model draws keyframes, and recurring characters and
places. Pipeline logic never lives here.

Episodes add their own one-off characters and sets in ``plan.yaml``;
``studio.episode`` merges the two and checks every reference resolves.
Entry point: ``load_series``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class _Strict(BaseModel):
    """Base model that rejects unknown keys and is immutable after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CastMember(_Strict):
    """A character the image model must draw the same way every time.

    Used by both ``series.yaml`` (recurring cast) and ``plan.yaml`` (one-episode cast).

    Attributes:
        name: how prompts refer to the character, e.g. "Ian".
        block: the CHAR prompt block: who they are and what they look like.
            No style words (ink, shading...); the LOOK block owns style.
        sheet: approved character sheet image, relative to the file that
            declares the character. ``None`` until a sheet is approved.
        references: pictures of what the character looks like (photos, an
            avatar), relative to the same folder. Sent only when drawing the
            sheet (``studio sheets``), never with keyframes.
    """

    name: str = Field(min_length=1)
    block: str = Field(min_length=1)
    sheet: str | None = None
    references: list[str] = Field(default_factory=list)


class ModelChoice(_Strict):
    """Which provider and model a stage uses.

    Attributes:
        provider: a provider name known to the CLI, e.g. ``mock`` or ``hf-fal-ai``.
        model: the provider's model id, used when the call has reference pictures.
        text_model: the model for calls with no reference pictures (a keyframe
            with no approved sheets in it). Pick one from the same family as
            ``model`` so the look doesn't shift. ``None`` uses ``model`` for both.
    """

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    text_model: str | None = Field(default=None, min_length=1)

    def model_for(self, references: int) -> str:
        """Returns the model id for a call with ``references`` reference pictures."""
        return self.model if references or self.text_model is None else self.text_model


class Models(_Strict):
    """Model choices per stage. Locked per series so the look stays consistent.

    Attributes:
        image: the model that draws keyframes and sheets.
    """

    image: ModelChoice


class Series(_Strict):
    """A series' shared identity.

    Attributes:
        look: the LOOK block, sent unchanged with every image prompt.
        lens: the LENS block, added only to close-up keyframes.
        palette: colour name -> ``#RRGGBB``; the prompt checker suggests these
            when a prompt names a colour without a hex.
        banned: phrases that must never appear in a character, set or shot block.
        models: model choices per stage.
        cast: recurring characters by id.
        sets: recurring settings by id, one plain sentence each.
    """

    look: str = Field(min_length=1)
    lens: str = Field(min_length=1)
    palette: dict[str, str] = Field(default_factory=dict)
    banned: list[str] = Field(default_factory=list)
    models: Models
    cast: dict[str, CastMember] = Field(default_factory=dict)
    sets: dict[str, str] = Field(default_factory=dict)

    @field_validator("palette")
    @classmethod
    def _hex_colours(cls, palette: dict[str, str]) -> dict[str, str]:
        """Requires every palette value to be a ``#RRGGBB`` hex code."""
        bad = [f"{name}={value}" for name, value in palette.items() if not _HEX.match(value)]
        if bad:
            raise ValueError(f"palette values must be #RRGGBB: {', '.join(bad)}")
        return palette

    @model_validator(mode="after")
    def _lowercase_banned(self) -> Self:
        """Rejects banned phrases that aren't lowercase, since matching is lowercase."""
        upper = [phrase for phrase in self.banned if phrase != phrase.lower()]
        if upper:
            raise ValueError(f"banned phrases must be lowercase: {', '.join(upper)}")
        return self


def load_series(path: Path) -> Series:
    """Loads and validates a ``series.yaml``.

    Args:
        path: the YAML file.

    Returns:
        The validated series.

    Raises:
        pydantic.ValidationError: the file breaks the schema.
        yaml.YAMLError: the file isn't valid YAML.
    """
    return Series.model_validate(yaml.safe_load(path.read_text()))
