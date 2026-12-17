"""Schema for ``series/<name>/series.yaml``: the identity shared by every episode.

A series holds what must stay identical across episodes so the channel looks
like one thing: the visual language (``look``, ``lens`` — the renderer's style
contract), the palette, and recurring characters and places.

Episodes add their own one-off characters and sets in ``plan.yaml``;
``studio.episode`` merges the two and checks every reference resolves.
Entry point: ``load_series``.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class _Strict(BaseModel):
    """Base model that rejects unknown keys and is immutable after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CastMember(_Strict):
    """A character, described so any renderer draws them the same way every time.

    Used by both ``series.yaml`` (recurring cast) and ``plan.yaml`` (one-episode cast).

    Attributes:
        name: how the plan refers to the character, e.g. "Ian".
        block: who they are and what they look like: build, skin, hair, clothing
            (with hex colours), fixed props. No style words; ``look`` owns style.
        sheet: approved character-sheet image, relative to the file that
            declares the character. ``None`` until one is approved.
    """

    name: str = Field(min_length=1)
    block: str = Field(min_length=1)
    sheet: str | None = None


class Series(_Strict):
    """A series' shared identity.

    Attributes:
        look: the series' visual language for everything on screen: the pixel
            grid, dither and type rules. The renderer's style contract.
        lens: how close shots differ from wide ones.
        grid: the logical pixel grid, ``[width, height]``; the pipeline upscales
            it by an integer factor to the plan's output size.
        palette: colour name -> ``#RRGGBB``; the house colours (not a lock).
        cast: recurring characters by id.
        sets: recurring settings by id, one plain sentence each.
    """

    look: str = Field(min_length=1)
    lens: str = Field(min_length=1)
    grid: tuple[int, int] = (180, 320)
    palette: dict[str, str] = Field(default_factory=dict)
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
