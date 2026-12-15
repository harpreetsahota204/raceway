"""Builds image prompts from named blocks and checks them before any spend.

Prompts are never hand-typed. A keyframe prompt is assembled,
in this order, from:

- LOOK: the series style block, identical in every image
- LENS: the series close-up block, only when the pin is a close-up
- CHAR: one block per character in the shot (who they are; no style words)
- SET: one plain sentence for the setting
- SHOT: framing, pose and action for this keyframe
- references: one role line per attached character sheet, so the model uses
  a sheet as a reference and not as a frame to copy

A character sheet prompt (``sheet_prompt``) leads with the task and the fixed
SHEET_LAYOUT, then the one CHAR block, then LOOK, then a role line per likeness
picture (a photo or avatar) saying it is a guide to the person, not the picture.

``check_prompt`` then lints the blocks the agent wrote (CHAR, SET, SHOT). The
LOOK and LENS blocks are exempt: they're authored once per series and phrase
banned things in the negative ("no gradients"). SHEET_LAYOUT is fixed code.

Entry points: ``keyframe_prompt``, ``sheet_prompt`` and ``check_prompt``.
Called by ``studio.keyframes`` and ``studio.sheets``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from studio.episode import Episode, PinRef

# Style vocabulary that belongs only in the LOOK block. In a CHAR block it
# fights the LOOK block and drifts a character's look between keyframes
# (Sammy's "many wrinkles" in the look block aged an eight-year-old).
STYLE_WORDS: frozenset[str] = frozenset(
    {
        "anime", "cartoon", "cel", "comic", "glossy", "glow", "gradient", "gradients",
        "hatching", "ink", "inked", "lighting", "linework", "outline", "outlines",
        "painterly", "render", "rendered", "shaded", "shading", "style", "styled",
        "watercolor", "watercolour",
    }
)  # fmt: skip

# Chromatic colour names. Sammy found words like "magenta" swing hue by ~20
# degrees between images; a hex code in the same sentence pins it. Black,
# white and grey are left out: they don't drift in hue.
COLOUR_WORDS: frozenset[str] = frozenset(
    {
        "amber", "beige", "blue", "brown", "crimson", "cyan", "gold", "golden", "green",
        "lavender", "magenta", "maroon", "navy", "olive", "orange", "pink", "purple",
        "red", "teal", "turquoise", "violet", "yellow",
    }
)  # fmt: skip

# Asking an image model for written words gets garbled lettering; captions,
# titles and quote cards are drawn in code after the picture is made.
TEXT_WORDS: frozenset[str] = frozenset(
    {
        "caption", "captions", "label", "labels", "lettering", "logo", "logos",
        "signage", "subtitle", "subtitles", "text", "title", "titles", "typography",
    }
)  # fmt: skip

_WORD = re.compile(r"[a-z]+")
_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
# Sentence boundary: end punctuation followed by whitespace.
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

Block = Literal["CHAR", "SET", "SHOT"]

# Size of a character sheet: landscape, so four full-body views fit in a row.
SHEET_SIZE: tuple[int, int] = (1536, 1024)

# How a sheet is laid out. Four views let the keyframe model see the character
# from any angle; a plain light background keeps an all-dark outfit readable
# and gives the model nothing to copy into a scene.
SHEET_LAYOUT = (
    "Character sheet: the same character drawn four times in one row, full body from head to "
    "toe, same height and scale, evenly spaced: front view, three-quarter view, side view, back "
    "view. Relaxed standing pose, arms loose at the sides, both hands visible with five fingers. "
    "Plain flat light grey (#C9C4BD) background with nothing else on it: no scenery, no props, "
    "no floor shadow."
)


@dataclass(frozen=True)
class AssembledPrompt:
    """A prompt ready to send, plus the pieces it was built from.

    Attributes:
        text: the full prompt.
        inputs: reference images, in the order the role lines number them.
        blocks: the agent-written blocks as ``(kind, label, text)``, kept for
            ``check_prompt`` so issues can name where they came from.
        missing_sheets: cast ids in the shot that have no approved sheet yet.
    """

    text: str
    inputs: tuple[Path, ...]
    blocks: tuple[tuple[Block, str, str], ...]
    missing_sheets: tuple[str, ...]


@dataclass(frozen=True)
class Issue:
    """One problem found in a prompt.

    Attributes:
        level: ``error`` blocks the stage; ``warning`` is reported and allowed.
        where: which block, e.g. ``CHAR ian`` or ``SHOT``.
        message: what's wrong and what to do instead.
    """

    level: Literal["error", "warning"]
    where: str
    message: str


def keyframe_prompt(episode: Episode, ref: PinRef) -> AssembledPrompt:
    """Assembles the image prompt for one keyframe.

    Args:
        episode: the loaded episode (plan + series).
        ref: the keyframe, from ``Episode.pins``.

    Returns:
        The assembled prompt with its reference images.
    """
    series = episode.series
    width, height = episode.plan.size
    orientation = "Vertical" if height > width else "Horizontal"

    parts = [series.look.strip()]
    if ref.pin.close:
        parts.append(series.lens.strip())

    # CHAR blocks, and a reference image for every character with an approved sheet.
    blocks: list[tuple[Block, str, str]] = []
    inputs: list[Path] = []
    roles: list[str] = []
    missing: list[str] = []
    character_lines: list[str] = []
    cast = ref.pin.cast if ref.pin.cast is not None else ref.shot.cast
    for cast_id in cast:
        member, sheet = episode.cast_member(cast_id)
        character_lines.append(f"- {member.name}: {member.block.strip()}")
        blocks.append(("CHAR", cast_id, member.block))
        if sheet is None:
            missing.append(cast_id)
            continue
        inputs.append(sheet)
        roles.append(
            f"Picture {len(inputs)} is the character sheet for {member.name}. It is a "
            "character reference, not a frame: do not copy its plain background, its "
            "composition or its side-by-side layout."
        )
    if character_lines:
        parts.append("Characters:\n" + "\n".join(character_lines))

    setting = episode.set_sentence(ref.take.set)
    blocks.append(("SET", ref.take.set, setting))
    parts.append(f"Setting: {setting.strip()}")

    blocks.append(("SHOT", ref.id, ref.pin.shot))
    parts.append(f"Shot: {orientation} {width}x{height} frame. {ref.pin.shot.strip()}")

    if roles:
        parts.append("References:\n" + "\n".join(roles))

    return AssembledPrompt("\n\n".join(parts), tuple(inputs), tuple(blocks), tuple(missing))


def sheet_prompt(episode: Episode, cast_id: str) -> AssembledPrompt:
    """Assembles the prompt that draws one character's four-view sheet.

    Args:
        episode: the loaded episode (plan + series).
        cast_id: the character, from the plan's or the series' cast.

    Returns:
        The assembled prompt; its inputs are the character's likeness pictures.
    """
    member, _ = episode.cast_member(cast_id)
    inputs = episode.cast_references(cast_id)
    # Edit models treat picture 1 as the image to change and weight the start of
    # the prompt most. Leading with the style block made them restyle the avatar
    # in place (same pose, same dark background), so the task and layout come
    # first, and the "make a new picture" instruction opens the prompt.
    parts: list[str] = []
    if inputs:
        parts.append(
            f"Make a new picture, not an edit of the reference: a full-body character sheet of "
            f"{member.name}, the person shown in the reference picture."
        )
    parts += [
        SHEET_LAYOUT,
        f"Characters:\n- {member.name}: {member.block.strip()}",
        f"Drawing style: {episode.series.look.strip()}",
    ]
    # Likeness pictures are photos or avatars in some other style: the model
    # should take the person from them, never the rendering.
    roles = [
        f"Picture {n} shows what {member.name} looks like. Use it only for the face, hair, "
        "facial hair, glasses, clothes and accessories; redraw them in the drawing style above. "
        "Do not copy its pose, framing, background, lighting or colours of light."
        for n in range(1, len(inputs) + 1)
    ]
    if roles:
        parts.append("References:\n" + "\n".join(roles))
    return AssembledPrompt("\n\n".join(parts), inputs, (("CHAR", cast_id, member.block),), ())


def check_prompt(
    prompt: AssembledPrompt, palette: dict[str, str], banned: list[str]
) -> list[Issue]:
    """Lints the agent-written blocks of an assembled prompt.

    Args:
        prompt: from ``keyframe_prompt``.
        palette: the series palette, used to suggest hex codes.
        banned: the series banned phrases, lowercase.

    Returns:
        Issues in block order; empty when the prompt is clean.
    """
    issues: list[Issue] = []
    for kind, label, text in prompt.blocks:
        where = f"{kind} {label}"
        lowered = text.lower()
        words = set(_WORD.findall(lowered))

        if kind == "CHAR":
            for word in sorted(words & STYLE_WORDS):
                issues.append(
                    Issue("error", where, f"style word {word!r}: style belongs in the LOOK block")
                )
        for word in sorted(words & TEXT_WORDS):
            issues.append(
                Issue(
                    "error",
                    where,
                    f"asks for {word!r}: image models garble text; captions and "
                    "titles are drawn in code",
                )
            )
        for phrase in banned:
            if re.search(rf"\b{re.escape(phrase)}\b", lowered):
                issues.append(Issue("error", where, f"banned by the series: {phrase!r}"))
        issues += _colour_warnings(where, text, palette)

    issues += [
        Issue("warning", f"CHAR {cast_id}", "no approved sheet; the face will drift between frames")
        for cast_id in prompt.missing_sheets
    ]
    return issues


def _colour_warnings(where: str, text: str, palette: dict[str, str]) -> list[Issue]:
    """Warns about colour names in sentences that carry no hex code.

    Args:
        where: block label for the issue.
        text: the block's text.
        palette: series palette; a matching entry is offered as the fix.

    Returns:
        One warning per colour word that isn't pinned by a hex in its sentence.
    """
    issues: list[Issue] = []
    for sentence in _SENTENCE.split(text):
        if _HEX.search(sentence):
            continue
        for word in sorted(set(_WORD.findall(sentence.lower())) & COLOUR_WORDS):
            hint = f"; the palette has {word} = {palette[word]}" if word in palette else ""
            issues.append(
                Issue("warning", where, f"colour {word!r} has no hex code in its sentence{hint}")
            )
    return issues
