"""Tiles images into one labelled review grid (storyboards, contact sheets).

Review happens on sheets, not by flipping through files: a storyboard of every
keyframe, later contact sheets of rendered clips. One sheet, in film order, each
tile labelled, is what you (and a critic agent) approve at a gate.
Entry point: ``tile_grid``. Called by ``studio.keyframes`` and ``studio.sheets``.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Near-black backdrop so tiles read as frames, not as one image.
BACKGROUND: tuple[int, int, int] = (26, 20, 24)
LABEL_HEIGHT = 34
GUTTER = 8


def tile_grid(
    tiles: list[tuple[Path, str]], out: Path, columns: int = 6, thumb_width: int = 216
) -> Path:
    """Writes a grid of labelled thumbnails, left to right, top to bottom.

    Args:
        tiles: ``(image path, label)`` pairs in the order to show them.
        out: output image path; the format follows the suffix (``.jpg``, ``.png``).
        columns: tiles per row.
        thumb_width: tile width in pixels; height keeps the first image's aspect.

    Returns:
        ``out``.

    Raises:
        ValueError: ``tiles`` is empty.
    """
    if not tiles:
        raise ValueError("nothing to tile")

    # Every tile shares the first image's aspect ratio; the format is locked per
    # episode, so a mismatch is itself worth seeing as a squashed tile.
    with Image.open(tiles[0][0]) as first:
        thumb_height = round(thumb_width * first.height / first.width)
    rows = -(-len(tiles) // columns)  # ceiling division
    cell_w, cell_h = thumb_width + GUTTER, thumb_height + LABEL_HEIGHT + GUTTER
    sheet = Image.new("RGB", (columns * cell_w + GUTTER, rows * cell_h + GUTTER), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)

    for index, (path, label) in enumerate(tiles):
        x = GUTTER + (index % columns) * cell_w
        y = GUTTER + (index // columns) * cell_h
        with Image.open(path) as image:
            sheet.paste(image.convert("RGB").resize((thumb_width, thumb_height)), (x, y))
        draw.text((x + 2, y + thumb_height + 6), label, fill=(240, 236, 228), font=font)

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
