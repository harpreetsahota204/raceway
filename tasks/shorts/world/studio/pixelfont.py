"""A 5x7 pixel bitmap font for captions burned into logical-resolution frames.

This ffmpeg build has no libass or drawtext, and pixel-art captions should be
crisp bitmap blocks anyway: glyphs are drawn at the logical grid resolution
(one font pixel = one logical pixel) and upscaled with the picture, so every
letter lands on the same visible pixel grid as the art.

Entry points: ``text_width``, ``draw_text``. Used by ``studio.captions``
(``burn_caption``) in the finish stage.
"""

from __future__ import annotations

import numpy as np

GLYPH_W: int = 5
GLYPH_H: int = 7
SPACING: int = 1

# Each glyph is 7 rows of 5 bits ('1' = ink). Uppercase only: captions are
# shouted in caps, the way short-form captions usually are.
_RAW: dict[str, str] = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 00110 00110",
    ",": "00000 00000 00000 00000 00110 00100 01000",
    "!": "00100 00100 00100 00100 00100 00000 00100",
    "?": "01110 10001 00001 00010 00100 00000 00100",
    "'": "00100 00100 00000 00000 00000 00000 00000",
    '"': "01010 01010 00000 00000 00000 00000 00000",
    "-": "00000 00000 00000 01110 00000 00000 00000",
    ":": "00000 00100 00000 00000 00000 00100 00000",
    ";": "00000 00100 00000 00000 00110 00100 01000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "&": "01100 10010 10100 01000 10101 10010 01101",
}

GLYPHS: dict[str, np.ndarray] = {
    char: np.array([[bit == "1" for bit in row] for row in pattern.split()], dtype=bool)
    for char, pattern in _RAW.items()
}
BLANK: np.ndarray = np.zeros((GLYPH_H, GLYPH_W), dtype=bool)
SPACE_W: int = 3


def text_width(text: str) -> int:
    """Returns the pixel width of one line of text at scale 1.

    Args:
        text: uppercase caption text; unknown characters render as spaces.

    Returns:
        Width in logical pixels, not counting the trailing letter spacing.
    """
    if not text:
        return 0
    width = 0
    for char in text:
        width += SPACE_W if char == " " else GLYPH_W
        width += SPACING
    return width - SPACING


def draw_text(
    buf: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
) -> None:
    """Draws one line of text onto an RGB frame, optionally with a 1 px outline.

    Args:
        buf: RGB uint8 frame; text is clipped to its bounds.
        text: text to draw; uppercased, unknown characters become spaces.
        x: left edge of the line in pixels.
        y: top edge of the line in pixels.
        color: fill colour.
        outline: outline colour drawn on all 8 neighbours, or ``None``.
    """
    height, width = buf.shape[0], buf.shape[1]
    upper = text.upper()

    def paint(colour: tuple[int, int, int], dx: int, dy: int) -> None:
        """Blits every glyph's ink pixels offset by ``(dx, dy)``."""
        cursor = x + dx
        for char in upper:
            if char == " ":
                cursor += SPACE_W + SPACING
                continue
            glyph = GLYPHS.get(char, BLANK)
            for gy in range(GLYPH_H):
                for gx in range(GLYPH_W):
                    if glyph[gy, gx]:
                        px, py = cursor + gx, y + dy + gy
                        if 0 <= px < width and 0 <= py < height:
                            buf[py, px] = colour
            cursor += GLYPH_W + SPACING

    if outline is not None:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
            paint(outline, dx, dy)
    paint(color, 0, 0)
