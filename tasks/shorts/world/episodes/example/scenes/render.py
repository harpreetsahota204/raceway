#!/usr/bin/env python3
"""Scene code for the example episode: draws the clockmaker short as 180x320 pixel frames.

This is the reference for the frame contract: read ``build/clock.json`` for
the film's frame count and every shot and pin frame, then write one RGB PNG
per film frame to ``build/frames/``. The pipeline (``studio render``) checks
the grid and frame count, upscales nearest 6x and encodes.

Any language or stack works for scene code — this one uses Python, numpy and
Pillow. Animation runs on twos: poses change every second film frame.

Run from the workspace root:  uv run python episodes/example/scenes/render.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
W, H = 180, 320

# --- palette (any colour is allowed; these are this episode's picks) ---------
INK = (22, 18, 24)
NIGHT = (28, 24, 36)
WALL = (58, 44, 48)
WALL_D = (42, 32, 38)
WOOD = (110, 76, 51)
WOOD_D = (84, 58, 40)
WOOD_L = (146, 104, 68)
RUST = (193, 68, 14)
RUST_L = (242, 163, 61)
SUN = (255, 209, 102)
BRASS = (214, 160, 60)
BRASS_L = (255, 226, 130)
TEAL = (31, 122, 112)
TEAL_D = (20, 82, 78)
PLUM = (109, 59, 94)
PLUM_D = (76, 40, 68)
CHAR = (43, 43, 43)
CHAR_L = (70, 68, 74)
SKIN = (176, 137, 104)
SKIN_D = (136, 101, 74)
MOUST = (236, 232, 224)
CREAM = (242, 226, 196)
WHITE = (255, 246, 229)
SKY0 = (38, 32, 60)
SKY1 = (92, 48, 72)
SKY2 = (193, 68, 14)
SKY3 = (242, 163, 61)
WATER = (40, 52, 84)
WATER_D = (28, 36, 60)
WATER_L = (193, 110, 50)
MARA_SKIN = (198, 158, 124)
BRAID = (38, 30, 36)
LENS = (200, 220, 225)

BAYER = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32
) / 16.0


def new_frame(color: tuple[int, int, int]) -> np.ndarray:
    """Returns a blank logical frame filled with ``color``."""
    buf = np.empty((H, W, 3), dtype=np.uint8)
    buf[:, :] = color
    return buf


def rect(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    """Fills the half-open rectangle ``[x0, x1) x [y0, y1)``, clipped to the frame."""
    xa, xb = max(0, x0), min(W, x1)
    ya, yb = max(0, y0), min(H, y1)
    if xa < xb and ya < yb:
        buf[ya:yb, xa:xb] = color


def px(buf: np.ndarray, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Sets one pixel if it is inside the frame."""
    if 0 <= x < W and 0 <= y < H:
        buf[y, x] = color


def disc(buf: np.ndarray, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    """Fills a pixel disc of radius ``r``."""
    for y in range(max(0, cy - r), min(H, cy + r + 1)):
        for x in range(max(0, cx - r), min(W, cx + r + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                buf[y, x] = color


def line(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    """Draws a Bresenham pixel line."""
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy
    while True:
        px(buf, x0, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def dither_rect(
    buf: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color_a: tuple[int, int, int],
    color_b: tuple[int, int, int],
    ratio: float,
) -> None:
    """Fills a rectangle with an ordered dither blend: ``ratio`` share of ``color_b``."""
    for y in range(max(0, y0), min(H, y1)):
        for x in range(max(0, x0), min(W, x1)):
            buf[y, x] = color_b if BAYER[y & 3, x & 3] < ratio else color_a


def dither_gradient(
    buf: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    colors: tuple[tuple[int, int, int], ...],
    vertical: bool = True,
) -> None:
    """Fills a rectangle with an ordered dither gradient through ``colors``."""
    steps = len(colors) - 1
    for y in range(max(0, y0), min(H, y1)):
        for x in range(max(0, x0), min(W, x1)):
            t = (y - y0) / max(1, y1 - y0 - 1) if vertical else (x - x0) / max(1, x1 - x0 - 1)
            position = min(t, 0.9999) * steps
            index = int(position)
            frac = position - index
            buf[y, x] = colors[index + 1] if BAYER[y & 3, x & 3] < frac else colors[index]


def sky_band(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Paints a dusk sky gradient (deep violet -> plum -> rust -> gold)."""
    dither_gradient(buf, x0, y0, x1, y1, (SKY0, SKY1, SKY2, SKY3))


# --- props -------------------------------------------------------------------


def draw_pendulum_clock(buf: np.ndarray, cx: int, cy: int, phase: int, radius: int = 9) -> None:
    """Draws one wall clock: case, cream face, hands, and a swinging pendulum."""
    rect(buf, cx - radius - 2, cy - radius - 2, cx + radius + 3, cy + radius + 3, WOOD_D)
    disc(buf, cx, cy, radius, CREAM)
    rect(buf, cx, cy - radius + 2, cx + 1, cy, INK)
    rect(buf, cx, cy, cx + radius - 3, cy + 1, INK)
    # Pendulum swings with the animation pose.
    swing = (-5, -3, 0, 3, 5, 3, 0, -3)[phase % 8]
    line(buf, cx, cy + radius + 2, cx + swing, cy + radius + 14, WOOD_L)
    disc(buf, cx + swing, cy + radius + 15, 2, BRASS)


def draw_window(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int, sun_drop: float = 0.0) -> None:
    """Draws a framed window onto a dusk sky with a sinking sun and rooftops."""
    rect(buf, x0 - 3, y0 - 3, x1 + 3, y1 + 3, WOOD_D)
    sky_band(buf, x0, y0, x1, y1)
    sun_y = int(y0 + (y1 - y0) * 0.45 + sun_drop * (y1 - y0) * 0.5)
    disc(buf, (x0 + x1) // 2, sun_y, 8, SUN)
    # Rooftops silhouette along the bottom of the window.
    roof = y1 - 14
    rect(buf, x0, roof + 6, x1, y1, INK)
    for rx, rw, rh in ((x0, 16, 10), (x0 + 20, 14, 16), (x0 + 40, 18, 8)):
        rect(buf, rx, roof + 6 - rh, rx + rw, y1, INK)
    rect(buf, (x0 + x1) // 2, y0, (x0 + x1) // 2 + 1, y1, WOOD_D)
    rect(buf, x0, (y0 + y1) // 2, x1, (y0 + y1) // 2 + 1, WOOD_D)


def draw_watch(buf: np.ndarray, cx: int, cy: int, anim: int, r: int = 5) -> None:
    """Draws the small brass pocket watch with a glint that twinkles."""
    disc(buf, cx, cy, r + 1, INK)
    disc(buf, cx, cy, r, BRASS)
    disc(buf, cx - 1, cy - 1, max(1, r - 3), BRASS_L)
    rect(buf, cx, cy - r + 1, cx + 1, cy + 1, INK)
    rect(buf, cx, cy, cx + max(1, r - 2), cy + 1, INK)
    if anim % 2 == 0:
        px(buf, cx + r - 1, cy - r + 1, WHITE)
        px(buf, cx + r, cy - r, WHITE)


def draw_ivo(buf: np.ndarray, cx: int, feet: int, pose: str = "show") -> None:
    """Draws Ivo at medium distance: wiry, tan, white moustache, round glasses, teal apron."""
    rect(buf, cx - 9, feet - 6, cx - 2, feet, INK)
    rect(buf, cx + 2, feet - 6, cx + 9, feet, INK)
    rect(buf, cx - 11, feet - 44, cx + 11, feet - 6, CREAM)
    for row in range(28):
        half = 8 + row // 8
        rect(buf, cx - half, feet - 36 + row, cx + half, feet - 35 + row, TEAL)
    rect(buf, cx - 8, feet - 34, cx - 6, feet - 10, TEAL_D)
    rect(buf, cx + 6, feet - 34, cx + 8, feet - 10, TEAL_D)
    # Head: tan skin, white moustache, round spectacles, grey hair at the sides.
    disc(buf, cx, feet - 54, 10, SKIN)
    rect(buf, cx - 10, feet - 62, cx - 8, feet - 52, (168, 160, 156))
    rect(buf, cx + 8, feet - 62, cx + 10, feet - 52, (168, 160, 156))
    rect(buf, cx - 6, feet - 60, cx - 1, feet - 59, (168, 160, 156))
    disc(buf, cx - 4, feet - 55, 3, LENS)
    disc(buf, cx + 4, feet - 55, 3, LENS)
    rect(buf, cx - 4, feet - 56, cx - 3, feet - 55, INK)
    rect(buf, cx + 3, feet - 56, cx + 4, feet - 55, INK)
    rect(buf, cx - 1, feet - 55, cx + 1, feet - 55, INK)
    rect(buf, cx - 6, feet - 49, cx + 6, feet - 47, MOUST)
    # Arms by pose.
    if pose == "show":
        line(buf, cx + 10, feet - 40, cx + 18, feet - 56, CREAM)
        line(buf, cx + 18, feet - 56, cx + 22, feet - 62, SKIN)
        draw_watch(buf, cx + 24, feet - 68, 0)
        rect(buf, cx - 12, feet - 38, cx - 8, feet - 36, SKIN)
    elif pose == "drop":
        line(buf, cx + 10, feet - 40, cx + 14, feet - 50, CREAM)
        line(buf, cx + 14, feet - 50, cx + 16, feet - 56, SKIN)
        draw_watch(buf, cx + 18, feet - 61, 1)
        line(buf, cx - 10, feet - 40, cx - 14, feet - 34, CREAM)
        line(buf, cx - 14, feet - 34, cx - 15, feet - 30, SKIN)
    elif pose == "soft":
        rect(buf, cx - 10, feet - 38, cx + 10, feet - 33, CREAM)
        rect(buf, cx - 4, feet - 35, cx + 4, feet - 32, SKIN)
    else:  # sprint
        line(buf, cx - 8, feet - 36, cx - 18, feet - 42, CREAM)
        line(buf, cx + 8, feet - 38, cx + 24, feet - 50, CREAM)
        line(buf, cx + 24, feet - 50, cx + 30, feet - 54, SKIN)
        draw_watch(buf, cx + 34, feet - 58, 0)
        rect(buf, cx - 16, feet - 22, cx - 6, feet - 16, TEAL_D)
        line(buf, cx - 12, feet - 8, cx - 20, feet, INK)
        line(buf, cx + 8, feet - 8, cx + 18, feet - 2, INK)


def draw_ivo_close(buf: np.ndarray, cx: int, cy: int, anim: int, raise_brow: bool) -> None:
    """Draws Ivo's face and raised watch large for the close-up."""
    disc(buf, cx, cy, 44, SKIN)
    rect(buf, cx - 44, cy - 44, cx - 34, cy - 6, (168, 160, 156))
    rect(buf, cx + 34, cy - 44, cx + 44, cy - 6, (168, 160, 156))
    rect(buf, cx - 40, cy - 48, cx + 40, cy - 38, (168, 160, 156))
    disc(buf, cx, cy - 58, 14, (168, 160, 156))
    # Round steel spectacles.
    disc(buf, cx - 16, cy - 4, 13, INK)
    disc(buf, cx + 16, cy - 4, 13, INK)
    disc(buf, cx - 16, cy - 4, 11, LENS)
    disc(buf, cx + 16, cy - 4, 11, LENS)
    rect(buf, cx - 5, cy - 6, cx + 5, cy - 3, INK)
    rect(buf, cx - 20, cy - 6, cx - 14, cy, INK)
    rect(buf, cx + 14, cy - 6, cx + 20, cy, INK)
    # Eyebrows: one raised for the boast.
    if raise_brow:
        rect(buf, cx - 30, cy - 22, cx - 6, cy - 19, MOUST)
        rect(buf, cx + 8, cy - 15, cx + 28, cy - 12, MOUST)
    else:
        rect(buf, cx - 30, cy - 16, cx - 6, cy - 13, MOUST)
        rect(buf, cx + 8, cy - 16, cx + 28, cy - 13, MOUST)
    rect(buf, cx - 3, cy + 6, cx + 3, cy + 16, SKIN_D)
    rect(buf, cx - 16, cy + 22, cx + 16, cy + 27, MOUST)
    # The watch held up beside his face.
    draw_watch(buf, cx + 52, cy - 30, anim, r=11)


def draw_mara_close(buf: np.ndarray, cx: int, cy: int, anim: int) -> None:
    """Draws Mara close: braids, round spectacles, plum pinafore, half-built clock."""
    disc(buf, cx, cy, 40, MARA_SKIN)
    # Braids on both sides and hair across the top.
    rect(buf, cx - 48, cy - 30, cx - 38, cy + 26, BRAID)
    rect(buf, cx + 38, cy - 30, cx + 48, cy + 26, BRAID)
    rect(buf, cx - 38, cy - 46, cx + 38, cy - 30, BRAID)
    rect(buf, cx - 30, cy - 52, cx + 30, cy - 40, BRAID)
    disc(buf, cx - 41, cy + 30, 4, PLUM)
    disc(buf, cx + 41, cy + 30, 4, PLUM)
    # Round spectacles and a calm, certain look.
    disc(buf, cx - 15, cy - 2, 11, INK)
    disc(buf, cx + 15, cy - 2, 11, INK)
    disc(buf, cx - 15, cy - 2, 9, LENS)
    disc(buf, cx + 15, cy - 2, 9, LENS)
    rect(buf, cx - 4, cy - 4, cx + 4, cy - 1, INK)
    rect(buf, cx - 19, cy - 4, cx - 13, cy + 2, INK)
    rect(buf, cx + 13, cy - 4, cx + 19, cy + 2, INK)
    rect(buf, cx - 14, cy + 18, cx + 14, cy + 21, INK)
    # White blouse and plum pinafore shoulders.
    rect(buf, cx - 44, cy + 42, cx + 44, cy + 100, CREAM)
    rect(buf, cx - 34, cy + 50, cx + 34, cy + 100, PLUM)
    rect(buf, cx - 6, cy + 42, cx + 6, cy + 54, CREAM)
    # The half-assembled clock in her hands: an open brass case with a gear turning.
    disc(buf, cx + 46, cy + 70, 14, BRASS)
    disc(buf, cx + 46, cy + 70, 10, INK)
    disc(buf, cx + 46, cy + 70, 6, BRASS_L)
    if anim % 2 == 0:
        rect(buf, cx + 44, cy + 62, cx + 48, cy + 66, BRASS)
    else:
        rect(buf, cx + 50, cy + 70, cx + 54, cy + 74, BRASS)
    rect(buf, cx - 30, cy + 60, cx - 10, cy + 72, MARA_SKIN)


def draw_narrator_small(buf: np.ndarray, cx: int, feet: int) -> None:
    """Draws the narrator small on the bridge: charcoal coat, mustard scarf, hands in pockets."""
    rect(buf, cx - 4, feet - 4, cx + 4, feet, INK)
    rect(buf, cx - 7, feet - 22, cx + 7, feet - 4, CHAR)
    rect(buf, cx - 7, feet - 26, cx + 7, feet - 20, RUST)
    disc(buf, cx, feet - 31, 6, (200, 164, 139))
    rect(buf, cx - 6, feet - 37, cx + 6, feet - 33, BRAID)
    rect(buf, cx - 3, feet - 32, cx - 2, feet - 31, INK)
    rect(buf, cx + 2, feet - 32, cx + 3, feet - 31, INK)


# --- compositions ---------------------------------------------------------------


def workshop_back(buf: np.ndarray, anim: int, sun_drop: float = 0.0) -> None:
    """Paints the workshop wall, window, wall of clocks and the workbench."""
    buf[:, :] = WALL
    dither_gradient(buf, 0, 0, W, 90, (WALL_D, WALL))
    for row in range(0, 220, 16):
        rect(buf, 0, row, W, row + 1, WALL_D)
    draw_window(buf, 12, 44, 66, 110, sun_drop)
    draw_pendulum_clock(buf, 104, 58, anim, radius=10)
    draw_pendulum_clock(buf, 140, 50, anim + 2, radius=9)
    draw_pendulum_clock(buf, 162, 96, anim + 4, radius=8)
    # Workbench across the bottom.
    rect(buf, 0, 222, W, 236, WOOD_L)
    rect(buf, 0, 236, W, H, WOOD)
    for x in range(0, W, 40):
        rect(buf, x, 236, x + 1, H, WOOD_D)
    rect(buf, 0, 258, W, 259, WOOD_D)
    # Gears and a loupe lying on the bench.
    disc(buf, 26, 228, 5, BRASS)
    disc(buf, 26, 228, 2, WOOD_D)
    disc(buf, 152, 229, 4, BRASS)
    disc(buf, 152, 229, 1, WOOD_D)


def comp_s1_medium(anim: int, progress: float) -> np.ndarray:
    """S1.1: Ivo holds the watch aloft in the workshop, sure of himself."""
    buf = new_frame(WALL)
    workshop_back(buf, anim)
    # Slow push in: a warm dither glow grows around Ivo and breathes.
    glow = 0.08 + 0.08 * progress + 0.06 * ((anim % 3) / 2)
    dither_rect(buf, 20, 118, 160, 222, WALL, RUST_L, glow)
    draw_ivo(buf, 74, 226 - (anim % 2), "show")
    return buf


def comp_s1_close(anim: int, progress: float) -> np.ndarray:
    """S1.2: close on Ivo's face and the watch, one eyebrow raised."""
    buf = new_frame(WALL)
    dither_gradient(buf, 0, 0, W, H, (WALL, WALL_D))
    glow = 0.10 + 0.08 * progress + 0.08 * ((anim % 3) / 2)
    dither_rect(buf, 0, 30, W, 290, WALL, RUST_L, glow)
    rect(buf, 0, 286, W, H, WOOD)
    draw_ivo_close(buf, 78, 158 - (anim % 2), anim, raise_brow=True)
    return buf


def comp_s2_window(anim: int, progress: float) -> np.ndarray:
    """S2.1: the sun sinks below the rooftops; Ivo notices, smile gone."""
    buf = new_frame(WALL)
    # A bigger window view: the sun drops fast across the shot.
    rect(buf, 26, 40, 130, 190, WOOD_D)
    sky_band(buf, 30, 44, 126, 186)
    sun_y = int(100 + progress * 62)
    disc(buf, 78, sun_y, 16, SUN)
    dither_rect(buf, 30, sun_y, 126, 186, SKY2, SKY3, 0.22 + 0.14 * ((anim % 3) / 2))
    for cx, cy, width in ((34, 58, 18), (96, 76, 14)):
        x = cx + (anim % 16)
        if x + width > 126:
            x = 30 + (x + width - 126)
        rect(buf, x, cy, min(126, x + width), cy + 4, SKY1)
    rect(buf, 30, 158, 126, 186, INK)
    for rx, rw, rh in ((30, 22, 14), (56, 20, 22), (82, 26, 12), (108, 18, 18)):
        rect(buf, rx, 158 - rh, rx + rw, 186, INK)
    rect(buf, 78, 44, 79, 186, WOOD_D)
    rect(buf, 30, 112, 126, 113, WOOD_D)
    # A clock on the wall beside the window.
    draw_pendulum_clock(buf, 156, 70, anim, radius=9)
    rect(buf, 0, 222, W, 236, WOOD_L)
    rect(buf, 0, 236, W, H, WOOD)
    # Ivo at the right, watch lowered, face fallen.
    draw_ivo(buf, 136, 226 - (anim % 2), "drop")
    return buf


def comp_s2_clocks(anim: int, progress: float) -> np.ndarray:
    """S2.2: the wall of pendulum clocks, each a beat behind the last."""
    buf = new_frame(WALL)
    dither_gradient(buf, 0, 0, W, H, (WALL_D, WALL))
    for row in range(0, 240, 18):
        rect(buf, 0, row, W, row + 1, WALL_D)
    # Five clocks; each swings with a phase one step later than the one before.
    xs = (22, 56, 90, 124, 158)
    for index, cx in enumerate(xs):
        draw_pendulum_clock(buf, cx, 78, anim - index, radius=11)
        # Long shadows falling down-right across the bench.
        line(buf, cx + 6, 100, cx + 20 + index * 4, 240, WALL_D)
    dither_rect(buf, 0, 120, W, 240, WALL, SKY1, 0.12 + 0.08 * progress + 0.06 * ((anim % 3) / 2))
    rect(buf, 0, 240, W, 252, WOOD_L)
    rect(buf, 0, 252, W, H, WOOD)
    for x in range(0, W, 36):
        rect(buf, x, 252, x + 1, H, WOOD_D)
    disc(buf, 30, 244, 4, BRASS)
    disc(buf, 148, 245, 5, BRASS)
    return buf


def comp_s3_promise(anim: int, progress: float) -> np.ndarray:
    """S3.1: close on Mara with her half-built clock; Ivo softens beside her."""
    buf = new_frame(WALL)
    dither_gradient(buf, 0, 0, W, H, (WALL_D, WALL))
    dither_rect(buf, 0, 20, W, 300, WALL, RUST_L, 0.12 + 0.06 * progress + 0.08 * ((anim % 3) / 2))
    # Ivo in profile at the left, softened.
    disc(buf, 24, 158, 30, SKIN)
    rect(buf, 0, 132, 18, 190, (168, 160, 156))
    disc(buf, 22, 152, 8, LENS)
    rect(buf, 20, 150, 24, 154, INK)
    rect(buf, 18, 176, 34, 181, MOUST)
    rect(buf, 0, 196, 46, 260, CREAM)
    rect(buf, 0, 208, 40, 260, TEAL)
    # Mara and her clock on the right.
    draw_mara_close(buf, 112, 150 - (anim % 2), anim)
    rect(buf, 0, 290, W, H, WOOD)
    return buf


def comp_s4_sprint(anim: int, progress: float) -> np.ndarray:
    """S4.1: Ivo sprints the canal towpath, watch held out like a lantern."""
    buf = new_frame(SKY0)
    sky_band(buf, 0, 0, W, 120)
    disc(buf, 120, 108, 14, SUN)
    # Far bank buildings scrolling past.
    scroll = anim * 3
    for i in range(8):
        x = (i * 34 - scroll) % (W + 34) - 17
        rect(buf, x, 74, x + 26, 150, SKY1)
        rect(buf, x + 4, 62, x + 16, 74, SKY1)
    # Canal water on the left, with moving reflections.
    rect(buf, 0, 150, 76, H, WATER)
    for i in range(10):
        y = 156 + i * 15
        x = (i * 23 + scroll * 2) % (W + 30) - 30
        rect(buf, max(0, x), y, min(76, x + 22), y + 2, WATER_L if i % 2 else WATER_D)
    # Towpath and brick wall on the right.
    rect(buf, 70, 150, W, H, (104, 78, 70))
    for row in range(150, H, 16):
        rect(buf, 70, row, W, row + 1, (80, 58, 54))
        for x in range(70 + (8 if (row // 16) % 2 else 0), W, 22):
            rect(buf, x, row, x + 1, row + 16, (80, 58, 54))
    rect(buf, 70, 150, 76, H, WOOD_D)
    # Speed lines behind Ivo.
    for i in range(4):
        y = 178 + i * 22
        x = (i * 37 - scroll * 3) % (W + 40) - 40
        rect(buf, max(74, x), y, max(74, x) + 26, y + 2, RUST_L)
    # Ivo, mid-stride, the watch glowing ahead of him.
    bob = 2 if anim % 2 == 0 else 0
    dither_rect(buf, 120, 120, 176, 190, (104, 78, 70), RUST_L, 0.18 + 0.12 * progress)
    draw_ivo(buf, 92, 250 - bob, "sprint")
    # Lantern glow around the watch.
    for dx, dy in ((-10, 0), (10, 0), (0, -10), (0, 10)):
        px(buf, 92 + 34 + dx, 250 - bob - 58 + dy, SUN)
    return buf


def comp_s5_low(anim: int, progress: float) -> np.ndarray:
    """S5.1: low angle from the water; Ivo silhouetted against the last orange band."""
    buf = new_frame(SKY0)
    sky_band(buf, 0, 0, W, 210)
    dither_rect(buf, 0, 120, W, 210, SKY2, SUN, 0.22)
    # Dying sun band on the horizon.
    rect(buf, 0, 196, W, 210, SUN)
    # Dark buildings on both sides.
    rect(buf, 0, 120, 44, 214, INK)
    rect(buf, 136, 104, W, 214, INK)
    rect(buf, 146, 88, 164, 104, INK)
    # Towpath edge and water foreground.
    rect(buf, 0, 214, W, 228, (80, 58, 54))
    rect(buf, 0, 228, W, H, WATER_D)
    for i in range(8):
        y = 234 + i * 11
        x = (i * 29 + anim * 2) % (W + 20) - 20
        rect(buf, max(0, x), y, min(W, x + 30), y + 2, WATER_L if i % 2 else WATER)
    # Ivo silhouetted, watch blazing in his outstretched hand.
    bob = anim % 2
    draw_ivo_silhouette(buf, 78, 226 - bob, "lantern")
    cx, cy = 78 + 36, 226 - bob - 62
    radius = 16 + int(progress * 8) + (anim % 4) * 2
    for y in range(max(0, cy - radius), min(H, cy + radius)):
        for x in range(max(0, cx - radius), min(W, cx + radius)):
            d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if d <= radius and BAYER[y & 3, x & 3] < 1 - d / radius:
                buf[y, x] = SUN if d < radius * 0.6 else RUST_L
    draw_watch(buf, cx, cy, anim, r=7)
    return buf


def draw_ivo_silhouette(buf: np.ndarray, cx: int, feet: int, pose: str) -> None:
    """Draws Ivo as a dark silhouette for the low-angle shot."""
    rect(buf, cx - 9, feet - 6, cx - 2, feet, INK)
    rect(buf, cx + 2, feet - 6, cx + 9, feet, INK)
    rect(buf, cx - 11, feet - 44, cx + 11, feet - 6, INK)
    disc(buf, cx, feet - 54, 10, INK)
    line(buf, cx + 10, feet - 40, cx + 26, feet - 54, INK)
    line(buf, cx + 26, feet - 54, cx + 34, feet - 58, INK)


def comp_s5_wide(anim: int, progress: float) -> np.ndarray:
    """S5.2: wide dusk canal; Ivo small ahead of the light; the narrator on the bridge."""
    buf = new_frame(SKY0)
    sky_band(buf, 0, 0, W, 120)
    rect(buf, 0, 96, W, 104, SUN)
    # A warm sky pulse and clouds drifting across the dusk.
    dither_rect(buf, 0, 56, W, 100, SKY1, SKY2, 0.20 + 0.12 * ((anim % 3) / 2))
    for cx, cy, width in ((28, 26, 26), (110, 40, 22), (150, 18, 18)):
        x = (cx + anim // 2) % (W + 40) - 20
        rect(buf, x, cy, x + width, cy + 5, SKY1)
    # Distant bank silhouette and the long canal.
    rect(buf, 0, 104, W, 128, INK)
    for rx, rw, rh in ((0, 30, 14), (34, 22, 20), (60, 28, 12), (120, 24, 18), (148, 32, 10)):
        rect(buf, rx, 104 - rh, rx + rw, 128, INK)
    rect(buf, 0, 128, W, H, WATER_D)
    dither_gradient(buf, 0, 128, W, H, (WATER, WATER_D))
    # Dying light reflections down the centre of the water.
    for i in range(14):
        y = 134 + i * 13
        width = max(4, 30 - i * 2)
        x = 90 - width // 2 + int(8 * np.sin((anim + i) * 1.1))
        rect(buf, x, y, x + width, y + 3, RUST_L if i % 3 else SUN)
    # Towpath on the right, receding to the horizon.
    for i in range(12):
        y = 128 + i * 16
        x0 = 118 - i * 2
        rect(buf, x0, y, W, y + 16, (104, 78, 70))
    rect(buf, 118, 128, 120, H, WOOD_D)
    # Ivo small ahead on the towpath, watch glowing.
    draw_ivo_silhouette(buf, 104, 172, "lantern")
    dither_rect(buf, 134, 118, 150, 134, (104, 78, 70), SUN, 0.4 + 0.2 * progress)
    draw_watch(buf, 137, 120, anim, r=3)
    # Brick bridge in the foreground with the narrator watching.
    rect(buf, 0, 236, W, 252, (120, 70, 58))
    rect(buf, 0, 252, W, H, (86, 52, 46))
    for x in range(0, W, 24):
        rect(buf, x, 236, x + 1, 252, (86, 52, 46))
    for x in range(0, W, 22):
        rect(buf, x + (10 if (x // 22) % 2 else 0), 252, x + 11, H, (70, 42, 38))
    rect(buf, 0, 222, W, 236, (120, 70, 58))
    rect(buf, 0, 222, W, 224, (150, 90, 72))
    draw_narrator_small(buf, 150, 222 - (anim % 2))
    return buf


def compose(
    frame: int,
    shots: dict[str, tuple[int, int]],
    pins: dict[str, int],
) -> np.ndarray:
    """Returns the logical frame for film frame ``frame``."""
    anim = frame // 2  # animation on twos: 12 poses per second on a 24 fps timeline
    s1, s2, s3, s4, s5 = (shots[key] for key in ("S1", "S2", "S3", "S4", "S5"))

    def progress(span: tuple[int, int]) -> float:
        """Returns 0..1 through a shot's frame range."""
        return max(0.0, min(1.0, (frame - span[0]) / max(1, span[1] - span[0] - 1)))

    if s1[0] <= frame < s1[1]:
        if frame < pins["S1.2"]:
            return comp_s1_medium(anim, progress(s1))
        return comp_s1_close(anim, (frame - pins["S1.2"]) / max(1, s1[1] - pins["S1.2"]))
    if s2[0] <= frame < s2[1]:
        if frame < pins["S2.2"]:
            return comp_s2_window(anim, (frame - s2[0]) / max(1, pins["S2.2"] - s2[0]))
        return comp_s2_clocks(anim, (frame - pins["S2.2"]) / max(1, s2[1] - pins["S2.2"]))
    if s3[0] <= frame < s3[1]:
        return comp_s3_promise(anim, progress(s3))
    if s4[0] <= frame < s4[1]:
        buf = comp_s4_sprint(anim, progress(s4))
        # Whip join out of T1: a four-frame horizontal shake across the cut.
        if frame < s4[0] + 2:
            return np.roll(buf, 14 if frame == s4[0] else -10, axis=1)
        if frame < s4[0] + 4:
            return np.roll(buf, 6 if frame == s4[0] + 2 else -3, axis=1)
        return buf
    if frame < pins["S5.2"]:
        return comp_s5_low(anim, (frame - s5[0]) / max(1, pins["S5.2"] - s5[0]))
    return comp_s5_wide(anim, (frame - pins["S5.2"]) / max(1, s5[1] - pins["S5.2"]))


def main() -> None:
    """Renders every frame of the film into ``build/frames/``."""
    clock = json.loads((ROOT / "build" / "clock.json").read_text())
    shots: dict[str, tuple[int, int]] = {}
    pins: dict[str, int] = {}
    for take in clock["takes"]:
        for shot in take["shots"]:
            shots[shot["id"]] = (shot["start"], shot["end"])
            for number, pin in enumerate(shot["pins"], start=1):
                pins[f"{shot['id']}.{number}"] = pin["frame"]
    frames_dir = ROOT / "build" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()
    for frame in range(clock["duration_frames"]):
        Image.fromarray(compose(frame, shots, pins), mode="RGB").save(
            frames_dir / f"{frame:05d}.png"
        )
    print(f"wrote {clock['duration_frames']} frames to {frames_dir}")


if __name__ == "__main__":
    main()
