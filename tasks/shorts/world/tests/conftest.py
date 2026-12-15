"""Shared test fixtures: a small valid plan and synthetic voice transcripts.

Transcripts are generated, not recorded, so every word's time is known exactly
and clock tests can assert precise frame numbers.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from PIL import Image

from studio.episode import Episode, load_episode
from studio.providers.base import JSONValue
from studio.words import TimedToken, load_words

# Two takes, three shots: enough to exercise tiling, joins, pins and cues.
PLAN: dict[str, JSONValue] = {
    "series": "test",
    "fps": 30,
    "budget_usd": 5.0,
    "tail": 1.0,
    "takes": [
        {
            "id": "T1",
            "set": "auction_room",
            "join_out": {"type": "zin", "frames": 4},
            "shots": [
                {
                    "id": "S1",
                    "words": "This painting sold for a fortune.",
                    "idea": "absurd price",
                    "camera": "slow push",
                    "pins": [
                        {"at": {"word": "painting"}, "shot": "wide, gavel raised"},
                        {"at": {"word": "fortune"}, "shot": "gavel down"},
                    ],
                    "sfx": [{"at": {"word": "fortune"}, "cue": "gavel"}],
                },
                {
                    "id": "S2",
                    "words": "Its name is a joke.",
                    "idea": "the gap",
                    "camera": "push into the face",
                    "pins": [{"at": {"word": "name"}, "shot": "close on the blurred face"}],
                },
            ],
        },
        {
            "id": "T2",
            "set": "bar",
            "shots": [
                {
                    "id": "S3",
                    "words": "Montreal, 2014.",
                    "idea": "where and when",
                    "camera": "pull back from the window",
                    "cast": ["ian"],
                    "pins": [{"at": {"word": "montreal"}, "shot": "bar at night"}],
                }
            ],
        },
    ],
}

NARRATION = "This painting sold for a fortune. Its name is a joke. Montreal, 2014."

# A series that defines everything PLAN references: both sets and the cast member "ian".
SERIES: dict[str, JSONValue] = {
    "look": "Flat ink look. No text.",
    "lens": "Soft blurred background.",
    "palette": {"teal": "#2EC4B6", "orange": "#E2571F"},
    "banned": ["lens flare"],
    "models": {"image": {"provider": "mock", "model": "mock-1"}},
    "cast": {
        "ian": {"name": "Ian", "block": "A man in his late twenties.", "sheet": "cast/ian.png"}
    },
    "sets": {"auction_room": "An auction room.", "bar": "A brasserie at night."},
}


@pytest.fixture
def plan_data() -> dict[str, JSONValue]:
    """Returns a fresh deep copy of the valid plan, safe for a test to mutate."""
    return copy.deepcopy(PLAN)


def write_transcript(path: Path, text: str, per_word: float = 0.5, gap: float = 0.0) -> Path:
    """Writes faster-whisper JSON where word ``i`` starts at ``i * (per_word + gap)``.

    Args:
        path: output file.
        text: the words "heard", space-separated, punctuation kept as ASR would.
        per_word: seconds each word lasts.
        gap: silence after each word, in seconds.

    Returns:
        ``path``.
    """
    words = [
        {"word": f" {word}", "start": i * (per_word + gap), "end": i * (per_word + gap) + per_word}
        for i, word in enumerate(text.split())
    ]
    path.write_text(json.dumps({"segments": [{"words": words}]}))
    return path


@pytest.fixture
def narration() -> str:
    """Returns the fixture plan's full narration, as a narrator would say it."""
    return NARRATION


@pytest.fixture
def hear(tmp_path: Path) -> Callable[..., list[TimedToken]]:
    """Returns a function that turns heard text into timed tokens via a real JSON file.

    The function takes ``(text, per_word=0.5, gap=0.0)``; see ``write_transcript``.
    """

    def _hear(text: str, per_word: float = 0.5, gap: float = 0.0) -> list[TimedToken]:
        """Writes a transcript of ``text`` and loads it back as timed tokens."""
        return load_words(write_transcript(tmp_path / "heard.json", text, per_word, gap))

    return _hear


@pytest.fixture
def transcript(hear: Callable[..., list[TimedToken]], narration: str) -> list[TimedToken]:
    """Returns the plan's narration heard perfectly, 0.5 s per word."""
    return hear(narration)


@pytest.fixture
def series_data() -> dict[str, JSONValue]:
    """Returns a fresh deep copy of the valid series, safe for a test to mutate."""
    return copy.deepcopy(SERIES)


@pytest.fixture
def make_episode(
    tmp_path: Path, plan_data: dict[str, JSONValue], series_data: dict[str, JSONValue]
) -> Callable[[], Episode]:
    """Returns a function that writes the (possibly mutated) plan and series and loads them.

    Layout under ``tmp_path``: ``series/test/series.yaml`` with a real 8x8 PNG as
    Ian's sheet, and ``episodes/ep/plan.yaml``. Call it after mutating
    ``plan_data`` or ``series_data`` in the test.
    """

    def _make() -> Episode:
        """Writes both files and returns the loaded episode."""
        series_dir = tmp_path / "series" / "test"
        (series_dir / "cast").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (200, 120, 90)).save(series_dir / "cast" / "ian.png")
        (series_dir / "series.yaml").write_text(yaml.safe_dump(series_data))
        root = tmp_path / "episodes" / "ep"
        root.mkdir(parents=True, exist_ok=True)
        (root / "plan.yaml").write_text(yaml.safe_dump(plan_data))
        return load_episode(root, tmp_path / "series")

    return _make
