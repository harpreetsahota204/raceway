"""Word tokens and measured word timings: the shared vocabulary of plan and clock.

``plan.yaml`` names narration words ("pin this keyframe on *painting*"), and the
voice transcript says when each word was spoken. Both sides go through
``tokenize`` so they compare equal regardless of case or punctuation.
``load_words`` reads faster-whisper JSON, the format the voice stage writes
(``{"segments": [{"words": [{"word", "start", "end"}]}]}``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# A token is a run of letters/digits, optionally joined by apostrophes ("it's").
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Splits text into lowercase comparison tokens with punctuation removed.

    Apostrophes are dropped inside tokens so "girlfriend's" and an ASR's
    "girlfriends" compare equal. Hyphenated words become separate tokens.

    Args:
        text: any narration text.

    Returns:
        Tokens in order, e.g. ``"Bel ami."`` -> ``["bel", "ami"]``.
    """
    return [match.replace("'", "") for match in _TOKEN.findall(text.lower())]


@dataclass(frozen=True)
class TimedToken:
    """One comparison token with the time it was spoken.

    Attributes:
        token: normalized token, as produced by ``tokenize``.
        start: seconds from the start of the voice file.
        end: seconds from the start of the voice file.
    """

    token: str
    start: float
    end: float


def load_words(path: Path) -> list[TimedToken]:
    """Reads a faster-whisper JSON transcript into timed tokens.

    An ASR "word" can tokenize into several tokens ("deep-learning") or none
    (a lone dash); its time span is split evenly across the tokens it yields.

    Args:
        path: transcript JSON with ``segments[].words[]`` entries.

    Returns:
        Timed tokens in spoken order.

    Raises:
        ValueError: the file has no ``segments`` list.
    """
    data = json.loads(path.read_text())
    if not isinstance(data.get("segments"), list):
        raise ValueError(f"{path}: expected faster-whisper JSON with a 'segments' list")

    timed: list[TimedToken] = []
    for segment in data["segments"]:
        for word in segment.get("words", []):
            tokens = tokenize(word["word"])
            if not tokens:
                continue
            # Split the word's span evenly so multi-token words keep their order.
            step = (word["end"] - word["start"]) / len(tokens)
            for index, token in enumerate(tokens):
                start = word["start"] + index * step
                timed.append(TimedToken(token, start, start + step))
    return timed
