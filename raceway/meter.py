"""Spend and model identity for one Claude Code session, as reported by Nexus.

Nexus is the referee for the race engine: ``nexus claude usage --json`` prices
every row at Fireworks/Anthropic list rates and includes subagents, while Claude
Code's own estimate misprices models it doesn't know. ``raceway.race`` polls
``read_session`` during each lane's turn to enforce the budget and to record
which models actually served the lane.

Entry point: ``read_session``. Nothing here raises: a failed reading returns
``None`` and the caller decides what a blind meter means.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Reading:
    """One snapshot of a session's usage.

    Attributes:
        cost_usd: total spend in USD, parent plus subagents, at list price.
        models: every ``displayModel`` seen in parent and subagent rows.
        unpriced: rows Nexus could not price; nonzero means cost is understated.
    """

    cost_usd: float
    models: frozenset[str]
    unpriced: int


def read_session(session_id: str) -> Reading | None:
    """Reads current usage for one Claude Code session from Nexus.

    Args:
        session_id: the UUID passed to Claude Code via ``--session-id``.

    Returns:
        The reading, or ``None`` if Nexus has nothing yet (its transcript is
        written a few seconds after the process starts) or couldn't be read.
    """
    try:
        proc = subprocess.run(
            ["nexus", "claude", "usage", "--session", session_id, "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # A missing transcript shows up as a nonzero exit or non-JSON output, not as
    # a zero-cost reading, so callers can tell "nothing yet" from "$0".
    if proc.returncode != 0:
        return None
    try:
        return parse_usage(json.loads(proc.stdout))
    except (ValueError, KeyError, TypeError, AttributeError):
        # AttributeError covers JSON that isn't an object (e.g. a bare list).
        return None


def parse_usage(data: dict[str, Any]) -> Reading:
    """Turns ``nexus claude usage --json`` output into a ``Reading``.

    Args:
        data: the parsed JSON object.

    Returns:
        The reading, with subagent rows folded into the models seen.

    Raises:
        KeyError, TypeError, ValueError: if the JSON isn't the expected shape.
    """
    # Subagent rows are listed separately; fold them in so the model record
    # covers every call the session made, not just the parent's.
    models = {row["displayModel"] for row in data.get("rows", [])}
    for sub in data.get("subagents", []):
        models |= {row["displayModel"] for row in sub.get("rows", [])}

    return Reading(
        cost_usd=float(data["grandTotals"]["cost"]),
        models=frozenset(models),
        unpriced=int(data.get("unpriced", 0)),
    )
