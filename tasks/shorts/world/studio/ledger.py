"""Append-only record of every model call an episode paid for (or tried to).

One JSON object per line in ``<episode>/ledger.jsonl``. The gateway appends an
entry for each generated or failed call; cache hits and dry runs cost nothing
and are not recorded. The budget check and ``studio spend`` both read it back,
so spend per stage is a query, not a guess.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal, TypedDict

# Statuses that count against the budget. A failed call is charged at its
# estimate because providers often bill for work done before the failure.
Status = Literal["generated", "failed"]


class LedgerEntry(TypedDict):
    """One recorded model call.

    Keys:
        ts: UTC timestamp, ISO 8601.
        stage: pipeline stage that made the call.
        status: ``generated`` or ``failed``.
        provider, kind, model: what was called.
        key: cache key of the request.
        cost_usd: amount charged against the budget.
        prompt: the exact prompt sent.
        inputs: reference file paths, as strings.
        output: cached output path, or ``None`` for a failure.
        error: failure message, or ``None``.
    """

    ts: str
    stage: str
    status: Status
    provider: str
    kind: str
    model: str
    key: str
    cost_usd: float
    prompt: str
    inputs: list[str]
    output: str | None
    error: str | None


class Ledger:
    """Reads and appends one episode's ``ledger.jsonl``.

    Created by the CLI per episode and passed to the gateway.

    Attributes:
        path: the JSONL file; created on first append.
    """

    def __init__(self, path: Path) -> None:
        """Creates a ledger backed by ``path``."""
        self.path = path

    def append(self, entry: LedgerEntry) -> None:
        """Appends one entry as a single JSON line."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def entries(self) -> list[LedgerEntry]:
        """Returns every entry in file order; an empty list if nothing was spent yet."""
        if not self.path.exists():
            return []
        with self.path.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def spent_usd(self) -> float:
        """Returns the total charged so far, in US dollars."""
        return sum(entry["cost_usd"] for entry in self.entries())

    def spend_by_stage(self) -> dict[str, float]:
        """Returns the total charged per stage, in US dollars."""
        totals: dict[str, float] = defaultdict(float)
        for entry in self.entries():
            totals[entry["stage"]] += entry["cost_usd"]
        return dict(totals)
