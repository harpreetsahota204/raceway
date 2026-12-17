"""Tests that ``plan.yaml`` mistakes fail at load time with a useful message."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from studio.plan import Plan, load_plan
from studio.providers.base import JSONValue


def test_valid_plan_loads_from_yaml(tmp_path: Path, plan_data: dict[str, JSONValue]) -> None:
    """The fixture plan round-trips through YAML and keeps its structure."""
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan_data))
    plan = load_plan(path)
    assert [shot.id for shot in plan.shots()] == ["S1", "S2", "S3"]
    assert plan.size == (1080, 1920)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p["takes"][0]["shots"][0].update(pinz=[]), "Extra inputs"),
        (lambda p: p["takes"][1]["shots"][0].update(id="S1"), "duplicate ids: S1"),
        (lambda p: p["takes"][0].pop("join_out"), "needs a join_out"),
        (lambda p: p["takes"][1].update(join_out={"type": "cut", "frames": 0}), "must not have"),
        (lambda p: p["takes"][0].update(join_out={"type": "cut", "frames": 4}), "frames: 0"),
        (lambda p: p["takes"][0].update(join_out={"type": "whip", "frames": 40}), "1..12"),
        (lambda p: p["takes"][0]["shots"][0]["pins"][0]["at"].update(word="gavel"), "not in"),
        (lambda p: p["takes"][0]["shots"][0]["pins"][0]["at"].update(nth=2), "occurrence 2"),
        (lambda p: p["takes"][0]["shots"][0]["pins"][0]["at"].update(word="two words"), "one word"),
        (lambda p: p["takes"][0]["shots"][1].update(pins=[]), "at least 1"),
        (lambda p: p["takes"][0]["shots"][1].update(words="—"), "no speakable"),
        (lambda p: p["takes"][0]["shots"][0].update(speaker="ghost"), "not in voices"),
        (lambda p: p.pop("voices"), "not in voices"),
    ],
    ids=[
        "typo-key",
        "duplicate-id",
        "missing-join",
        "join-after-last",
        "cut-with-frames",
        "join-too-long",
        "anchor-missing",
        "anchor-nth",
        "anchor-multiword",
        "no-pins",
        "no-words",
        "unknown-speaker",
        "missing-voices",
    ],
)
def test_invalid_plans_are_rejected(
    plan_data: dict[str, JSONValue],
    mutate: Callable[[dict[str, JSONValue]], object],
    message: str,
) -> None:
    """Each broken plan fails validation and the error names the problem."""
    mutate(plan_data)
    with pytest.raises(ValidationError, match=message):
        Plan.model_validate(plan_data)
