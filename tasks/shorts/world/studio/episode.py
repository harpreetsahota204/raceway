"""An episode as the stages see it: its plan merged with its series.

``load_episode`` reads ``<episode>/plan.yaml`` and ``series/<name>/series.yaml``,
then checks what neither file can check alone: every set and character a take
or shot names exists in exactly one of the two, and every sheet or reference
picture a character declares is on disk. Stages (``studio.keyframes``
and later ones) take an ``Episode`` and never read the YAML files themselves.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from studio.plan import Pin, Plan, Shot, Take, load_plan
from studio.series import CastMember, Series, load_series


class EpisodeError(ValueError):
    """Raised when a plan and its series don't fit together."""


@dataclass(frozen=True)
class PinRef:
    """One keyframe with everything around it that a prompt needs.

    Attributes:
        id: stable keyframe id, ``<shot id>.<n>`` with ``n`` counting from 1 in the shot.
        take: the take it belongs to.
        shot: the shot it belongs to.
        pin: the keyframe itself.
    """

    id: str
    take: Take
    shot: Shot
    pin: Pin


@dataclass(frozen=True)
class Episode:
    """A validated plan plus its series, with lookups that resolve ids.

    Created by ``load_episode``; read by every stage.

    Attributes:
        root: the episode folder.
        plan: the episode plan.
        series: the series it belongs to.
        series_dir: the series folder, for resolving series sheet paths.
    """

    root: Path
    plan: Plan
    series: Series
    series_dir: Path

    @property
    def build(self) -> Path:
        """Returns the episode's disposable ``build/`` folder."""
        return self.root / "build"

    def cast_member(self, cast_id: str) -> tuple[CastMember, Path | None]:
        """Returns a character and the absolute path of its approved sheet, if any.

        Episode cast sheets resolve against the episode folder, series cast
        sheets against the series folder.
        """
        member, base = self._declared(cast_id)
        return member, (base / member.sheet if member.sheet else None)

    def cast_references(self, cast_id: str) -> tuple[Path, ...]:
        """Returns absolute paths of a character's likeness pictures, in declared order."""
        member, base = self._declared(cast_id)
        return tuple(base / reference for reference in member.references)

    def _declared(self, cast_id: str) -> tuple[CastMember, Path]:
        """Returns a character and the folder its file paths are relative to."""
        if cast_id in self.plan.cast:
            return self.plan.cast[cast_id], self.root
        return self.series.cast[cast_id], self.series_dir

    def set_sentence(self, set_id: str) -> str:
        """Returns the one-sentence description of a setting."""
        if set_id in self.plan.sets:
            return self.plan.sets[set_id]
        return self.series.sets[set_id]

    def pins(self) -> Iterator[PinRef]:
        """Yields every keyframe in film order with its id, take and shot."""
        for take in self.plan.takes:
            for shot in take.shots:
                for number, pin in enumerate(shot.pins, start=1):
                    yield PinRef(f"{shot.id}.{number}", take, shot, pin)


def load_episode(root: Path, series_root: Path) -> Episode:
    """Loads an episode and its series and checks their references.

    Args:
        root: the episode folder, holding ``plan.yaml``.
        series_root: the folder holding all series (the repo's ``series/``).

    Returns:
        The validated episode.

    Raises:
        EpisodeError: the series is missing, an id is defined in both files,
            a take or shot names a set or character that doesn't exist, or a
            character's sheet or reference file is missing.
        pydantic.ValidationError: either file breaks its schema.
    """
    plan = load_plan(root / "plan.yaml")
    series_dir = series_root / plan.series
    if not (series_dir / "series.yaml").exists():
        raise EpisodeError(f"plan names series {plan.series!r} but {series_dir} has no series.yaml")
    series = load_series(series_dir / "series.yaml")

    # An id defined in both places would make it ambiguous which one a prompt uses.
    for kind, mine, theirs in (("cast", plan.cast, series.cast), ("set", plan.sets, series.sets)):
        clash = sorted(set(mine) & set(theirs))
        if clash:
            raise EpisodeError(f"{kind} ids defined in both plan and series: {', '.join(clash)}")

    # Every reference must resolve before any prompt is built.
    problems = [
        f"take {take.id}: unknown set {take.set!r}"
        for take in plan.takes
        if take.set not in plan.sets and take.set not in series.sets
    ]
    problems += [
        f"shot {shot.id}: unknown cast {cast_id!r}"
        for shot in plan.shots()
        for cast_id in shot.cast
        if cast_id not in plan.cast and cast_id not in series.cast
    ]
    # Sheets and references are hashed into cache keys and sent to models, so a
    # missing file must fail here, not halfway through a stage.
    declared = [(cast_id, member, root) for cast_id, member in plan.cast.items()]
    declared += [(cast_id, member, series_dir) for cast_id, member in series.cast.items()]
    problems += [
        f"cast {cast_id}: no file {base / name}"
        for cast_id, member, base in declared
        for name in ([member.sheet] if member.sheet else []) + member.references
        if not (base / name).is_file()
    ]
    if problems:
        raise EpisodeError("; ".join(problems))

    return Episode(root, plan, series, series_dir)
