"""Task packs: what a lane is asked to build and how the harness judges it.

A task pack is a folder with a ``task.yaml`` and everything the lane needs:

- ``brief.md`` — the locked brief both lanes receive on turn 1. Rendered with
  ``idea``, ``budget`` and ``task`` filled in.
- ``world/`` — seeded verbatim into every lane's workspace (the task's code,
  fixtures and examples). Lanes work in a private copy, so they can't see the
  pack's own brief or gate.
- ``setup`` — shell commands run once in the workspace at seed time (installs,
  downloads), before any model spend.
- ``gate`` — named shell commands run in the workspace after every turn. A
  lane passes the gate only when every command exits 0; their output is fed
  back to the model on failure. Gate commands run harness-side (outside the
  lane's sandbox) and get ``$RACEWAY_TASK`` pointing at the pack, so a pack
  can ship its own checker without exposing it to the model.
- ``artifacts`` — workspace-relative files shown side by side on the
  comparison page. A plain string is rendered by extension (``.mp4`` video,
  images, audio, anything else as text); ``{path: ..., as: video|image|audio|
  text|link}`` overrides the kind (``as: auto`` is the default).
- ``vars`` — placeholder defaults the brief may use (e.g. ``seconds: 30``);
  a run overrides them per race, and the gate reads them as
  ``$RACEWAY_VAR_<NAME>``.

The engine (``raceway.race``) knows nothing about videos, episodes or word
counts; a task pack is the whole task. Entry points: ``load_task``,
``available_tasks``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml

TASK_FILE: str = "task.yaml"
DEFAULT_BRIEF: str = "brief.md"
DEFAULT_WORLD: str = "world"


class TaskError(ValueError):
    """Raised when a task pack is missing files or its task.yaml is malformed."""


@dataclass(frozen=True)
class GateCommand:
    """One automatic check, run in the lane workspace after every turn.

    Attributes:
        name: short label for logs and the comparison page.
        run: shell command; exit 0 passes. ``$RACEWAY_TASK`` points at the pack.
    """

    name: str
    run: str


ARTIFACT_KINDS: tuple[str, ...] = ("auto", "text", "video", "image", "audio", "link")

# How a plain-string artifact is shown, by file extension. Anything unlisted is text.
_EXTENSION_KINDS: dict[str, str] = {
    ".mp4": "video",
    ".webm": "video",
    ".mov": "video",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".svg": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".ogg": "audio",
    ".m4a": "audio",
    ".flac": "audio",
}


@dataclass(frozen=True)
class Artifact:
    """One workspace file shown on the comparison page.

    Attributes:
        path: workspace-relative path of the file.
        as_: how to render it: one of ``ARTIFACT_KINDS``; ``auto`` picks by
            extension (media) or falls back to text.
    """

    path: str
    as_: str = "auto"

    @property
    def kind(self) -> str:
        """Returns the rendering kind, resolving ``auto`` by file extension."""
        if self.as_ != "auto":
            return self.as_
        return _EXTENSION_KINDS.get(Path(self.path).suffix.lower(), "text")


def _parse_artifacts(raw: object) -> tuple[Artifact, ...]:
    """Parses ``task.yaml``'s ``artifacts`` list into validated artifacts.

    Args:
        raw: list of path strings or ``{path, as}`` mappings.

    Returns:
        The artifacts, in order.

    Raises:
        TaskError: an entry is malformed or names an unknown rendering kind.
    """
    if not isinstance(raw, list):
        raise TaskError("artifacts: expected a list of paths or {path, as} mappings")
    artifacts: list[Artifact] = []
    for entry in raw:
        if isinstance(entry, str):
            artifacts.append(Artifact(entry))
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise TaskError(f"artifacts: entry {entry!r} needs a `path` string")
        kind = str(entry.get("as", "auto"))
        if kind not in ARTIFACT_KINDS:
            raise TaskError(
                f"artifacts: {entry['path']!r} has unknown `as: {kind}` "
                f"(choose from {', '.join(ARTIFACT_KINDS)})"
            )
        artifacts.append(Artifact(entry["path"], kind))
    return tuple(artifacts)


@dataclass(frozen=True)
class TaskPack:
    """A validated task pack.

    Attributes:
        name: pack name, used in run records and defaults.
        root: the pack's folder.
        description: one line for ``raceway doctor`` and the README of record.
        brief: path of the brief template.
        world: path of the folder seeded into each lane workspace.
        setup: shell commands run once in the workspace at seed time.
        gate: the automatic checks, in order.
        artifacts: files shown on the comparison page, with how to render each.
        vars: placeholder defaults the brief may use; a run can override them.
    """

    name: str
    root: Path
    description: str
    brief: Path
    world: Path
    setup: tuple[str, ...]
    gate: tuple[GateCommand, ...]
    artifacts: tuple[Artifact, ...]
    vars: tuple[tuple[str, str], ...] = ()

    def render_brief(self, idea: str, budget_usd: float, overrides: dict[str, str]) -> str:
        """Renders the brief a lane receives on its first turn.

        Args:
            idea: the story or task idea, verbatim.
            budget_usd: the lane's spend cap.
            overrides: per-run values for the pack's vars (``{"seconds": "100"}``).

        Returns:
            The brief text.

        Raises:
            TaskError: the template uses a placeholder that is neither an
                engine value nor a declared var.
        """
        # Declared vars, with the run's overrides on top; unknown overrides are
        # ignored here and rejected by the CLI, which knows the declared set.
        values = dict(self.vars) | overrides
        try:
            return Template(self.brief.read_text()).substitute(
                idea=idea, budget=f"${budget_usd:.2f}", task=self.name, **values
            )
        except (KeyError, ValueError) as error:
            declared = ", ".join(f"${name}" for name in values) or "(none)"
            raise TaskError(
                f"{self.brief}: the brief template may only use $idea, $budget, $task and the "
                f"pack's declared vars {declared} ({error}); escape any other $ as $$"
            ) from error


def load_task(root: Path) -> TaskPack:
    """Loads and validates a task pack from its folder.

    Args:
        root: the pack's folder, holding ``task.yaml``.

    Returns:
        The validated pack.

    Raises:
        TaskError: the pack is missing files or ``task.yaml`` is malformed.
    """
    root = root.resolve()
    spec_path = root / TASK_FILE
    if not spec_path.is_file():
        raise TaskError(f"{root}: no {TASK_FILE}; a task pack needs one")
    try:
        spec = yaml.safe_load(spec_path.read_text())
    except yaml.YAMLError as error:
        raise TaskError(f"{spec_path} is not valid YAML: {error}") from error
    if not isinstance(spec, dict):
        raise TaskError(f"{spec_path}: expected a mapping at the top level")

    description = str(spec.get("description", ""))
    brief = root / str(spec.get("brief", DEFAULT_BRIEF))
    world = root / str(spec.get("world", DEFAULT_WORLD))
    setup = tuple(str(command) for command in spec.get("setup") or [])
    gate = tuple(
        GateCommand(name=str(command["name"]), run=str(command["run"]))
        for command in spec.get("gate") or []
    )
    raw_vars = spec.get("vars") or {}
    if not isinstance(raw_vars, dict):
        raise TaskError(f"{spec_path}: vars must be a mapping of name to default value")
    vars = tuple((str(name), str(value)) for name, value in raw_vars.items())

    problems: list[str] = []
    if not brief.is_file():
        problems.append(f"brief template not found: {spec.get('brief', DEFAULT_BRIEF)}")
    if not world.is_dir():
        problems.append(f"world folder not found: {spec.get('world', DEFAULT_WORLD)}")
    if not gate:
        problems.append("gate: needs at least one command")
    artifacts: tuple[Artifact, ...] = ()
    try:
        artifacts = _parse_artifacts(spec.get("artifacts") or [])
    except TaskError as error:
        problems.append(str(error))
    else:
        if not artifacts:
            problems.append("artifacts: needs at least one workspace file to compare")
    if problems:
        raise TaskError(f"{root}: " + "; ".join(problems))

    return TaskPack(
        name=str(spec.get("name", root.name)),
        root=root,
        description=description,
        brief=brief,
        world=world,
        setup=setup,
        gate=gate,
        artifacts=artifacts,
        vars=vars,
    )


def available_tasks(tasks_root: Path) -> list[TaskPack]:
    """Loads every task pack under ``tasks/``, sorted by name.

    Args:
        tasks_root: the repo's ``tasks/`` folder.

    Returns:
        Valid packs only; broken packs are skipped (``doctor`` reports them).
    """
    if not tasks_root.is_dir():
        return []
    packs: list[TaskPack] = []
    for child in sorted(tasks_root.iterdir()):
        if child.is_dir() and (child / TASK_FILE).is_file():
            # Never let one broken pack hide the rest.
            with contextlib.suppress(TaskError):
                packs.append(load_task(child))
    return packs
