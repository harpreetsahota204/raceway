"""Stage 5: one image per keyframe, then a storyboard to approve.

The last cheap stop before video spend. For every pin in the
plan this stage:

1. assembles the prompt and writes it to ``build/keyframes/prompts/<id>.txt``,
   so you can read exactly what would be sent;
2. checks it; any error stops the stage before a single call;
3. prices the whole stage first, so a stage never stops half-done on budget;
4. only with ``spend=True``, makes the calls through the gateway;
5. copies the images to ``build/keyframes/<id>.png`` and, once every pin has
   one, tiles ``build/keyframes/storyboard.jpg``.

Entry point: ``run_keyframes``. Called by ``studio keyframes`` (``studio.cli``).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from studio.cache import Cache
from studio.episode import Episode
from studio.gateway import run_stage
from studio.ledger import Ledger
from studio.prompts import Issue, check_prompt, keyframe_prompt
from studio.providers.base import GenerationRequest, Provider
from studio.tiles import tile_grid

STAGE = "keyframes"


@dataclass(frozen=True)
class KeyframeRow:
    """The outcome for one keyframe.

    Attributes:
        id: keyframe id, ``<shot id>.<n>``.
        status: ``cached``, ``dry_run`` (would be generated) or ``generated``.
        estimate_usd: cost if it still needs generating; 0 when cached.
        image: ``build/keyframes/<id>.png``, or ``None`` if not generated yet.
    """

    id: str
    status: str
    estimate_usd: float
    image: Path | None


@dataclass(frozen=True)
class KeyframeReport:
    """What the stage did, for the CLI to print.

    Attributes:
        issues: ``(keyframe id, issue)`` from the prompt checker.
        rows: one per keyframe in film order; empty if errors stopped the stage.
        to_spend_usd: estimated cost of every keyframe not yet cached.
        storyboard: the tiled sheet, once every keyframe has an image.
    """

    issues: list[tuple[str, Issue]]
    rows: list[KeyframeRow]
    to_spend_usd: float
    storyboard: Path | None

    @property
    def has_errors(self) -> bool:
        """Returns True if any prompt issue is an error."""
        return _has_errors(self.issues)


def run_keyframes(
    episode: Episode, provider: Provider, cache: Cache, ledger: Ledger, spend: bool = False
) -> KeyframeReport:
    """Runs the keyframe stage for an episode.

    Args:
        episode: the loaded episode.
        provider: the image backend named by the series' ``models.image``.
        cache: the shared output cache.
        ledger: this episode's ledger.
        spend: make real calls; otherwise report cost only (the default).

    Returns:
        The stage report.

    Raises:
        BudgetExceeded: generating the uncached keyframes would exceed the
            episode budget. Raised before any call is made.
        ProviderError: a keyframe can't be priced (e.g. more sheets than the
            model reads); the message names the keyframe.
    """
    out_dir = episode.build / "keyframes"
    prompt_dir = out_dir / "prompts"
    # Start from a clean folder so an image or prompt left by an earlier plan
    # can't pass for current. Nothing paid is lost: images come back from the cache.
    shutil.rmtree(out_dir, ignore_errors=True)
    prompt_dir.mkdir(parents=True)
    series = episode.series
    width, height = episode.plan.size

    # 1-2. Assemble, save and check every prompt before touching the gateway.
    requests: list[tuple[str, GenerationRequest]] = []
    issues: list[tuple[str, Issue]] = []
    for ref in episode.pins():
        prompt = keyframe_prompt(episode, ref)
        references = "".join(f"[picture {n}] {path}\n" for n, path in enumerate(prompt.inputs, 1))
        (prompt_dir / f"{ref.id}.txt").write_text(
            references + ("\n" if references else "") + prompt.text
        )
        issues += [(ref.id, issue) for issue in check_prompt(prompt, series.palette, series.banned)]
        request = GenerationRequest(
            kind="image",
            model=series.models.image.model_for(len(prompt.inputs)),
            prompt=prompt.text,
            stage=STAGE,
            inputs=prompt.inputs,
            params={"size": [width, height]},
        )
        requests.append((ref.id, request))

    if _has_errors(issues):
        return KeyframeReport(issues, [], 0.0, None)

    # 3-4. Price the whole stage, then spend only if all of it fits the budget;
    #      cached keyframes come back from the cache for free.
    results, to_spend = run_stage(
        STAGE, requests, provider, cache, ledger, episode.plan.budget_usd, spend, "keyframes"
    )

    # 5. Copy images into the build folder and tile the storyboard when complete.
    rows: list[KeyframeRow] = []
    for pin_id, result in results:
        image = None
        if result.path is not None:
            image = out_dir / f"{pin_id}.png"
            shutil.copyfile(result.path, image)
        rows.append(KeyframeRow(pin_id, result.status, result.estimate_usd, image))

    storyboard = None
    if all(row.image is not None for row in rows):
        labels = storyboard_labels(episode)
        # The filter never drops a row here; it only narrows the type for the checker.
        tiles = [(row.image, labels[row.id]) for row in rows if row.image is not None]
        storyboard = tile_grid(tiles, out_dir / "storyboard.jpg")
    return KeyframeReport(issues, rows, to_spend, storyboard)


def _has_errors(issues: list[tuple[str, Issue]]) -> bool:
    """Returns True if any ``(keyframe id, issue)`` pair holds an error."""
    return any(issue.level == "error" for _, issue in issues)


def storyboard_labels(episode: Episode) -> dict[str, str]:
    """Returns a storyboard label per keyframe id: id, time if the clock exists, anchor word.

    The clock is optional here so a storyboard can be reviewed before the
    voice is recorded; with ``build/clock.json`` present, labels add seconds.
    """
    anchors = {ref.id: ref.pin.at.word for ref in episode.pins()}
    seconds: dict[str, float] = {}
    clock_path = episode.build / "clock.json"
    if clock_path.exists():
        clock = json.loads(clock_path.read_text())
        for take in clock["takes"]:
            for shot in take["shots"]:
                for number, pin in enumerate(shot["pins"], start=1):
                    seconds[f"{shot['id']}.{number}"] = pin["frame"] / clock["fps"]
    return {
        pin_id: f"{pin_id}  {seconds[pin_id]:.2f}s  {anchors[pin_id]}"
        if pin_id in seconds
        else f"{pin_id}  {anchors[pin_id]}"
        for pin_id in anchors
    }
