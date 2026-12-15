"""Stage: candidate character sheets for you to choose from and approve.

A character sheet is the picture every keyframe attaches so a character looks
the same from frame to frame. This stage draws candidates; it
never approves one. For each character it:

1. assembles the sheet prompt (LOOK, CHAR, the fixed layout, a role line per
   likeness picture) and writes it to ``build/sheets/<cast id>/prompt.txt``;
2. checks the CHAR block; any error stops the stage before a single call;
3. asks for several candidates that differ only by seed, priced as one stage;
4. only with ``spend=True``, makes the calls through the gateway;
5. copies them to ``build/sheets/<cast id>/candidate-<n>.png`` and, once all
   exist, tiles ``build/sheets/candidates.jpg`` to compare them side by side.

Approval stays with you: pick a candidate, check it (for the host, against
the character's approval notes), copy it next to the file that declares
the character and set its ``sheet:``.

Entry point: ``run_sheets``. Called by ``studio sheets`` (``studio.cli``).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from studio.cache import Cache
from studio.episode import Episode, EpisodeError
from studio.gateway import run_stage
from studio.ledger import Ledger
from studio.prompts import SHEET_SIZE, Issue, check_prompt, sheet_prompt
from studio.providers.base import GenerationRequest, Provider
from studio.tiles import tile_grid

STAGE = "sheets"

# Three seeds is enough to see whether a model can hold the likeness at all,
# for about the price of one keyframe each.
DEFAULT_CANDIDATES = 3


@dataclass(frozen=True)
class SheetRow:
    """The outcome for one candidate sheet.

    Attributes:
        cast_id: the character.
        seed: the seed that tells this candidate apart from its siblings.
        status: ``cached``, ``dry_run`` (would be generated) or ``generated``.
        estimate_usd: cost if it still needs generating; 0 when cached.
        image: ``build/sheets/<cast id>/candidate-<seed>.png``, or ``None`` if
            not generated yet.
    """

    cast_id: str
    seed: int
    status: str
    estimate_usd: float
    image: Path | None


@dataclass(frozen=True)
class SheetReport:
    """What the stage did, for the CLI to print.

    Attributes:
        cast_ids: the characters drawn, in order.
        issues: ``(cast id, issue)`` from the prompt checker.
        rows: one per candidate; empty if errors stopped the stage.
        to_spend_usd: estimated cost of every candidate not yet cached.
        grid: all candidates tiled for comparison, once every one has an image.
    """

    cast_ids: list[str]
    issues: list[tuple[str, Issue]]
    rows: list[SheetRow]
    to_spend_usd: float
    grid: Path | None

    @property
    def has_errors(self) -> bool:
        """Returns True if any prompt issue is an error."""
        return any(issue.level == "error" for _, issue in self.issues)


def sheet_targets(episode: Episode, cast_ids: list[str] | None = None) -> list[str]:
    """Returns which characters to draw sheets for.

    Args:
        episode: the loaded episode.
        cast_ids: explicit choice; drawn even if they already have a sheet.
            ``None`` means every character in the episode's shots that has no
            approved sheet yet, in order of first appearance.

    Returns:
        Cast ids, without duplicates.

    Raises:
        EpisodeError: an explicit id isn't in the plan's or the series' cast.
    """
    if cast_ids is not None:
        known = set(episode.plan.cast) | set(episode.series.cast)
        unknown = [cast_id for cast_id in cast_ids if cast_id not in known]
        if unknown:
            raise EpisodeError(
                f"unknown cast: {', '.join(unknown)}; known: {', '.join(sorted(known))}"
            )
        return list(dict.fromkeys(cast_ids))

    in_shots = [cast_id for shot in episode.plan.shots() for cast_id in shot.cast]
    return [
        cast_id for cast_id in dict.fromkeys(in_shots) if episode.cast_member(cast_id)[1] is None
    ]


def run_sheets(
    episode: Episode,
    provider: Provider,
    cache: Cache,
    ledger: Ledger,
    cast_ids: list[str] | None = None,
    candidates: int = DEFAULT_CANDIDATES,
    spend: bool = False,
    model: str | None = None,
) -> SheetReport:
    """Draws candidate character sheets for an episode's cast.

    Args:
        episode: the loaded episode; spend counts against its budget.
        provider: the image backend named by the series' ``models.image``.
        cache: the shared output cache.
        ledger: this episode's ledger.
        cast_ids: which characters; see ``sheet_targets``.
        candidates: how many seeds to try per character, at least 1.
        spend: make real calls; otherwise report cost only (the default).
        model: try this model instead of the series' choice, to compare models
            on the same prompt. Outputs are cached per model, so switching back
            costs nothing.

    Returns:
        The stage report.

    Raises:
        ValueError: ``candidates`` is below 1.
        EpisodeError: an explicit cast id is unknown.
        BudgetExceeded: generating the uncached candidates would exceed the
            episode budget. Raised before any call is made.
        ProviderError: a candidate can't be priced; the message names it.
    """
    if candidates < 1:
        raise ValueError(f"candidates must be at least 1, got {candidates}")
    targets = sheet_targets(episode, cast_ids)
    out_dir = episode.build / STAGE
    # Start clean so a candidate from an earlier prompt can't pass for current;
    # paid images come back from the cache.
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    series = episode.series

    # 1-2. Assemble, save and check each character's prompt before any call.
    requests: list[tuple[str, GenerationRequest]] = []
    # (cast id, seed) per request, in the same order, for naming the outputs.
    slots: list[tuple[str, int]] = []
    issues: list[tuple[str, Issue]] = []
    for cast_id in targets:
        prompt = sheet_prompt(episode, cast_id)
        (out_dir / cast_id).mkdir()
        references = "".join(f"[picture {n}] {path}\n" for n, path in enumerate(prompt.inputs, 1))
        (out_dir / cast_id / "prompt.txt").write_text(
            references + ("\n" if references else "") + prompt.text
        )
        issues += [
            (cast_id, issue) for issue in check_prompt(prompt, series.palette, series.banned)
        ]
        # 3. Same prompt, different seeds: distinct cache keys, comparable candidates.
        for seed in range(1, candidates + 1):
            request = GenerationRequest(
                kind="image",
                model=model or series.models.image.model_for(len(prompt.inputs)),
                prompt=prompt.text,
                stage=STAGE,
                inputs=prompt.inputs,
                params={"size": list(SHEET_SIZE), "seed": seed},
            )
            requests.append((f"{cast_id} #{seed}", request))
            slots.append((cast_id, seed))

    if any(issue.level == "error" for _, issue in issues):
        return SheetReport(targets, issues, [], 0.0, None)

    # 4. Price everything, then spend only if it all fits the budget.
    results, to_spend = run_stage(
        STAGE, requests, provider, cache, ledger, episode.plan.budget_usd, spend, "sheets"
    )

    # 5. Copy candidates into the build folder; tile them once all exist.
    rows: list[SheetRow] = []
    for (cast_id, seed), (_, result) in zip(slots, results, strict=True):
        image = None
        if result.path is not None:
            image = out_dir / cast_id / f"candidate-{seed}.png"
            shutil.copyfile(result.path, image)
        rows.append(SheetRow(cast_id, seed, result.status, result.estimate_usd, image))

    grid = None
    if rows and all(row.image is not None for row in rows):
        tiles = [(row.image, f"{row.cast_id} #{row.seed}") for row in rows if row.image is not None]
        # One row per character, so candidates for the same person sit side by side.
        grid = tile_grid(tiles, out_dir / "candidates.jpg", columns=candidates, thumb_width=480)
    return SheetReport(targets, issues, rows, to_spend, grid)
