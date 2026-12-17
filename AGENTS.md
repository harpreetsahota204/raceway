# For AI agents operating raceway

This repo races real models for real money. The rules below keep that safe and
the results honest. They are instructions, not suggestions.

## Before anything

- Run `uv run raceway doctor --task shorts` first. Fix what it reports (usually
  `nexus claude on`, or a model id not registered with
  `nexus claude on --model <id>`) before proposing a run.
- `doctor` never spends. Everything else in this file is about `raceway run`,
  which does.

## Spending money

- Never run `raceway run` without the user's explicit go-ahead for *this* run:
  the idea, the models and the budget. `--yes` exists so a typo or an
  unattended agent can't start spend by accident; do not treat it as consent.
- Default to the smallest useful budget ($1–2 per lane) and the bundled
  `shorts` task, which spends nothing beyond the models' tokens.
- Quote the plan back before running: models, per-lane budget, total.
- Ctrl-C aborts cleanly; so does `kill <pid>` on the harness — lanes are killed
  within a second and marked `aborted`. Never leave a race running unattended
  in a background shell the user can't see.

## Reading results

- Outputs land in `runs/<run-id>/`; `compare.html` is the deliverable. Quote
  `result.json` (stop reason, spend, turns) rather than paraphrasing it.
- `stop_reason: budget` means the model didn't finish; don't present it as a
  finished attempt. `max_turns` likewise.
- `gate_passed` is the harness's check only. It says the artifacts validate,
  not that they're good — read the artifacts before judging.
- A lane's `models_seen` listing anything besides its own model is a fairness
  problem; report it instead of quoting the run's cost.

## Working on the repo

- The engine (`raceway/`) is task-agnostic. Anything about episodes, word
  counts or the demo series belongs in `tasks/shorts/`, never in `raceway/`.
- A new task pack needs: `task.yaml`, `brief.md`, `world/`, at least one gate
  command and one artifact. Test it by seeding a workspace and running its gate
  (see `tests/test_shorts_task.py`) — the gate must be passable and failable.
- Gates run harness-side with `$RACEWAY_TASK` set; never seed the gate or the
  brief into the lane's workspace, where the model could edit them.
- After each turn: `uv run pytest` and `uv run ruff check raceway/ tests/ tasks/`.

## Layout

```
raceway/            the engine: lanes, watchdog, meter, sandbox, compare page
tasks/<name>/       task packs: brief, world, gate, artifacts
runs/               race outputs; gitignored, safe to delete when cold
tests/packs/demo/   a minimal pack the engine tests use
```
