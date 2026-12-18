# raceway

Race two or more AI coding models on the same creative task. One idea in,
side-by-side attempts out — with the receipts: every transcript, every gate
report, every dollar.

Everyone posts the one video their favourite model made. That proves nothing:
different prompt, different budget, different luck. raceway runs the models
*fairly* — identical workspace, identical tools, identical budget, only the
model differing — and collects what each one actually did, turn by turn, so you
can read the results side by side and see how each model directed.

## Requirements

- macOS (lanes run under `sandbox-exec`) or Linux (lanes run under
  [`bwrap`](https://github.com/containers/bubblewrap), with unprivileged user
  namespaces enabled; `apt install bubblewrap` on Debian/Ubuntu)
- [`uv`](https://docs.astral.sh/uv/), `git`, `ffmpeg` (task-dependent)
- [Claude Code](https://claude.com/claude-code) 2.1.281+
- **Models must work with Claude Code.** Every lane is a headless
  `claude -p` session with the tools Bash, Read, Edit, Write, Glob, Grep,
  WebSearch and WebFetch. A model that can't reliably drive that tool-calling
  loop (or has too small a context for the brief and workspace) will fail the
  task regardless of the harness. Register each model with Nexus first.
- A [Fireworks Nexus](https://fireworks.ai/) account, connected:

  ```bash
  nexus login
  nexus claude on --model kimi-latest[1m] --model glm-latest[1m]
  ```

  Nexus routes Claude Code to Fireworks models and meters every call at list
  price — it's the referee, so it's required, not optional. Register any model
  you want to race with `--model <id>`; check `nexus claude status --json`.

## Quickstart

```bash
git clone https://github.com/harpreetsahota204/raceway && cd raceway
uv sync
uv run raceway doctor --task path/to/your-pack          # checks everything, spends nothing
uv run raceway run "your idea, one sentence" --task path/to/your-pack \
  --models 'kimi-latest[1m],glm-latest[1m]' --budget 2 --yes
open runs/race-*/compare.html
```

`--yes` is required whenever budget × lanes exceeds $2. Task packs are not
bundled with the engine: a pack is any folder with a `task.yaml`, passed to
`--task` as a name under `tasks/` or as a path (see Task packs below).

## What a run looks like

```
runs/<run-id>/
  run.json                 idea, task, models, budget, start time
  summary.json             one row per lane
  compare.html             the side-by-side report — the deliverable
  lanes/<model>/
    workspace/             the lane's private copy of the task's world
    logs/turn-NNN.jsonl    timestamped stream-json transcript, one per turn
    logs/gates.jsonl       one row per gate check, with its output
    result.json            stop reason, spend, turns, wall time
```

Each lane gets the same locked brief with only the model differing. After every
turn the harness runs the task pack's gate commands; failures go back to the
model as the next turn's prompt, up to `--max-turns`. A lane stops on: gate
passed · budget spent · wall clock out · stall · Ctrl-C.

## Task packs

The engine knows nothing about your task. A **task pack** is a folder (under
`tasks/` or anywhere on disk, passed by path) that answers two questions:
*what is a lane asked to build*, and *what does passing mean*?

```yaml
# task.yaml
name: example
brief: brief.md        # the locked brief; $idea, $budget, $task are filled in
world: world           # copied verbatim into every lane's workspace
setup:                 # run once at seed time, before any model spend
  - uv sync --frozen --quiet
gate:                  # run in the workspace after every turn; all must exit 0
  - name: episode
    run: uv run python "$RACEWAY_TASK/gate.py" check
artifacts:             # files shown side by side on the comparison page
  - episodes/race/episode.mp4    # .mp4 plays inline
  - episodes/race/script.md      # everything else renders as text
  - {path: out/poster.png, as: image}
```

To race models on your own task: write a folder with `task.yaml`, `brief.md`,
`world/` and your gate commands, and pass it with `--task <name-or-path>`. No
engine code changes. `tests/packs/demo/` is the minimal pack the engine tests
use; copy its shape.

A full reference pack lives in the companion repo
[**ainimated**](https://github.com/harpreetsahota204/ainimated) — a code-drawn
pixel-art short film pipeline. Clone both repos side by side and race models on
directing an episode:

```bash
uv run raceway run "a clockmaker who races the sunset" \
  --task ../ainimated/raceway-pack/shorts \
  --models 'kimi-latest[1m],glm-latest[1m]' --budget 2 --yes
```

`artifacts` entries are plain workspace-relative paths or `{path, as}`
mappings. A plain path is rendered by extension (`.mp4`/`.webm`/`.mov` as a
video player, `.png`/`.jpg`/`.gif`/`.svg`/… as an image, `.wav`/`.mp3`/… as
audio, anything else as text); `as: video|image|audio|text|link` overrides
that, and `link` offers the file as a download for formats the page can't
show.

Declared `vars:` (e.g. `seconds: "30"`) fill placeholders in the brief and
reach the gate commands as `$RACEWAY_VAR_<NAME>`; override them per run with
`--var seconds=100`. Long ideas and directions go in a file: `--idea-file
direction.md`. 

## Fairness rules

- Identical starter: every lane's workspace is copied from the same `world/`
  before any clock starts. Install time is never charged to a model.
- Identical flags and tools: both lanes get the same `claude` arguments,
  reasoning effort, and compaction window. Every model alias and the subagent
  slot is pinned to the lane's own model, so background work can't leak to
  another model.
- Lanes can't see each other: separate workspaces, and a per-lane sandbox
  (`sandbox-exec` on macOS, `bwrap` on Linux) blocks the harness repo, other
  lanes, and other sessions' transcripts.
- Spend is metered by Nexus at list price, not by Claude Code's own estimate.
  If the meter goes blind for 3 minutes, the lane is stopped rather than
  spending unaccounted.
- The gate is measured by the harness, never by the model grading itself.

## Development

```bash
uv sync                      # dev deps: pytest, ruff
uv run pytest                # engine + the bundled task pack's own gate
uv run ruff check raceway/ tests/ tasks/
```

`AGENTS.md` covers the same ground for AI agents operating raceway.

## License

MIT — see [LICENSE](LICENSE).
