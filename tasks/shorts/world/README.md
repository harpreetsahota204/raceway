# world: what a lane works in

Everything here is copied verbatim into each lane's workspace before the model
starts. It is the task's environment, not the harness's — the engine never
imports from it.

- `studio/` — a small Python package + CLI (`studio check`, `studio clock`,
  `studio sheets`, `studio keyframes`, `studio spend`) that turns an episode
  plan into validated, priced model calls. Every call goes through one gateway:
  dry-run by default, content-addressed cache, spend ledger, provider adapters.
- `series/demo/` — the demo series: look, palette, banned list, cast and sets
  an episode inherits. Swap this for your own identity.
- `episodes/example/` — a complete, valid ~29-second episode on the mock
  provider (script, sources and plan): the reference a lane should imitate.
  How the plan's blocks become image prompts: `../PROMPTS.md`.
- `tests/` — the studio package's own suite (72 tests). The gate (`../gate.py`)
  runs the same validators the CLI does.

The pack runs entirely on the free `mock` provider, so a race costs nothing
beyond the racing models' own tokens.
