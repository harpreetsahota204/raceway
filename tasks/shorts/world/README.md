# world: what a lane works in

Everything here is copied verbatim into each lane's workspace before the model
starts. It is the task's environment, not the harness's — the engine never
imports from it.

- `studio/` — a small Python package + CLI (`studio check`, `studio clock`,
  `studio spend`) that validates an episode plan and times it against the
  voice. Every paid call (a cloned-voice render, a character sheet) goes
  through one gateway: dry-run by default, content-addressed cache, spend
  ledger, provider adapters.
- `series/demo/` — the demo series: look, palette, cast and sets an episode
  inherits. Swap this for your own identity.
- `episodes/example/` — a complete, valid ~29-second episode (script, sources
  and plan): the reference a lane should imitate.
- `tests/` — the studio package's own suite. The gate (`../gate.py`) runs the
  same validators the CLI does.

Everything a lane produces is text; the film is rendered by code downstream,
so a race costs nothing beyond the racing models' own tokens.
