# world: what a lane works in

Everything here is copied verbatim into each lane's workspace before the model
starts. It is the task's environment, not the harness's — the engine never
imports from it.

- `studio/` — a small Python package + CLI (`studio check`, `studio voice
  --mock`, `studio clock`, `studio render`, `studio finish`, `studio qa`,
  `studio spend`). It validates the plan, produces the stand-in voice, times
  the plan into `build/clock.json`, checks the logical frames (180x320, one
  per film frame), upscales nearest 6x, burns captions, mixes sound, and runs
  the format / motion / audio QA. Paid calls would go through one gateway
  (dry-run by default, content-addressed cache, spend ledger); nothing in this
  task spends money.
- `series/demo/` — the demo series: the pixel-art look contract, grid, palette,
  cast and sets an episode inherits. Swap this for your own identity.
- `episodes/example/` — a complete, valid ~29-second episode (script, sources,
  plan, and `scenes/render.py`, the reference scene code): the shape a lane
  should imitate.
- `tests/` — the studio package's own suite. The gate (`../gate.py`) runs the
  same validators the CLI does, plus the film QA.

A lane's scene code may be written in any language or stack; it only has to
draw logical 180x320 frames into `build/frames/*.png` or `build/logical.mp4`
from `build/clock.json`. The pipeline does the rest, so a race costs nothing
beyond the racing models' own tokens.
