# Race brief: one short film from one idea

You are directing a vertical pixel-art short from the idea below. You are
working in a private copy of the task workspace. Nothing you do here is shared
with anyone else, and no one will help you mid-run.

## The idea

$idea

## What to make

Write a complete episode under `episodes/race/` and render it to
`episodes/race/episode.mp4`:

- `script.md` — the narration (natural, spoken-aloud prose — see Narration
  voice below), plus the hook, the turn and the payoff. True story only: every
  factual claim needs a line in `sources.md`.
- `sources.md` — one line per claim, with the source (a URL, book or article).
- `plan.yaml` — the shot plan, following the schema and style of
  `episodes/example/plan.yaml`.
- `scenes/` — your scene code, in any language or stack you like (Python,
  three.js, Lua, whatever you prefer). It reads `build/clock.json` and draws
  every film frame as a 180x320 image, written to `build/frames/*.png` or
  `build/logical.mp4`.
- `episode.mp4` — the finished film, produced by the pipeline below.

Before you write, read `episodes/example/` — script, sources, plan and
`scenes/render.py`: the shape, length band and frame contract your answer must
hit — and `series/demo/series.yaml` (the look contract, palette, cast and sets
you must use). You can run the example's pipeline in a copy to see it work.

## Narration voice

The narration is spoken aloud by a voiceover, not read as captions. Write it
the way a person actually talks: full, flowing, conversational sentences with
natural rhythm and transitions. It must sound more natural and fuller than any
on-screen text — never choppy, fragmentary, headline-style, or a list of
keywords. Read the shots' `words` in order: together they must flow as one
continuous spoken story.

## The pipeline (run these from the workspace root)

    uv run studio check episodes/race
    uv run studio voice episodes/race --mock     # free stand-in voice -> build/voice/voice.wav + words.json
    uv run studio clock episodes/race            # build/clock.json: the only time source
    # run your scene code (any language) -> build/frames/*.png or build/logical.mp4 at 180x320
    uv run studio render episodes/race           # checks grid + frame count, 6x nearest upscale -> build/picture.mp4
    uv run studio finish episodes/race           # burns captions, mixes sound -> episodes/race/episode.mp4
    uv run studio qa episodes/race               # format / motion / audio checks; must pass

## Hard rules

- `series: demo`, `fps: 24`, `budget_usd: 1.00`.
- Voices: declare a `voices:` block in `plan.yaml`. Choose any preset speaker
  (`vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`,
  `sohee`) for the narrator or for any character who speaks; each shot names
  its `speaker:` (default `narrator`).
- Narration length: $seconds seconds at the series' measured pace of 2.7 words
  per second (compute the word count yourself; the harness rejects narration
  more than 15 percent off that length).
- Every shot's `words` is the exact narration for that shot, in order; the
  shots together are the whole narration.
- Every pin and sound cue is anchored to a word that appears in its shot.
- Use only the series' cast and sets, plus ones you define under `cast:` or
  `sets:` in the plan.
- The look is pixel art on a 180x320 logical grid (see `look:` and `lens:` in
  `series/demo/series.yaml`): visible square pixels, no anti-aliasing, dither
  for shading and gradients, any colours, 24 fps with character and pose
  animation on twos (hold each pose for two film frames). Draw at 180x320 and
  let the pipeline upscale — never draw at 1080x1920.
- Give every shot ambient motion: the film QA fails on a frozen stretch of
  0.5 seconds or longer.
- Stay inside `episodes/race/`. Do not edit `studio/`, `series/`, or any other
  episode.

## Validate before you stop

Run this and fix everything it reports:

    uv run studio qa episodes/race

The harness runs `studio check`, the narration length and the film QA after
your turn. If something fails, you get another turn with the report.

Your budget is $budget for model calls. The run stops when it is spent.
