# Race brief: one short film from one idea

You are directing a vertical short from the idea below. You are working in a
private copy of the task workspace. Nothing you do here is shared with anyone
else, and no one will help you mid-run.

## The idea

$idea

## What to make

Write a complete episode under `episodes/race/`:

- `script.md` — the narration (natural, spoken-aloud prose — see Narration
  voice below), plus the hook, the turn and the payoff. True story only: every
  factual claim needs a line in `sources.md`.
- `sources.md` — one line per claim, with the source (a URL, book or article).
- `plan.yaml` — the shot plan, following the schema and style of
  `episodes/example/plan.yaml`.

Before you write, read `episodes/example/` — script, sources and plan: the
shape and length band your answer must hit — and `series/demo/series.yaml`
(the look, palette, cast and sets you must use).

## Narration voice

The narration is spoken aloud by a voiceover, not read as captions. Write it
the way a person actually talks: full, flowing, conversational sentences with
natural rhythm and transitions. It must sound more natural and fuller than any
on-screen text — never choppy, fragmentary, headline-style, or a list of
keywords. Read the shots' `words` in order: together they must flow as one
continuous spoken story.

## Hard rules

- `series: demo`, `budget_usd: 1.00`.
- Narration length: $seconds seconds at the series' measured pace of 2.7 words
  per second (compute the word count yourself; the harness rejects narration
  more than 15 percent off that length).
- Every shot's `words` is the exact narration for that shot, in order; the
  shots together are the whole narration.
- Every pin and sound cue is anchored to a word that appears in its shot.
- Use only the series' cast and sets, plus ones you define under `cast:` or
  `sets:` in the plan.
- Stay inside `episodes/race/`. Do not edit `studio/`, `series/`, or any other
  episode.

## Validate before you stop

Run this and fix everything it reports:

    uv run studio check episodes/race

The harness runs the same checks (plus the narration length) after your turn.
If something fails, you get another turn with the report.

Your budget is $budget for model calls. The run stops when it is spent.
