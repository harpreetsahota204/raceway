# The prompt system (and how to tailor it)

A lane's plan doesn't write image prompts — the pipeline assembles them from
named blocks, checks them, and logs them verbatim before anything is sent. You
tailor the prompts by editing blocks, never by editing assembled text.

## The blocks

```
LOOK    the series' style, one paragraph, constant across every frame
        → series/demo/series.yaml  `look:`
LENS    added only for close shots: the background becomes a soft painted layer
        → series/demo/series.yaml  `lens:`
CHAR    one paragraph per character in the frame — who they are, what they wear,
        no style words (style lives in LOOK; mixing them broke the look in testing)
        → the `cast:` maps in series.yaml and the episode's plan.yaml
SET     one sentence per setting
        → `sets:` in series.yaml or plan.yaml
SHOT    framing, pose, action for one keyframe — written per pin in plan.yaml
```

Every keyframe prompt is exactly: `LOOK` + `CHAR` (per character in frame) +
`SET` + `SHOT`, assembled by `world/studio/prompts.py`. A pin can narrow the
shot's cast (`cast: [clockmaker]` on a close-up) so nobody else leaks into the
frame.

## What one assembled prompt looks like

Generated from the demo series and `episodes/example` pin `S1.1` — this is the
real thing, verbatim:

> 2D cartoon character art for cut-out animation, flat cel style. Bold, clean,
> uniform dark outlines (#222023), the same thick weight on every edge, inside
> and outside the figure. Flat matte colour fills with exactly one hard-edged
> darker shadow tone per surface, lit from the upper left: no gradients, no
> soft shading, no texture. Simplified, readable shapes with few folds, and
> clearly separate shapes for head, torso, arms, hands and legs. Plain flat
> white background. No text, no captions, no labels, no border.
>
> Characters:
> - Ivo: A wiry man in his fifties with deep tan skin (#B08968), a white
>   moustache and round steel spectacles. A teal (#1F7A70) work apron over a
>   rolled white shirt, a loupe on a ribbon around his neck.
>
> Setting: A cramped clockmaker's workshop at golden hour: a wall of ticking
> pendulum clocks, one workbench strewn with gears, a window facing west.
>
> Shot: Vertical 1080x1920 frame. Medium shot. Ivo holds a small brass pocket
> watch aloft in one hand, chin high, other hand on the bench. Pendulum clocks
> tick on the wall behind him.

Generate all of them for any episode with:

```bash
uv run studio keyframes episodes/example   # writes build/keyframes/prompts/*.txt
```

## The checker

`studio.prompts.check_prompt` runs on every assembled prompt before anything is
sent. **Errors** stop the stage: style words inside a `CHAR` block, any request
for text, titles or captions, anything on the series' banned list. **Warnings**
suggest a fix: a colour name without its hex code, a character with no approved
sheet. The banned list and palette live in `series/demo/series.yaml`.

## Tailoring checklist

1. Rewrite `look:` and `lens:` for your style. Say what it *is* before what it
   isn't; end with the "no text" line — image models love adding captions.
2. Give every recurring character a `block:` with skin/hair/hex-coloured
   clothing and one or two fixed props. Same order, same words, every time.
3. Extend the `banned:` list with whatever your style keeps producing.
4. Points 1–3 are series-level: change them once, every episode inherits.
5. Regenerate the prompts and read them — `studio keyframes` on the mock
   provider is free — before judging the change.
