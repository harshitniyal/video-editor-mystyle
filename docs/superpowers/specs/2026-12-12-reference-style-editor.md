# Reference-Style Editor: Design Spec

**Date:** 2026-12-12
**Status:** Draft. Decisions below are confirmed by the user; open questions are marked.

## Problem

Paid "AI editor" tools take a reference reel plus your raw footage and return a cut of your footage that edits the way the reference does. We build our own on top of the existing Premiere Pro bridge (`X:\ae-mcp-bridge`, MCP server `pr-bridge`).

## How the paid tools work (our inference, not a confirmed account)

1. **Measure the reference.** Find the cut points, shot lengths, beat grid, zoom punch-ins, speech rate, and captions.
2. **Look at it.** A vision model reads keyframes and judges the look: caption style, framing, b-roll use, color.
3. **Index your footage.** Transcribe it with word timestamps, find silences, find shots.
4. **Plan the edit.** An LLM picks segments and maps the reference's rhythm onto them, producing an edit decision list (EDL).
5. **Build it in the NLE.** The EDL becomes a timeline: an XML import or scripted clip placement, then zoom keyframes and captions.

Our own pieces: Claude Code does steps 2 and 4, so no LLM API bill. Python does steps 1, 3, and 5. `pr-bridge` does the Premiere side.

## Decisions

- **Mode:** reference-first. Any reference reel produces a **style recipe**. "My style" is a recipe built by merging the recipes of several of the user's past reels. Same pipeline, nothing special-cased.
- **Content:** street-style interviews (two people, speech-driven cuts) and b-roll montages (music-driven cuts).
- **Code location:** this repo, Python package `mystyle` with a CLI `mystyle`. Claude Code skills in `.claude/skills/` orchestrate it. The bridge repo is not modified.
- **Runtime:** Python 3.11 venv (the 3.14 default lacks wheels for ctranslate2/numba). ffmpeg 8.1 and yt-dlp are already on PATH. GPU: RTX 4060 8 GB, enough for whisper `large-v3` with `int8_float16`.
- **Premiere output:** the EDL compiles to an FCP7 XML (`xmeml`) sequence with scale keyframes. We import it through `pr_run_jsx` (`app.project.importFiles`). Captions are an SRT added with `sequence.createCaptionTrack`. The tool never edits an existing sequence, so we sidestep Premiere's lack of undo grouping.

## Subsystems (one plan each)

| | Subsystem | In | Out |
|---|---|---|---|
| A | Reference analyzer | reference video or URL | `recipes/<name>/recipe.json` + `frames/*.jpg` |
| B | Footage indexer + edit planner | raw footage + a recipe | `edits/<name>/edl.json` |
| C | Premiere builder | `edl.json` | `.xml` + `.srt`, imported into Premiere |

## Contract 1: `recipe.json` (A → B)

Times are in seconds, from the container timestamps (VFR-safe). Fields marked *Claude* are filled after the CLI run by the `analyze-reference` skill. The CLI leaves them `null`.

```json
{
  "schema": "mystyle.recipe/1",
  "name": "string",
  "source": {"uri": "string", "duration_s": 0.0, "width": 0, "height": 0, "fps": 0.0, "aspect": "9:16"},
  "shots": [{"start": 0.0, "end": 0.0, "keyframe": "frames/shot_000.jpg", "mean_luma": 0.0, "saturation": 0.0}],
  "pacing": {"shot_count": 0, "mean_s": 0.0, "median_s": 0.0, "p10_s": 0.0, "p90_s": 0.0, "cuts_per_min": 0.0},
  "audio": null | {"bpm": 0.0, "beats": [0.0], "cut_on_beat_ratio": 0.0, "lufs": 0.0},
  "zooms": [{"start": 0.0, "end": 0.0, "scale_from": 1.0, "scale_to": 1.0}],
  "speech": null | {"words": [{"w": "", "start": 0.0, "end": 0.0}], "words_per_min": 0.0},
  "captions": null | {"style": "Claude", "words_per_card": 0, "position": "Claude"},
  "look": null | {"notes": "Claude"},
  "notes": null | "Claude"
}
```

## Contract 2: `edl.json` (B → C)

```json
{
  "schema": "mystyle.edl/1",
  "sequence": {"name": "string", "width": 1080, "height": 1920, "fps": 30},
  "clips": [{"track": "V1", "media": "abs path", "src_in": 0.0, "src_out": 0.0, "at": 0.0,
             "zoom": null | {"from": 1.0, "to": 1.2, "ease": "linear"}}],
  "audio": [{"track": "A2", "media": "abs path", "src_in": 0.0, "at": 0.0, "gain_db": 0.0}],
  "captions": [{"start": 0.0, "end": 0.0, "text": "string"}]
}
```

## Open questions (resolve in plan B)

- **Interviewer vs. interviewee.** Is there one mic or two? With two mics, per-channel energy separates the speakers and no diarization model is needed. With one, we need pyannote, which requires a HuggingFace token.
- **Caption look.** Premiere caption-track styling, or a MOGRT the user already owns?
