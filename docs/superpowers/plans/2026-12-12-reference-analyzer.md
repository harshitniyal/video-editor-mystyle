# Reference Analyzer (Subsystem A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `mystyle analyze-ref <video-or-url> --name <name>` writes `recipes/<name>/recipe.json` and one keyframe per shot. A Claude Code skill then looks at the frames and fills in the qualitative fields.

**Architecture:** A Python package `mystyle` with one module per measurement: cuts, audio, zoom, speech, frames. `recipe.py` assembles their outputs into the pydantic `Recipe` model (Contract 1 in the spec). A typer CLI wraps it. Tests run against short clips that ffmpeg generates with known ground truth, so every assertion has an exact expected value.

**Tech Stack:** Python 3.11 venv, pydantic 2, typer, scenedetect[opencv], librosa, soundfile, faster-whisper, pytest. The CLI shells out to ffmpeg/ffprobe 8.1 and yt-dlp, which are already on PATH.

**Spec:** `docs/superpowers/specs/2026-12-12-reference-style-editor.md`

## Global Constraints

- Interpreter: `py -V:Astral/CPython3.11.15 -m venv .venv`. Never 3.14 (no ctranslate2/numba wheels).
- Every time comes from container timestamps, in seconds (float). Never compute `frame_index / fps`.
- Cut and beat assertions in tests tolerate ±1 frame at 30 fps (`abs=0.034`).
- Whisper: `large-v3` on `cuda` with `compute_type="int8_float16"` (fits the RTX 4060's 8 GB). Fall back to `cpu`/`int8` if CUDA fails to load. Tests use `tiny` on cpu.
- `recipe.json` must validate as `schema: "mystyle.recipe/1"`, field names exactly as in the spec. Claude-filled fields (`captions`, `look`, `notes`) stay `null` from the CLI.
- Subprocess calls pass args as lists (no shell strings), so paths with spaces or unicode work.
- Run tests with `.venv\Scripts\python -m pytest`. Tests marked `slow` (whisper) are skipped unless run with `-m slow`.

## Review Focus

1. **Instagram/TikTok URL needs login.** yt-dlp fails. Expect a `FetchError` whose message tells the user to retry with `--cookies-from-browser chrome`, not a raw traceback. Test in Task 2.
2. **Reference with no audio stream** (silent montage export). Expect `audio` and `speech` to be `null` and the recipe still written. Test in Task 8.
3. **Single-shot reference** (no cuts). Expect one shot, `cuts_per_min == 0`, and no divide-by-zero. Test in Task 3.
4. **VFR phone footage.** Cut times must stay correct when frames are dropped. Test in Task 3.
5. **Path with spaces and unicode** (`clip ü test.mp4`). Expect the full pipeline to work. Test in Task 8.

---

### Task 1: Scaffold, schema, fixtures, `doctor`

**Files:**
- Create: `pyproject.toml`, `.gitignore` (`.venv/`, `recipes/*/frames/`, `.cache/`)
- Create: `src/mystyle/__init__.py`, `src/mystyle/schema.py`, `src/mystyle/cli.py`
- Create: `tests/conftest.py`, `tests/fixtures.py`, `tests/test_schema.py`, `tests/test_cli.py`

**Interfaces:**
- Produces, in `schema.py`: pydantic models `Source`, `Shot`, `Pacing`, `Audio`, `Zoom`, `Word`, `Speech`, `Captions`, `Look`, `Recipe`, field-for-field from spec Contract 1. `Recipe.schema_` is aliased to `"schema"` with default `"mystyle.recipe/1"`.
- Produces, in `tests/fixtures.py`: `make_fixtures(dir: Path) -> dict[str, Path]` with these keys:
  - `cuts`: 5.0 s, 320x568 @30, solid colors red/green/blue/white switching at 1.0/2.5/4.0. Audio is a 1 kHz click every 0.5 s: `aevalsrc='if(lt(mod(t,0.5),0.01),sin(2*PI*1000*t),0)'`.
  - `single`: 3.0 s of solid gray, no audio.
  - `zoom`: 4.0 s. A looped still of `testsrc2` frame 0 through `zoompan=z='if(lt(on,30),1,min(1.5,1+0.5*(on-30)/60))':d=1:s=320x568:fps=30`, i.e. static, then 1.0→1.5 over 1.0–3.0 s, then hold. No audio.
  - `vfr`: `cuts` with frames 10–19 dropped via `select='not(between(n,10,19))'` and `-fps_mode vfr`.
  - `speech`: a WAV from PowerShell `System.Speech.Synthesis.SpeechSynthesizer` saying "hello world this is a test".
- Produces, in `conftest.py`: a session fixture `media` returning that dict, built once in `tmp_path_factory`.
- Produces, in `cli.py`: a typer `app` with command `doctor`, which prints one `name: ok|MISSING` line each for ffmpeg, ffprobe, yt-dlp, and cuda, and exits 1 if ffmpeg or ffprobe is missing.

- [ ] **Step 1:** Create `.venv` with the interpreter from Global Constraints. `pip install -e .[dev]` (dev extra = pytest).
- [ ] **Step 2: Failing tests.** `test_recipe_roundtrip`: build a minimal `Recipe`, dump it `by_alias`, and assert `d["schema"] == "mystyle.recipe/1"` and `d["captions"] is None`. `test_fixtures_built`: every key in `media` exists, and `ffprobe` duration of `media["cuts"]` ≈ 5.0. `test_doctor_ok`: `CliRunner().invoke(app, ["doctor"])` has exit 0 and `"ffmpeg: ok"` in its output.
- [ ] **Step 3:** Run `.venv\Scripts\python -m pytest -q`. Expected: FAIL (import errors).
- [ ] **Step 4:** Implement the schema, fixtures, and `doctor`.
- [ ] **Step 5:** Run `.venv\Scripts\python -m pytest -q`. Expected: PASS.
- [ ] **Step 6:** Commit: `git add -A && git commit -m "feat: scaffold mystyle package, recipe schema, test fixtures"`

### Task 2: Media probe and URL fetch

**Files:** Create `src/mystyle/media.py`, `tests/test_media.py`

**Interfaces:**
- Produces:
  - `probe(path: Path) -> Source`: ffprobe JSON. `fps` comes from `avg_frame_rate`. `aspect` is the reduced w:h snapped to the nearest of `9:16, 4:5, 1:1, 16:9`.
  - `has_audio(path: Path) -> bool`
  - `extract_audio(path: Path, out: Path, sr: int = 22050) -> Path`: mono WAV.
  - `fetch(uri: str, cache: Path) -> Path`: returns local files unchanged. URLs go through `yt-dlp -f "bv*+ba/b" --merge-output-format mp4 -o <cache>/%(id)s.%(ext)s`.
  - `class FetchError(RuntimeError)`

- [ ] **Step 1: Failing tests.**
  - `test_probe_cuts`: width 320, height 568, fps 30.0, duration ≈ 5.0, aspect `"9:16"`.
  - `test_has_audio`: True for `cuts`, False for `single`.
  - `test_fetch_local_passthrough`: `fetch(str(p), tmp) == p`.
  - `test_fetch_login_error`: monkeypatch `subprocess.run` to return returncode 1 with stderr `"login required"`. Assert `FetchError` is raised and `"--cookies-from-browser"` is in `str(err)`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_media.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest tests/test_media.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: media probe, audio extract, url fetch`

### Task 3: Cut detection and pacing

**Files:** Create `src/mystyle/cuts.py`, `tests/test_cuts.py`

**Interfaces:**
- Consumes: `probe` (Task 2).
- Produces:
  - `detect_cuts(path: Path, threshold: float = 27.0) -> list[float]`: PySceneDetect `ContentDetector`. Each cut time is `FrameTimecode.get_seconds()` of the first frame of the new scene. Open the video with the PyAV backend (`open_video(path, backend="pyav")`) so the times come from timestamps.
  - `shots_from_cuts(cuts: list[float], duration: float) -> list[tuple[float, float]]`
  - `pacing(shots: list[tuple[float, float]]) -> Pacing`: percentiles via `statistics.quantiles(n=10)`, or the single value when there is only one shot. `cuts_per_min = (len(shots) - 1) / (duration / 60)`.

- [ ] **Step 1: Failing tests.**
  - `test_cuts_exact`: `detect_cuts(media["cuts"]) == approx([1.0, 2.5, 4.0], abs=0.034)`.
  - `test_cuts_vfr`: same expectation on `media["vfr"]`.
  - `test_single_shot`: `detect_cuts(media["single"]) == []`, and `pacing(shots_from_cuts([], 3.0))` has `shot_count == 1`, `mean_s == 3.0`, `cuts_per_min == 0.0`.
  - `test_pacing_values`: for shots `[(0,1),(1,2.5),(2.5,4),(4,5)]`: `mean_s == 1.25`, `median_s == 1.25`, `cuts_per_min == 36.0`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_cuts.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest tests/test_cuts.py -q`. Expected: PASS. If the VFR test fails, the backend is computing frame/fps. Fix the backend; do not loosen the tolerance.
- [ ] **Step 5:** Commit: `feat: cut detection and pacing stats`

### Task 4: Beats, loudness, cut-on-beat

**Files:** Create `src/mystyle/audio.py`, `tests/test_audio.py`

**Interfaces:**
- Consumes: `extract_audio` (Task 2).
- Produces:
  - `beats(wav: Path) -> tuple[float, list[float]]`: `librosa.beat.beat_track(units="time")`.
  - `lufs(path: Path) -> float`: ffmpeg `ebur128` filter; parse the summary `I:` value.
  - `cut_on_beat_ratio(cuts: list[float], beats: list[float], tol: float = 0.08) -> float`: the fraction of cuts within `tol` s of any beat; 0.0 when there are no cuts.

- [ ] **Step 1: Failing tests.**
  - `test_bpm_click`: bpm == approx(120, abs=2), and consecutive beat gaps == approx(0.5, abs=0.034).
  - `test_cut_on_beat`: `cut_on_beat_ratio([1.0, 2.5, 4.0], [0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4]) == 1.0`. `cut_on_beat_ratio([1.2], [1.0]) == 0.0`. `cut_on_beat_ratio([], [1.0]) == 0.0`.
  - `test_lufs_finite`: `lufs(media["cuts"])` is a finite float below 0.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_audio.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest tests/test_audio.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: beat grid, loudness, cut-on-beat ratio`

### Task 5: Zoom / punch-in detection

**Files:** Create `src/mystyle/zoom.py`, `tests/test_zoom.py`

**Interfaces:**
- Produces: `detect_zooms(path: Path, shots: list[tuple[float, float]], step: float = 0.1) -> list[Zoom]`

Algorithm (the tests do not pin it down, so it is fixed here):
1. Within each shot, sample frames every `step` s with cv2 `CAP_PROP_POS_MSEC` seeks, as grayscale.
2. For each consecutive pair: ORB (1000 features), BFMatcher with Hamming and crossCheck, then `cv2.estimateAffinePartial2D` with RANSAC. Scale is `sqrt(M[0,0]² + M[1,0]²)`. If there are fewer than 20 matches, use scale 1.0.
3. A step counts as "zooming" if `abs(log(scale)) > 0.004`. Merge runs of zooming steps that last at least 0.3 s into one `Zoom`. `scale_from` is 1.0. `scale_to` is the product of the step scales across the run (a value below 1 means zoom out).
4. Separately, a hard punch-in is a cut whose two sides match with scale above 1.08 and no content change. Emit it as a `Zoom` with `start == end` at the cut.

- [ ] **Step 1: Failing tests.**
  - `test_zoom_ramp`: `detect_zooms(media["zoom"], [(0, 4.0)])` returns exactly 1 zoom with `start ≈ 1.0`, `end ≈ 3.0` (abs=0.2), and `scale_to ≈ 1.5` (abs=0.08).
  - `test_no_zoom_static`: `detect_zooms(media["single"], [(0, 3.0)]) == []`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_zoom.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest tests/test_zoom.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: zoom and punch-in detection`

### Task 6: Word-level transcription

**Files:** Create `src/mystyle/speech.py`, `tests/test_speech.py`

**Interfaces:**
- Produces:
  - `transcribe(wav: Path, model: str = "large-v3", device: str = "auto") -> list[Word]`: faster-whisper with `word_timestamps=True` and `vad_filter=True`. For `"auto"`, try cuda/`int8_float16` and catch any load error, falling back to cpu/`int8`. The loaded model is cached in a module dict keyed by `(model, device)`.
  - `words_per_min(words: list[Word], duration: float) -> float`
  - Shared later by plan B for footage transcription.

- [ ] **Step 1: Failing tests.**
  - `test_wpm`: 30 words over 12.0 s → `150.0`; an empty list → `0.0`.
  - `@pytest.mark.slow test_transcribe_tts`: `transcribe(media["speech"], model="tiny", device="cpu")` lowercased and joined contains `"hello"` and `"test"`, and every `w.end >= w.start`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_speech.py -q -m "slow or not slow"`. Expected: FAIL.
- [ ] **Step 3:** Implement. Register the `slow` marker in `pyproject.toml` with `addopts = "-m 'not slow'"`.
- [ ] **Step 4:** Run the same command. Expected: PASS. The first run downloads the `tiny` model.
- [ ] **Step 5:** Commit: `feat: word-level transcription with cuda fallback`

### Task 7: Keyframes and color stats

**Files:** Create `src/mystyle/frames.py`, `tests/test_frames.py`

**Interfaces:**
- Produces: `export_keyframes(path: Path, shots: list[tuple[float, float]], out_dir: Path) -> list[Shot]`. For each shot, it grabs the frame at the shot's midpoint and writes `out_dir/shot_{i:03d}.jpg`, at most 720 px tall. It fills `Shot.keyframe` as a path relative to the recipe dir (`frames/shot_000.jpg`). `mean_luma` is the HSV V mean / 255 and `saturation` is the HSV S mean / 255, both in 0–1.

- [ ] **Step 1: Failing test.** `test_keyframes_cuts`: on the 4 shots of `media["cuts"]`, 4 jpgs exist. Shot 0 (red) has `saturation > 0.9`. Shot 3 (white) has `saturation < 0.05` and `mean_luma > 0.95`. `shots[0].keyframe == "frames/shot_000.jpg"`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_frames.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest tests/test_frames.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: per-shot keyframes and color stats`

### Task 8: `analyze-ref` command

**Files:** Create `src/mystyle/recipe.py`, `tests/test_recipe.py`. Modify `src/mystyle/cli.py`.

**Interfaces:**
- Consumes: everything from Tasks 2–7.
- Produces:
  - `analyze_reference(uri: str, name: str, root: Path = Path("recipes"), whisper_model: str = "large-v3") -> Path`: returns the path of `recipe.json`. If `has_audio` is False, `audio` and `speech` are `None`. `speech` is also `None` when transcription returns no words, which means music only.
  - CLI: `mystyle analyze-ref URI --name NAME [--whisper-model M]` prints the recipe path, then a one-line summary like `12 shots · 1.8 s mean · 33.0 cuts/min · 118 bpm · 2 zooms`.

- [ ] **Step 1: Failing tests.** Monkeypatch `speech.transcribe` to return `[]` so the test stays fast.
  - `test_analyze_cuts`: `Recipe.model_validate_json` on the output passes, `pacing.shot_count == 4`, `audio.cut_on_beat_ratio == 1.0`, and the 4 keyframes exist.
  - `test_analyze_no_audio`: on `media["zoom"]`, `audio is None`, `speech is None`, `len(zooms) == 1`.
  - `test_analyze_unicode_path`: copy `cuts` to `tmp/"clip ü test.mp4"`. Running the CLI through `CliRunner` exits 0 and `"4 shots"` is in its output.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_recipe.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Commit: `feat: analyze-ref command assembling recipe.json`

### Task 9: "My style" merge and the Claude skill

**Files:** Modify `src/mystyle/recipe.py` and `cli.py`. Create `tests/test_merge.py` and `.claude/skills/analyze-reference/SKILL.md`.

**Interfaces:**
- Produces:
  - `merge_recipes(paths: list[Path], name: str, root: Path = Path("recipes")) -> Path`. Pacing fields are the median across inputs. `audio.bpm` is the median of the non-null values. `cut_on_beat_ratio` is the mean. `zooms` becomes `[]`; zoom frequency is kept instead in `notes` as `"zooms_per_min: X"`. `shots`, `speech`, and `source.uri` are dropped (`source.uri = "merged:" + ",".join(names)`).
  - CLI: `mystyle merge-recipes R1 R2 ... --name mine`.
  - The skill, used when the user gives a reference reel or says "analyze this edit":
    1. Run `analyze-ref`.
    2. Read 6–10 keyframes spread across the reel with the Read tool.
    3. Write `captions` (style, words_per_card, position), `look.notes`, and `notes` (b-roll usage, transitions, framing, hook in the first 2 s) into `recipe.json`.
    4. Report the one-line summary plus three bullets on what defines the style.

- [ ] **Step 1: Failing test.** `test_merge_median`: three recipes with `median_s` 1.0, 2.0, 9.0 merge to `median_s == 2.0`, and the output validates as `Recipe`.
- [ ] **Step 2:** Run `.venv\Scripts\python -m pytest tests/test_merge.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement and write the skill file.
- [ ] **Step 4:** Run `.venv\Scripts\python -m pytest -q`. Expected: PASS. Then run a manual smoke test on one real reel: `.venv\Scripts\mystyle analyze-ref <a real reel URL> --name smoke`. Expected: `recipe.json` is written, and the summary looks plausible against watching the reel.
- [ ] **Step 5:** Commit: `feat: merge recipes into personal style; analyze-reference skill`

---

## Next plans (not in scope here)

- **Plan B, footage indexer + planner:** transcribe the interview footage, detect silences (`silencedetect`), separate the speakers (resolve the open question on mic count first), and have Claude write `edl.json` matched to the recipe's pacing.
- **Plan C, Premiere builder:** `edl.json` → xmeml with Basic Motion scale keyframes + SRT. Import through `pr_run_jsx`, then verify with `pr_sequence_info` / `pr_preview_frame`.
