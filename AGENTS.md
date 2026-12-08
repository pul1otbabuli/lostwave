# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, Copilot…) working **on** this repository.
If you only want to **use** lostwave to make sounds, read [`llms.txt`](llms.txt) or
[`integrations/claude-skill/SKILL.md`](integrations/claude-skill/SKILL.md) instead.

## What this is

`lostwave` is a procedural audio library for horror/atmospheric games: one-shot SFX presets and generative music
with stems and seamless loops. Pure Python, only `numpy` and `scipy` at runtime. Everything is synthesized; the
project ships **no samples** and must never download or bundle third-party audio.

## Setup and checks

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"     # Windows: .venv\Scripts\pip
.venv/bin/ruff check .                                         # lint (line length 120)
.venv/bin/python -m pytest -q                                  # ~2 min, all must pass
python tools/bench.py                                          # render speed, 16-bar song per style
python tools/build_demo.py --quick --out /tmp/demo             # demo page smoke build
```

CI runs ruff + pytest on Linux/macOS/Windows × Python 3.10–3.13 (`.github/workflows/ci.yml`).

## Layout

| Path | What |
|---|---|
| `lostwave/core.py` | `SR = 48000`, `Canvas`, `mix`, `pan`, `normalize`, `loopable`, `periodic` |
| `lostwave/osc.py`, `env.py`, `fx.py` | oscillators (PolyBLEP, modal, noise), envelopes/LFO/drift, filters/reverb/saturation/`tape` |
| `lostwave/presets.py`, `presets_analog.py` | SFX presets, registered with `@register` into `REGISTRY` |
| `lostwave/music/` | `theory`, `instruments`, `sequencer` (`Song`, `Track`, `Note`), `compose` (styles), `smf` (MIDI) |
| `lostwave/loudness.py` | BS.1770 LUFS, true peak, limiter |
| `lostwave/sound.py` | `Sound`: ndarray subclass returned by `make()` / `Song.render()` |
| `lostwave/voice.py`, `presets_voice.py` | formant voice: made-up languages, `speak`/`babble`/`sing`; `speech`, `murmur`, `humming` |
| `lostwave/pack.py`, `__main__.py` | engine packs (`ue5`/`godot`/`unity`) and the CLI |
| `tools/` | demo page, video, GIF, docs images, benchmark (dev-only, not shipped) |
| `docs/studio/` | browser studio (Pyodide): hand-written `index.html`/`studio.js`/`worker.js`; `lostwave.zip` and `presets.json` come from `tools/build_studio.py` (also run by `build_demo.py`). New preset string params need choices in `CHOICES` there |
| `integrations/` | Godot/Unity runtime scripts, Claude skill |

## Invariants (tests enforce them; do not weaken the tests)

- Synthesis is always at 48 kHz. Other rates only at file write (`write_wav(sr=...)`).
- **Same seed → bitwise-identical output**, on every run and thread count. Any randomness comes from an explicit
  `numpy.random.Generator` derived from the seed; never use global `np.random` or time.
- One-shots start and end at silence; loops (`drone`, `ambience`, songs) have no seam; no DC offset.
- `Song.render()`: `sum(stems) == mix` exactly, and with `loop=True` the length is exactly `loop_samples`.
  Any master processing (peak gain, LUFS, limiter) must be one gain envelope applied identically to every stem.
- Peak ≤ −1 dBFS by default; with `lufs=` the true peak stays ≤ −1 dBTP.
- Public API changes need a note in `CHANGELOG.md` (`[Unreleased]`). Keep old names working when renaming.

## Conventions

- Docstrings and comments are in Russian (existing style); README/docs pages are English with a Russian README.
- Validate parameters and raise `ValueError` with a helpful message; presets take `seed` first.
- New preset: decorate with `@register`, add a one-line description in `tools/build_demo.py` (`EN_SFX`), add it to
  the feature lists in `README.md` and `README.ru.md` (a test checks the names), and add a targeted test.
- Fix the code, not the tests. If a test is genuinely wrong, say so explicitly in the commit/PR.
- Speed work must keep outputs identical or document the (inaudible) numeric change; measure with `tools/bench.py`.

## Sound quality: what humans actually said

Metrics do not prove a sound is good. The maintainer's listening verdicts so far:

- Good: `footstep`, `drone`, the voice engine (`voice.py`: speech, murmur, singing). Improved after rework: `impact`,
  `stinger`, `music_box_lullaby`.
- `rope` is rope straining over a wooden block (`material=metal`: a steel cable over a metal block).
  **Do not describe it as a door creak** — as a door it was judged bad and was renamed from `creak`.
- Lessons: a sawtooth through vowel-like formants reads as a human voice/scream (wanted in `voice.py`, a bug elsewhere); a low stick-slip rate through low
  modes reads as flatulence; "game-like" impacts (sine pitch-drop boom) were rejected in favour of modal bodies.
- Voice lessons: frication must rise over about 50 ms or "s" is heard as "ts"; keep the consonant noise within
  the voice's band (do not leave it brighter than the formant cascade); sung phrases release with a fade and never
  stop dead; no audible inhale hiss.
- When metrics can't find what the ear hears, render the same take with one component muted per file and ask
  which file fixes it.

When you change how something sounds, say which files the maintainer should listen to; do not claim it is better.

## Do not

- Commit WAV/MP3 renders, `out/`, `dist/`, caches, `.env`, keys or tokens. `launch/` is local-only (gitignored).
- Add runtime dependencies beyond numpy/scipy (optional extras are fine: `[play]`, `[demo]`, `[dev]`).
- Use serif fonts anywhere in the demo/docs (tests check for sans-serif only).
- Publish anything (push, tags, releases, PyPI, posts) without the maintainer's explicit approval.
