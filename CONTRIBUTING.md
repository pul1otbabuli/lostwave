# Contributing to lostwave

Thanks for your interest! Bug reports, new presets, music styles and engine guides are all welcome.

## Setup

```bash
git clone https://github.com/pul1otbabuli/lostwave
cd lostwave
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest -q && ruff check .
```

## Ground rules

- **No samples and no third-party recordings in the repo.** Everything is synthesized from code. The `lostwave.sample`
  module works with the user's own files at runtime and never ships audio.
- **Determinism.** The same integer `seed` must give bit-identical output. Use the `rng` passed in or
  `rng_from(seed)`; never use global `np.random` state.
- **Invariants that tests enforce:** 48 kHz internally; no NaN/Inf; peak ≤ −1 dBFS after `normalize`;
  no DC; no clicks at the edges; loops are seamless; `sum(stems) == mix`; loop length is exactly `loop_samples`.
- **Fix the code, not the test.** If a test is genuinely wrong, explain why in the PR.
- **Measure, then listen.** For sound changes, include a number (peak, DC, seam jump, render time) and say what you
  heard. A short before/after clip in the PR (rendered by lostwave) helps reviewers a lot.
- Docstrings in the library are in Russian (the original author's language); English docstrings are fine too.
  Public docs (README, guides) are in English.

## Adding a preset

1. Write a function in `lostwave/presets.py` that takes `seed` plus keyword parameters with defaults and returns a
   float array (`(n,)` or `(n, 2)`), and register it in `REGISTRY`.
2. Finish with `_finish(...)` (DC block, edge fades, normalize).
3. `pytest` runs the generic preset checks automatically; add a test for anything specific.
4. Run `python tools/build_demo.py` to update the demo page if you want it listed there.

## Adding a music style

Add a function to `lostwave/music/compose.py`, register it in `STYLES` and `STYLE_DEFAULTS`. The generic music tests
(stems sum to mix, loop length, reproducibility, notes in scale) will pick it up.

## Pull requests

Keep PRs focused; one feature or fix per PR. CI runs ruff and pytest on Linux, Windows and macOS with Python 3.10–3.13.

By contributing you agree that your code is released under the MIT license and that audio it generates is CC0.
