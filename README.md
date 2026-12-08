<p align="center"><img src="https://raw.githubusercontent.com/pul1otbabuli/lostwave/main/docs/social-preview.png" alt="lostwave: procedural horror and atmospheric game audio in pure Python" width="760"></p>

# lostwave

[![CI](https://github.com/pul1otbabuli/lostwave/actions/workflows/ci.yml/badge.svg)](https://github.com/pul1otbabuli/lostwave/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lostwave?label=PyPI)](https://pypi.org/project/lostwave/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/pul1otbabuli/lostwave/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/pul1otbabuli/lostwave/blob/main/LICENSE)
[![Generated audio: CC0](https://img.shields.io/badge/generated%20audio-CC0-lightgrey)](#license)

**Procedural horror and atmospheric game audio in pure Python.** One-shot SFX (creaks, footsteps, impacts, stingers,
drones, whispers…) and generative music with **stems** and **sample-accurate seamless loops**, reproducible from a
seed. Only numpy and scipy; no samples, no neural networks. Output is 48 kHz WAV, ready for UE5, Godot or Unity.

**[▶ Listen to the demo page](https://pul1otbabuli.github.io/lostwave/)**: every preset × 3 seeds, every music style with
stem toggles, spectrograms. · [30-second video](https://github.com/pul1otbabuli/lostwave/blob/main/docs/demo/lostwave-30s.mp4) · [Русская версия](https://github.com/pul1otbabuli/lostwave/blob/main/README.ru.md)

```bash
pip install lostwave
lostwave song dark_ambient --seed 1 --stems -o out/ambient     # mix.wav + stems/*.wav + song.json
lostwave render creak --seed 3 --set material=metal -o out/creak.wav
lostwave pack --engine ue5 --out LostwavePack                   # everything, laid out for the engine
```

```python
import lostwave as lw

x = lw.make("creak", seed=3, material="metal")       # one-shot SFX (numpy array)
lw.write_wav("out/creak.wav", x)

song = lw.compose("music_box_lullaby", seed=7)       # generative music
mix, stems = song.render()                           # seamless loop; sum(stems) == mix
song.export("out/lullaby")                           # mix.wav, stems/*.wav, song.json
```

> Until the first PyPI release is out, install from GitHub:
> `pip install git+https://github.com/pul1otbabuli/lostwave`

## Why

Sound that people (and AI agents) write in code tends to be the same: one `sin`, an `exp(-t)` envelope, maybe an echo.
It sounds like a beeping xylophone. Real sound has almost no pure tones; everything moves, is layered and sits in a
space. lostwave is built around exactly that:

| What typical code-generated sound lacks | What lostwave does |
|---|---|
| Noise and friction | noise in every layer, stick-slip creaks, grainy footsteps, bow and breath noise |
| Movement | pitch drops, swept filters, slow `drift` on every parameter, delayed vibrato |
| Layers | body + texture + transient + space in every preset and instrument |
| Material physics | modal synthesis: music-box comb (1 : 6.27 : 17.55), inharmonic piano strings, plates |
| Variation | every `seed` gives a different take with the same character |
| Space | convolution reverb (synthetic IR, or your own recorded IR) |
| Musical logic | motif → development → A A′ B cadence phrases, voice leading, dark Markov progressions |
| Technical hygiene | no DC, no clicks at the edges, loops without a seam or a level dip, peak ≤ −1 dBFS |

## Showcase

GitHub can't play audio in a README, so **click a name to open its player on the
[demo page](https://pul1otbabuli.github.io/lostwave/)**. Picked by metrics (spectral movement, seed-to-seed
difference, no defects); **the final verdict was left to human ears**, and the author of the code never "heard"
anything.

| | Try | Why |
|---|---|---|
| 🎵 | [▶ `music_box_lullaby`](https://pul1otbabuli.github.io/lostwave/#music_box_lullaby) | real comb-tine modes; the box slowly drifts out of tune as the lullaby plays |
| 🎵 | [▶ `industrial_pulse`](https://pul1otbabuli.github.io/lostwave/#industrial_pulse) | euclidean metal percussion, pulsing bass, six stems for vertical layering |
| 🔊 | [▶ `stinger`](https://pul1otbabuli.github.io/lostwave/#stinger) | jump scare: riser → hit → screeching dissonant cluster |
| 🔊 | [▶ `creak`](https://pul1otbabuli.github.io/lostwave/#creak) (`material=metal`) | stick-slip friction model, every seed a different door |
| 🔊 | [▶ `impact`](https://pul1otbabuli.github.io/lostwave/#impact) (`metal=0.4`) | pitch-drop body + slap + modal ring |
| 🔊 | [▶ `footstep`](https://pul1otbabuli.github.io/lostwave/#footstep) | concrete / wood / metal / gravel, made for random containers |
| 🔊 | [▶ `drone`](https://pul1otbabuli.github.io/lostwave/#drone) | dark seamless loop with slow dissonance |

## Features

- **14 SFX presets**: `ambience`, `bell`, `breath`, `creak`, `drip`, `drone`, `fluorescent`, `footstep`,
  `heartbeat`, `impact`, `scrape`, `static`, `stinger`, `whisper`. `lostwave list` shows every parameter.
- **5 music styles**: `dark_ambient`, `music_box_lullaby` (3/4), `industrial_pulse`, `tension_chase`,
  `piano_lament`. All take `seed`, `bars`, `bpm`, `key`, `scale`.
- **Stems that sum exactly to the mix** (shared reverb send, linear master), ready for vertical layering.
- **Seamless loops** exactly `loop_samples` long: note and reverb tails wrap around to the start.
- **Engine packs**: `lostwave pack --engine ue5|godot|unity` writes an engine-style folder tree plus `manifest.json`;
  every song gets a `song.json` (bpm, meter, loop length, stems) for Quartz / MetaSounds / scripts.
- **Building blocks** for your own sounds: PolyBLEP oscillators, modal resonators, envelopes and drift, swept
  biquads, saturation, convolution reverb, `Canvas` for laying sounds out in time.
- **Music toolkit**: scales and modes, chords, voice leading, euclidean rhythms, 9 tonal instruments and 10 drums,
  a `Song`/`Track` sequencer with humanize and swing.
- **Your own recordings** (optional): `lostwave.sample` layers a recording under synthesis, makes granular variants
  and convolves with a real IR. lostwave never downloads anything.
- **Deterministic**: the same integer seed gives bit-identical audio on every run.

## Engine integration

| Engine | Guide | Script |
|---|---|---|
| Unreal Engine 5 | [docs/ue5.md](https://github.com/pul1otbabuli/lostwave/blob/main/docs/ue5.md): import, looping, Sound Cue (Random + Modulator), MetaSounds stems, Quartz | — |
| Godot 4.3+ | [docs/godot.md](https://github.com/pul1otbabuli/lostwave/blob/main/docs/godot.md) | [lostwave_song.gd](https://github.com/pul1otbabuli/lostwave/blob/main/integrations/godot/lostwave_song.gd) |
| Unity | [docs/unity.md](https://github.com/pul1otbabuli/lostwave/blob/main/docs/unity.md) | [LostwaveSong.cs](https://github.com/pul1otbabuli/lostwave/blob/main/integrations/unity/LostwaveSong.cs) |

The Godot and Unity scripts read `song.json` and start all stems on the same sample. **They have not been tested
in the engines yet**; fixes from people who run them are very welcome.

## Music

```bash
lostwave styles
lostwave song dark_ambient -o out/ambient --seed 3 --bars 16 --key A --scale phrygian --stems
lostwave song piano_lament -o out/lament --bpm 66 --no-loop        # with a natural tail instead of a loop
lostwave song music_box_lullaby -o out/box --set decay=1.0 --set wrong=0.1
```

| Style | Default meter, tempo, key | What you hear |
|---|---|---|
| `dark_ambient` | 4/4, 56 bpm, 16 bars, C# phrygian | voice-led pads, sub, choir swells, sparse felt piano, distant metal |
| `music_box_lullaby` | **3/4**, 84 bpm, 16 bars, E harmonic minor | music-box melody A A′ B cadence over bass-chord-chord, quiet strings; the box drifts out of tune |
| `industrial_pulse` | 4/4, 104 bpm, 8 bars, E phrygian | euclidean kick/metal/hats, backbeat, pulsing bass, overdriven stabs, riser |
| `tension_chase` | 4/4, 140 bpm, 8 bars, D harmonic minor | sixteenth ostinato, euclidean toms, eighth-note bass, string motif, cluster hits |
| `piano_lament` | 4/4, 60 bpm, 16 bars, F minor | felt piano melody over broken chords, strings and cello in the second half |

Write a song by hand:

```python
from lostwave.music import Song, euclid

song = Song(bpm=72, bars=4, beats_per_bar=4, seed=7, key="D", scale="phrygian")
pad = song.track("pad", "pad", gain_db=-4, reverb_send=0.5)
box = song.track("box", "music_box", pan=0.2, humanize=0.3)
for bar, deg in enumerate([0, 1, 5, 0]):
    for p in song.scale.chord(deg, "sus2", 3):
        pad.add(bar * 4, 4, p, vel=0.6)                    # time and duration in beats
    for i, hit in enumerate(euclid(5, 8, bar)):
        if hit:
            box.add(bar * 4 + i / 2, 0.5, song.scale.note(deg + 4, 5))
song.export("out/by_hand")
```

![industrial_pulse: spectrogram and onsets on the beat grid](https://raw.githubusercontent.com/pul1otbabuli/lostwave/main/docs/style_industrial_pulse.png)

## SFX

```bash
lostwave list                                           # presets and parameters
lostwave variants footstep -o out/steps -n 8 --set surface=wood
lostwave render drone -o out/drone.wav --set dur=20     # seamless loop
lostwave render creak -o out/creak.wav --sr 44100 --bits 16
```

```python
x = lw.make("heartbeat", seed=5, bpm=70, muffled=0.7)
lw.render_variants("footstep", "out/steps", n=8, surface="gravel")
```

![Spectrograms of all presets](https://raw.githubusercontent.com/pul1otbabuli/lostwave/main/docs/presets.png)

Building your own sound from the blocks: [examples/custom_sound.py](https://github.com/pul1otbabuli/lostwave/blob/main/examples/custom_sound.py). Layering your own
recording: [examples/with_sample.py](https://github.com/pul1otbabuli/lostwave/blob/main/examples/with_sample.py).

## How it's made

- **No neural networks and no samples.** Every sound is computed from oscillators, noise, filters, resonators and
  envelopes in numpy/scipy. The repository contains no recordings, and the output contains no third-party audio.
  (If you mix in your own recordings with `lostwave.sample`, those parts keep their own license.)
- **The code was written with the help of an LLM** (Claude) and is checked by an automated test suite of 340+ tests
  that measure things instead of trusting them: DC offset, clicks at the edges, loop-seam jumps, peak level, filter
  stability, seed reproducibility, notes staying in the scale, stems summing to the mix, exact loop length.
- **Listening is a human job.** Tests prove the audio is technically clean; whether it is *good* is decided by ears.
  The [honest assessment](#honest-assessment) below says what works and what does not.

## Comparison

lostwave is not a replacement for any of these; it covers a different niche (dark/atmospheric game audio, SFX **and**
music, engine-ready stems and loops).

| | lostwave | [sfxr](https://www.drpetter.se/project_sfxr.html) / [jsfxr](https://sfxr.me/) | [pyfxr](https://github.com/lordmauve/pyfxr) | [isobar](https://github.com/ideoforms/isobar) | [code-music](https://pypi.org/project/code-music/) |
|---|---|---|---|---|---|
| What it is | Python library + CLI | GUI app / web app | Python (Cython) sfxr port | Python algorithmic composition | Python code-generated music |
| SFX | 14 horror/ambient presets + building blocks | retro 8-bit presets with sliders | sfxr presets, tones, Karplus-Strong | — | — |
| Music | 5 generative styles, renders audio | — | — | patterns → MIDI/OSC (needs a synth) | genre templates, renders audio |
| Stems + seamless loops for engines | ✅ sample-accurate, `song.json` | — | — | — | — |
| Sound character | realistic-ish, dark, layered | chiptune | chiptune | whatever synth you drive | broad genres |
| Best when you need | horror/atmospheric assets in a pipeline | quick retro SFX by ear | retro SFX from code in pygame | live coding, MIDI hardware | full tracks in many genres |

If you want instant retro blips with a GUI, use jsfxr. If you want to drive synths or DAWs with patterns, use isobar.

## Honest assessment

This assessment comes from how the models are built, from spectra and from metrics; it is not a listening test.

**Likely convincing:** `music_box` (real tine modes and beating; the drift fits the genre), `dark_ambient` /
`drone` / `ambience` (slow movement and a dark spectrum hide synthetic origins), `industrial_pulse` and the drums
(dirty and metallic on purpose), and the `creak`, `scrape`, `static`, `fluorescent`, `heartbeat`, `drip` and
`stinger` SFX.

**Middling:** `felt_piano` / `piano_lament` (physically motivated: inharmonicity, felt, two strings, damper; but it is
a "felt electric piano", not a sampled grand), `strings` and `choir` (fine as a bed under reverb, weak solo; the choir
is a formant "aah" without words), `tension_chase` (energy without the weight of a real string section), `whisper` and
`breath` (filtered noise is audible up close). Melodies are coherent (motif, development, cadences) but have no
modulations or large-scale form.

**Not convincing and never will be:** vocals and words, a live orchestra up close, guitar, a realistic solo piano.

## Limitations

- Synthesis runs at a fixed 48 kHz (`write_wav(..., sr=44100)` resamples on export).
- Offline rendering in Python: a 16-bar song takes about 3–15 s. Pre-render variants; do not synthesize at runtime.
- No limiter on the master (it would break stems == mix). Set loudness (LUFS) in the engine or a DAW.
- The synthetic IR is an approximation; plug in a real IR with `lw.sample.load_ir` for a real room.

## Roadmap

- [ ] More presets: wind, rain on glass, radio voice texture, door knock, chains, distant siren
- [ ] Horizontal re-sequencing: intro / loop / outro / transition segments per song
- [ ] MIDI export of composed songs
- [ ] Optional loudness normalization to a LUFS target
- [ ] Engine examples verified in UE5, Godot and Unity (help wanted)
- [ ] FMOD / Wwise notes
- [ ] Faster rendering (vectorizing the slowest instruments)

Ideas and sound requests: [open an issue](https://github.com/pul1otbabuli/lostwave/issues/new/choose).

## Development

```bash
git clone https://github.com/pul1otbabuli/lostwave && cd lostwave
pip install -e ".[dev]"
pytest -q && ruff check . && lostwave check
python tools/build_demo.py      # demo page in docs/ (MP3 + spectrograms)
python tools/make_video.py      # 30 s video (needs ffmpeg)
```

See [CONTRIBUTING.md](https://github.com/pul1otbabuli/lostwave/blob/main/CONTRIBUTING.md) and the [changelog](https://github.com/pul1otbabuli/lostwave/blob/main/CHANGELOG.md).

## License

- Code: **MIT**, see [LICENSE](https://github.com/pul1otbabuli/lostwave/blob/main/LICENSE).
- **Audio generated with lostwave is CC0 1.0** (public domain dedication): use it in commercial games, no credit
  required. Credit is appreciated. This covers the demo audio and video in this repository too.
