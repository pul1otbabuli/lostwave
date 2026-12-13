<p align="center"><a href="https://pul1otbabuli.github.io/lostwave/"><img src="https://raw.githubusercontent.com/pul1otbabuli/lostwave/main/docs/demo/lostwave-preview.gif" alt="Scrolling spectrogram of sounds rendered by lostwave: drone, steel cable, footsteps, impact, stinger. Click to open the demo page with players." width="720"></a></p>

# lostwave

[![CI](https://github.com/pul1otbabuli/lostwave/actions/workflows/ci.yml/badge.svg)](https://github.com/pul1otbabuli/lostwave/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lostwave?label=PyPI)](https://pypi.org/project/lostwave/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/pul1otbabuli/lostwave/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/pul1otbabuli/lostwave/blob/main/LICENSE)
[![Generated audio: CC0](https://img.shields.io/badge/generated%20audio-CC0-lightgrey)](#license)

**Procedural horror and atmospheric game audio in pure Python.** One-shot SFX (footsteps, impacts, rope and cable friction, stingers,
drones, whispers…), **voices that speak and sing in made-up languages**, and generative music with **stems** and
**sample-accurate seamless loops**, reproducible from a seed. Only numpy and scipy; no samples, no neural networks. Output is 48 kHz WAV, ready for UE5, Godot or Unity.

**[▶ Listen to the demo page](https://pul1otbabuli.github.io/lostwave/)**: every preset × 3 seeds, every music style with
stem toggles, spectrograms. · **[🎛 Studio](https://pul1otbabuli.github.io/lostwave/studio/)**: make sounds in your
browser with sliders and seeds, download WAV (no install; Python runs in the page via Pyodide) · **[📦 Free CC0 Horror Pack vol.1 on itch.io](https://pul1otbabuli.itch.io/lostwave-horror-pack-vol1)**:
278 ready WAV files (SFX variations, voices, music loops with stems and MIDI) · [30-second video](https://github.com/pul1otbabuli/lostwave/blob/main/docs/demo/lostwave-30s.mp4) · [Русская версия](https://github.com/pul1otbabuli/lostwave/blob/main/README.ru.md)


https://github.com/user-attachments/assets/913ee4ce-a923-4391-b181-b9177f78cb2d


```bash
pip install lostwave
lostwave song dark_ambient --seed 1 --stems -o out/ambient     # mix.wav + stems/*.wav + song.json
lostwave render rope --seed 3 --set material=metal -o out/rope.wav
lostwave pack --engine ue5 --out LostwavePack                   # everything, laid out for the engine
```

Latest code from GitHub instead of the PyPI release: `pip install git+https://github.com/pul1otbabuli/lostwave`

```python
import lostwave as lw

x = lw.make("rope", seed=3, material="metal")       # one-shot SFX (numpy array)
lw.write_wav("out/rope.wav", x)

song = lw.compose("music_box_lullaby", seed=7)       # generative music
mix, stems = song.render()                           # seamless loop; sum(stems) == mix
song.export("out/lullaby")                           # mix.wav, stems/*.wav, song.json
```

## Why

Sound that people (and AI agents) write in code tends to be the same: one `sin`, an `exp(-t)` envelope, maybe an echo.
It sounds like a beeping xylophone. Real sound has almost no pure tones; everything moves, is layered and sits in a
space. lostwave is built around exactly that:

| What typical code-generated sound lacks | What lostwave does |
|---|---|
| Noise and friction | noise in every layer, stick-slip rope and cable friction, grainy footsteps, bow and breath noise |
| Movement | pitch drops, swept filters, slow `drift` on every parameter, delayed vibrato |
| Layers | body + texture + transient + space in every preset and instrument |
| Material physics | modal synthesis: music-box comb (1 : 6.27 : 17.55), inharmonic piano strings, plates |
| Variation | every `seed` gives a different take with the same character |
| Space | convolution reverb (synthetic IR, or your own recorded IR) |
| Musical logic | motif → development → A A′ B cadence phrases, voice leading, dark Markov progressions |
| Technical hygiene | no DC, no clicks at the edges, loops without a seam or a level dip, peak ≤ −1 dBFS |

## Showcase

GitHub can't play audio in a README, so **click a name to open its player on the
[demo page](https://pul1otbabuli.github.io/lostwave/)**. This list follows a human listening pass, not metrics
(see [listening notes](#listening-notes)).

| | Try | Why |
|---|---|---|
| 🔊 | [▶ `footstep`](https://pul1otbabuli.github.io/lostwave/#footstep) | concrete / wood / metal / gravel, made for random containers |
| 🔊 | [▶ `drone`](https://pul1otbabuli.github.io/lostwave/#drone) | dark seamless loop with slow dissonance |
| 🔊 | [▶ `rope`](https://pul1otbabuli.github.io/lostwave/#rope) | rope straining over a wooden block; `material=metal`: steel cable grinding over a metal block |
| 🔊 | [▶ `impact`](https://pul1otbabuli.github.io/lostwave/#impact) (`metal=0.4`) | contact pulse exciting dozens of structural modes, then rattle; no pitch-drop "boom" |
| 🔊 | [▶ `stinger`](https://pul1otbabuli.github.io/lostwave/#stinger) | reverse-reverb swell → a beat of silence → hit → bowed-metal screech |
| 🎵 | [▶ `music_box_lullaby`](https://pul1otbabuli.github.io/lostwave/#music_box_lullaby) | question/answer lullaby phrases on real comb-tine modes; single tines drift out of tune |

## Features

- **41 SFX presets**: `ambience`, `bell`, `breath`, `drip`, `drone`, `fluorescent`, `footstep`, `heartbeat`, `impact`, `rope`, `scrape`, `static`, `stinger`, `whisper`; analog horror: `crt_whine`, `distant_siren`, `geiger`, `numbers_station`, `radio_tuning`, `relay`, `typewriter`, `vhs`, `vinyl_crackle`; voice: `speech`, `murmur`, `humming`; interface and apps: `ui_click`, `notify`, `whoosh`; game actions: `jump`, `coin`, `powerup`, `hit`, `explosion`, `laser`, `gunshot`, `jingle`; nature loops: `rain`, `wind`, `fire`, `water`. `lostwave list` shows every parameter.
- **6 music styles**: `dark_ambient`, `music_box_lullaby` (3/4), `industrial_pulse`, `tension_chase`,
  `piano_lament`, `ballad` (a whole song with a sung vocal). All take `seed`, `bars`, `bpm`, `key`, `scale`.
- **Voice**: speech in made-up languages that sound like a language you almost understand (consistent sounds,
  recurring words, stress, falling statements and rising questions) — muttering, crowds, humming, and singing on
  any melody; `vocal="female"` adds a singer to any music style. See [Voice](#voice).
- **Stems that sum exactly to the mix** (shared reverb send, linear master), ready for vertical layering.
- **Seamless loops** exactly `loop_samples` long: note and reverb tails wrap around to the start.
- **Sound designer** for anything without a preset: `lw.design(spec)` / `lostwave design spec.json` builds a sound
  from layers (a hit on wood/metal/glass/plastic/stone/skin/ceramic, tones with pitch curves, noise, crackle, any
  preset) with envelopes, filters, drive and pan. Edit one layer at a time; the rest stays bit-identical. Agents use
  it through the MCP tool `design_sfx`. See [docs/design.md](docs/design.md).
- **Engine packs**: `lostwave pack --engine ue5|godot|unity` writes an engine-style folder tree plus `manifest.json`;
  every song gets a `song.json` (bpm, meter, loop length, stems) for Quartz / MetaSounds / scripts.
- **Loudness**: `lufs=-16` (SFX) / `-18` (music) or CLI `--lufs` normalizes to an ITU-R BS.1770 loudness target
  with a true-peak limiter at −1 dBTP; for songs one gain envelope goes to the mix and every stem, so stems still
  sum to the mix.
- **MIDI export**: `song.export(..., midi=True)` or `lostwave song ... --midi` writes `song.mid` with one track per
  stem, so you can re-orchestrate a generated piece in a DAW.
- **`fx.tape`** puts any sound on worn tape: wow, flutter, hiss, dropouts.
- **`Sound` objects**: `lw.make()` returns a numpy array with `.save()`, `.play()`, `.duration` and an inline
  player in Jupyter.
- **For AI agents**: an [MCP server](https://github.com/pul1otbabuli/lostwave/blob/main/docs/mcp.md) (`lostwave mcp`),
  a [Claude skill](https://github.com/pul1otbabuli/lostwave/blob/main/integrations/claude-skill/SKILL.md) and
  [`llms.txt`](https://github.com/pul1otbabuli/lostwave/blob/main/llms.txt).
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

## AI agents

Coding agents can generate audio for your game without you writing the code:

- **MCP server**: `claude mcp add lostwave -- lostwave mcp --out RawAudio` (or the JSON config for Claude Desktop /
  Cursor) gives the agent `list_presets`, `render_sfx`, `compose_song` and `pack`. Files are only written inside
  the folder you give it. See [docs/mcp.md](https://github.com/pul1otbabuli/lostwave/blob/main/docs/mcp.md).
- **Claude skill**: copy [`integrations/claude-skill`](https://github.com/pul1otbabuli/lostwave/tree/main/integrations/claude-skill)
  to `~/.claude/skills/lostwave/`; it maps requests like "door slam" or "chase music" to presets and tells the
  agent to report which files you should listen to.
- [`llms.txt`](https://github.com/pul1otbabuli/lostwave/blob/main/llms.txt) is a compact API reference;
  [`AGENTS.md`](https://github.com/pul1otbabuli/lostwave/blob/main/AGENTS.md) holds the rules for agents that
  contribute code.

Agents cannot hear. Treat what they render as candidates for your own listening pass.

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
| `ballad` | 4/4, 72 bpm, 40 bars, A minor | a song: intro, verse, chorus, verse, chorus, outro; a voice sings the melody, the chorus repeats its words, strings and a soft pulse in the chorus |

Any style can get a singer: `lw.compose("music_box_lullaby", seed=3, vocal="child")` or
`lostwave song piano_lament --vocal male --vocal-style classical` (`folk`, `classical`, `hum`, `chant`).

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


## Voice

Formant synthesis (a glottal source through five moving vocal-tract resonances, like classic speech synthesizers)
driven by a made-up language: each `lang` number has its own sound inventory, syllable shapes and vocabulary, with a
few short words that recur often. Intonation follows the punctuation. The result sounds like a language you almost
understand, but there are no words to understand.

```bash
lostwave say "mira ka teli? na-u mo, keni sa." --voice child -o child.wav     # your own syllables
lostwave say --lang 7 --dur 8 --voice old --mood mumble --muffle 0.6 -o wall.wav   # generated, behind a wall
lostwave render murmur --set voices=6 -o crowd.wav                            # muttering crowd
lostwave song ballad --seed 4 --stems -o out/ballad                           # a whole song with a singer
```

```python
import lostwave as lw
x = lw.voice.speak("ta-li no maru, keni sa? lo-ma te!", voice="female", mood="scared")
x = lw.voice.babble(seed=3, dur=6, lang=7, voice="creature", mood="angry")
x = lw.voice.sing([(0.0, 0.5, "A4"), (0.5, 0.5, "C5"), (1.0, 1.5, "E5")], voice="female", lyrics="la li mo")
song = lw.compose("piano_lament", seed=2, vocal="male", lang=5)    # adds a "vocal" stem
```

Voices: `male`, `female`, `child`, `old`, `creature`. Moods: `calm`, `angry`, `scared`, `sad`, `pray`, `mumble`.
Text: Latin letters, `-` splits syllables, `,` pause, `.` falls, `?` rises, `!` exclaims, a capital vowel marks
stress; `whisper=True`, `muffle` (behind a wall), `room`.

Honest limits: it is a synthesizer, not a recorded actor. Up close it sounds like a good old speech synth with a
human pitch line; it is most convincing muffled, distant, on a radio, in a crowd or singing with reverb. It cannot
say real words.
## SFX

```bash
lostwave list                                           # presets and parameters
lostwave variants footstep -o out/steps -n 8 --set surface=wood
lostwave render drone -o out/drone.wav --set dur=20     # seamless loop
lostwave render rope -o out/rope.wav --sr 44100 --bits 16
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
  The [listening notes](#listening-notes) below say what has been checked by ear.

## Comparison

lostwave is not a replacement for any of these; it covers a different niche (dark/atmospheric game audio, SFX **and**
music, engine-ready stems and loops).

| | lostwave | [sfxr](https://www.drpetter.se/project_sfxr.html) / [jsfxr](https://sfxr.me/) | [pyfxr](https://github.com/lordmauve/pyfxr) | [isobar](https://github.com/ideoforms/isobar) | [code-music](https://pypi.org/project/code-music/) |
|---|---|---|---|---|---|
| What it is | Python library + CLI | GUI app / web app | Python (Cython) sfxr port | Python algorithmic composition | Python code-generated music |
| SFX | 23 horror/ambient presets + building blocks | retro 8-bit presets with sliders | sfxr presets, tones, Karplus-Strong | — | — |
| Music | 5 generative styles, renders audio | — | — | patterns → MIDI/OSC (needs a synth) | genre templates, renders audio |
| Stems + seamless loops for engines | ✅ sample-accurate, `song.json` | — | — | — | — |
| Sound character | dark, layered, physically modelled materials | chiptune | chiptune | whatever synth you drive | broad genres |
| Best when you need | horror/atmospheric assets in a pipeline | quick retro SFX by ear | retro SFX from code in pygame | live coding, MIDI hardware | full tracks in many genres |

If you want instant retro blips with a GUI, use jsfxr. If you want to drive synths or DAWs with patterns, use isobar.

## Strengths

What procedural synthesis does well, and where lostwave puts its effort:

- **Atmosphere:** drones, room tones and pads that move slowly and never repeat exactly; loops with no audible seam.
- **Textures and materials:** friction (rope, cable, scrape), impacts on wood and metal, footsteps per surface, all
  from physical models, so every seed is a new take with the same character.
- **Adaptive music:** stems that sum exactly to the mix and loops of exactly known length, ready for vertical
  layering and bar-synced transitions in UE5, Godot and Unity.
- **Pipelines:** everything is a function of `seed` and parameters, so a whole sound pack can be re-rendered in a
  minute after a design change.

## Listening notes

Tests prove the audio is technically clean; only ears can say whether it is good. Notes from the maintainer's
listening pass:

- **Works:** `footstep`, `drone` (loop) and `rope`. `rope` began life as a door creak; as a door creak it does not
  convince, but it is a convincing rope over a wooden block (`wood`) and steel cable over a metal block (`metal`),
  so that is what it is now.
- **Reworked after the first listen** (new models, feedback welcome): `impact` (physical contact + structural modes
  instead of a pitch-drop sine "boom"), `stinger` (reverse reverb + bowed metal instead of a noise riser and a saw
  cluster), `music_box_lullaby` (new phrase-based melody in natural minor).
- **Rated weak in the first listen, not reworked yet:** the other music styles (`dark_ambient`, `industrial_pulse`,
  `tension_chase`, `piano_lament`) and the remaining SFX. They are next on the list; issues with concrete
  descriptions ("sounds like X because Y") are the most useful feedback.
- **Voice engine** (`speech`, `murmur`, `humming`, `ballad`, vocals in other styles): approved by ear after three
  rounds of fixes. Consonant noise was too bright and rose too fast, so every "s" sounded like "ts"; sung phrases
  stopped dead instead of fading out.
- **New, not listened to by a human yet:** the analog-horror presets.
- **General presets (0.4.0), after two or three listening rounds:**
  - approved: `notify`, `ui_click` (after a rework: the first taps sounded like generic AI sounds; the old ones are
    `material="synthetic"`), `gunshot` (after a rework: pressure wave and overload), `explosion` (after a rework;
    the old light version is `kind="firecracker"`), `powerup` `magic` (the old cartoon one is `style="sparkle"`),
    `jingle` (`gameover` was rewritten; the old one is `kind="doom"`), every `rain`, `water` stream and waves, `wind`
    with howling, and the `fire` bonfire;
  - not re-heard after the last fix: the `fire` campfire and candle (rebuilt around the crackle) and the
    `explosion` `shockwave` option;
  - not rated yet: `jump`, `coin`, `hit`, `laser`, `whoosh`.
- **0.5.0: second versions after the first public review** (a Habr reader went through every preset). Every old
  version is still there as an option (`style="classic"` and similar):
  - approved: `footstep` metal and gravel on the modal model, `gunshot` (a loud midrange "bang", dry by default;
    outdoor echo is `echo=`), `rope`, the new `coin` retro (chip triangle; the old ones are `style="pulse"` and
    `"arpeggio"`), `numbers_station`;
  - acceptable, to be improved: the wood floorboard creak after a step (`footstep(creak=)`);
  - not re-heard after the last fix: `footstep` wood, `hit` sword, `typewriter`, `breath`;
  - not rated yet: `hit` punch and retro, `scrape`, `relay`, `vinyl_crackle`, `water` drip and bubbles, `vhs`, `wind`
    whistle;
  - **Russian speech** (`lw.voice.speak("Не открыв+ай дверь.")`) is experimental: most words are intelligible, but it
    sounds muffled and artificial, and `clear=` does not fix the consonants yet. The default soft voice works well
    for half-heard speech and whispers.
- **Sound designer** (`lw.design`): the first `hit` sounded artificial and was rebuilt on the `impact` model; glass
  and ceramic rang like a bell and were reworked. After that the materials were judged "much better". `tone`,
  `noise` and `crackle` are raw building blocks and sound synthetic on their own.

## Limitations

- Synthesis does not replace recordings of real words and actors, a live orchestra heard up close, guitar or a
  solo acoustic piano. The voices speak and sing made-up languages and (experimentally) Russian, and sound synthetic up close. For those, use recordings (you can layer your own with `lostwave.sample`).
- Synthesis runs at a fixed 48 kHz (`write_wav(..., sr=44100)` resamples on export).
- Offline rendering in Python: a 16-bar song takes about 2.5–6.5 s on a 4+ core CPU (3–10 s on one core).
  Pre-render variants; do not synthesize at runtime.
- Loudness: by default files are peak-normalized; `lufs=` targets a BS.1770 loudness instead. Sparse clicks stay
  below the target on purpose rather than get crushed by the limiter (at −16: `geiger` ≈ −25, `relay` ≈ −23,
  `vinyl_crackle` ≈ −20 LUFS).
- MIDI export carries notes, tempo, meter and key, not the synthesized timbres, humanize or micro-detuning.
- The synthetic IR is an approximation; plug in a real IR with `lw.sample.load_ir` for a real room.

## Roadmap

- [ ] More presets: wind, rain on glass, door knock, chains
- [ ] Horizontal re-sequencing: intro / loop / outro / transition segments per song
- [ ] Engine examples verified in UE5, Godot and Unity (help wanted)
- [ ] MCP server tried in Claude Desktop and Cursor (help wanted)
- [ ] FMOD / Wwise notes
- [x] MIDI export of composed songs
- [x] Optional loudness normalization to a LUFS target
- [x] Faster rendering (about 2× on a 16-bar song)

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
