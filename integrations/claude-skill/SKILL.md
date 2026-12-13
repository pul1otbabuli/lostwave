---
name: lostwave
description: Generate horror/atmospheric game audio with the lostwave Python library - one-shot SFX (footsteps, impacts, rope/cable friction, stingers, drones, whispers, analog-horror VHS/radio/geiger sounds) and loopable generative music with stems and MIDI, as 48 kHz WAV for UE5, Godot or Unity. Use when the user asks for sound effects, ambience, a tension/horror music loop, a sound pack for a game engine, or variations of a sound, and procedural (seeded, sample-free) audio is acceptable.
---

# lostwave: procedural horror game audio

lostwave renders sounds from code (numpy + scipy), deterministic per integer seed. You cannot hear the result, so
your job is to pick sensible presets and parameters, render, verify levels, and **tell the human exactly which
files to listen to**. Never claim a sound "sounds great"; say what you rendered and why.

## Setup

```bash
pip install lostwave            # Python 3.10+
lostwave list                   # every SFX preset with all parameters and defaults
lostwave styles                 # music styles
```

## Pick the right tool

| The user wants | Do |
|---|---|
| one sound effect | `lostwave render <preset> --seed N [--set key=value ...] -o file.wav` |
| several takes of one sound (random container) | `lostwave variants <preset> -n 8 -o dir/` |
| a music loop | `lostwave song <style> --seed N --bars 16 --stems --midi -o dir/` |
| a whole pack for an engine | `lostwave pack --engine ue5|godot|unity --out DIR --lufs` |
| consistent loudness across files | add `--lufs` (SFX default −16 LUFS, music −18 LUFS, true peak ≤ −1 dBTP) |
| a sound no preset covers (a dropped object, a hit on some material, a layered combo of presets) | `lostwave design spec.json -n 4 -o out/x.wav`; start from `lostwave design --example NAME --print`; format: `lostwave design --help-spec` or docs/design.md |
| custom processing in Python | `import lostwave as lw; x = lw.make(...); lw.fx.tape(x, ...)` |

Map requests to presets (run `lostwave list` for exact parameters):

- steps → `footstep` (`surface=concrete|wood|metal|gravel`, render 6–10 seeds; `creak` for wood floorboards)
- door slam, fall, heavy hit → `impact` (`size`, `metal` 0..1)
- rope, ship rigging, hanging body, cable, winch → `rope` (`material=wood|metal`). It is **not** a door creak;
  if the user wants a door creak, say lostwave has no good door-creak preset.
- jump scare → `stinger`; dread bed → `drone` (seamless loop); room tone → `ambience`
- breathing, heartbeat, whispers → `breath`, `heartbeat`, `whisper`
- voices: someone talking (no real words) → `speech` (`voice`, `mood`, `lang`, `muffle=0.6` behind a wall);
  muttering, praying, crowd → `murmur` (`voices=6`); humming a lullaby → `humming`; a specific line of gibberish →
  `lostwave say "mira ka teli? na-u mo." --voice child`. lostwave cannot say real words: never promise dialogue.
- a song with a singer → `lostwave song ballad --stems`, or `--vocal female|male|child` on any style
- analog horror / found footage → `vhs`, `crt_whine`, `vinyl_crackle`, `numbers_station`, `radio_tuning`,
  `static`, `geiger`, `relay`, `typewriter`, `distant_siren`; wrap any sound in `lw.fx.tape(...)` for worn tape
- UI and apps → `ui_click` (`kind`, `material`, `brightness`), `notify` (`kind`, `tone`), `whoosh`
- game actions → `jump`, `coin`, `powerup` (`style=retro|magic|sparkle`), `hit`, `explosion` (`size`, `distance`,
  `shockwave`), `laser`, `gunshot` (`kind`, `caliber`, `distance`, `indoor`, `echo`); event music → `jingle`
- nature loops → `rain` (`surface`, `intensity`, `thunder`), `wind` (`strength`, `whistle`, `howl`),
  `fire` (`size`, `roar`, `crackle`), `water` (`kind=stream|waves|drip|bubbles|boil`)
- anything else → `lostwave design` (layers: hit on a material, tone, noise, crackle, any preset). Change one
  layer at a time; the other layers stay bit-identical. Build the body from `hit` or a preset; raw `tone`/`noise`
  alone sound synthetic. Never name the result after a real object until the human has listened.
- music → `dark_ambient` (exploration), `tension_chase` (chase), `industrial_pulse` (combat/factory),
  `music_box_lullaby` (creepy child motif), `piano_lament` (sad/aftermath)

## Workflow

1. Render 3–4 seeds of the candidate (`variants`), not one: quality varies by seed.
2. Check levels instead of listening:
   ```python
   import lostwave as lw
   x, sr = lw.read_wav("out/impact_01.wav")
   print(lw.peak_db(x), lw.loudness.lufs(x), lw.loudness.true_peak_db(x), len(x) / sr)
   ```
   Expect peak ≤ −1 dBFS; with `--lufs`, −16 LUFS for most SFX. Sparse clicks stay quieter on purpose (the
   limiter will not crush them): footstep ≈ −17, vinyl_crackle ≈ −20, relay ≈ −23, geiger ≈ −25 LUFS.
3. For music, keep `--stems`: stems sum exactly to the mix, so the game can fade layers in and out (vertical
   layering). Loops are exactly `loop_samples` long; set the engine's loop to the whole file. `song.json` has
   bpm, bars, key and stem names; `song.mid` has the notes for re-orchestration in a DAW.
4. Report back: the commands you ran, the output paths, and a short list of "listen to these first".
   Mention seeds so the user can ask for "seed 5 but darker".

## Engine notes

- `pack --engine ue5` lays out `Audio/SFX/<Preset>/A_<Preset>_01.wav` and `Audio/Music/<Style>/...` (mix,
  `Stems/`, `song.json`, `song.mid`) plus `manifest.json`; `godot` and `unity` use their own conventions.
- The engine guides (`docs/ue5.md`, `docs/godot.md`, `docs/unity.md`) and the Godot/Unity helper scripts in
  `integrations/` are standard workflows **not yet verified inside the engines**; say so when you rely on them.
- Everything is 48 kHz; pass `--sr 44100` to `render`/`variants` if a project requires it.

## Limits to be honest about

No natural-sounding real words (voices speak and sing made-up languages; Russian text is experimental and synthetic), no realistic human screams, no bright or cheerful music, no door creaks; procedural
sound can feel synthetic next to recorded foley. Generated audio is CC0, so the user can ship it freely.
