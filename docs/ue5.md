# lostwave in Unreal Engine 5

> **What is verified and what is not**
>
> | Part | Status |
> |---|---|
> | `lostwave pack --engine ue5`: folder layout, file names, `song.json`, `manifest.json`, loop lengths | ✅ covered by lostwave's automated tests |
> | Import, Looping, Sound Cue (Random + Modulator) | ⚠️ standard UE5 workflow, not yet tested in the editor by the authors |
> | MetaSounds stems, Quartz clock, Json Blueprint Utilities | ⚠️ written from the UE 5.x docs, not tested in the editor |
>
> If a step differs in your engine version, please open an issue.

## 1. Render an engine-ready pack

```bash
pip install lostwave
lostwave pack --engine ue5 --out LostwavePack                    # everything: 14 SFX x 4 variants + 5 songs
lostwave pack --engine ue5 --out LostwavePack --presets footstep,rope,impact --styles dark_ambient --variants 6
```

```
LostwavePack/
  manifest.json                       # what was rendered: presets, seeds, files, bpm, loop lengths
  Audio/SFX/Footstep/A_Footstep_01.wav ... A_Footstep_04.wav
  Audio/SFX/Drone/A_Drone_01.wav       # loops: drone, ambience
  Audio/Music/DarkAmbient/A_DarkAmbient_Mix.wav
  Audio/Music/DarkAmbient/Stems/A_DarkAmbient_Pad.wav ...
  Audio/Music/DarkAmbient/song.json   # bpm, beats_per_bar, bars, loop_samples, stems
```

All files are 48 kHz WAV (24-bit by default; `--bits 16` if you prefer). Names follow the common `A_` prefix
convention for Sound Waves.

## 2. Import

Drag the `Audio` folder into the Content Browser (or *Import* into `/Game`). Every WAV becomes a **Sound Wave**.

- **Loops** (`drone`, `ambience`, every music mix and stem): open the Sound Wave and enable **Looping**. lostwave loops
  are sample-exact: the file length *is* the loop (`loop_samples` in `song.json`), with no silence at either end.
- **Compression:** the default is fine for one-shots. If you hear a gap at a loop point, set the loop's
  *Compression Quality* higher or use *Loading Behavior: Force Inline / Retain on Load* (decoder priming can add a few
  samples on some platforms).
- Leave sample rate at 48 kHz; UE resamples per platform.

## 3. Variations with a Sound Cue (Random + Modulator)

For one-shots like footsteps, rope friction and impacts, never play the same file twice in a row:

1. Select `A_Footstep_01..04` → right-click → **Create Single Sound Cue** (or create a Sound Cue and drop the waves in).
2. In the cue graph: all Wave Players → **Random** node (enable *Randomize Without Replacement*) → **Modulator**
   (Pitch 0.95–1.05, Volume 0.85–1.0) → Output.
3. Add a **Sound Attenuation** asset for 3D sounds. Note that dry SFX (`footstep`, `fluorescent`, `heartbeat`,
   `static`, and `rope`/`impact`/`drip` rendered with `room=0`) are **mono** so UE can spatialize them; reverberant
   ones are stereo and better suited to 2D/ambient use.

Need more variations? `--variants 12`, or in Python: `lw.render_variants("footstep", "out/steps", n=12)`.

## 4. Adaptive music with stems

Every song has stems that sum exactly to the mix and share one loop length, so they stay in sync as long as they start
on the same sample.

### Option A: MetaSounds (recommended, UE 5.0+)

1. Create a **MetaSound Source** `MS_DarkAmbient`, output *Stereo*.
2. Add one **Wave Player (Stereo)** per stem; set each *Wave Asset* to a stem, enable **Loop**.
3. Connect the graph's **On Play** trigger to *Play* on every Wave Player: they start on the same audio block, so
   they stay sample-aligned.
4. For each stem add a float **Input** (e.g. `PadGain`, `MetalGain`), go through *Interpolate To* (0.5 s) and a
   *Stereo Gain*/multiply, then mix all stems (*Stereo Mixer* nodes) into the output.
5. From Blueprint: *Spawn Sound 2D* (or an Audio Component) with `MS_DarkAmbient`, then
   **Set Float Parameter** `PadGain` = 0/1 to bring layers in and out (e.g. bring in `metal` when the monster is near).

### Option B: Quartz for bar-synced changes

Use the `bpm` and `beats_per_bar` from `song.json`:

1. *Get Quartz Subsystem* → **Create New Clock** (`LostwaveClock`), *Time Signature* = `beats_per_bar`/4,
   then **Set Beats Per Minute** = `bpm`, **Start Clock**.
2. Play the MetaSound with **Play Quantized** on the clock, quantization *Bar*.
3. Play stingers (e.g. `A_Stinger_01`) with *Play Quantized* → *Beat* or *Bar* so hits land on the grid.
4. Subscribe to *Bar* events on the clock and change MetaSound gain parameters there, so layer changes happen on a
   bar line.

### Reading song.json

`song.json` is plain JSON. Either copy `bpm`/`beats_per_bar` into a Data Asset by hand (they do not change unless
you re-render), or enable the **Json Blueprint Utilities** plugin (UE 5.1+) and use *Load Json from File* +
*Get Field*. Example fields:

```json
{"style": "dark_ambient", "bpm": 56.0, "bars": 16, "beats_per_bar": 4, "loop": true,
 "loop_samples": 3291429, "loop_seconds": 68.57, "sample_rate": 48000, "key": "C#", "scale": "phrygian",
 "mix": "A_DarkAmbient_Mix.wav", "stems": [{"name": "pad", "file": "Stems/A_DarkAmbient_Pad.wav"}]}
```

## 5. Licensing

Audio generated by lostwave is **CC0**: ship it in a commercial game, no credit required (credit is appreciated).
