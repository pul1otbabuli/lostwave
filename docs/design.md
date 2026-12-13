# Sound designer: build a sound from layers

`lw.design(spec)` builds a sound from a list of layers described as plain JSON-compatible data. Use it when no preset
fits. The same spec works in Python, in the CLI and in the MCP tool `design_sfx`, so an AI agent can assemble a
sound without writing DSP code.

```python
import lostwave as lw

x = lw.design({"layers": [
    {"type": "hit", "material": "wood", "size": 1.8, "bounces": 2},
    {"type": "preset", "name": "footstep", "params": {"surface": "wood"}, "at": 0.6},
]}, seed=1)
x.save("out/crate_and_step.wav")
```

```bash
lostwave design my_sound.json -o out/my_sound.wav -n 4      # 4 variants: seeds 1..4
lostwave design --example crate_drop --print > crate.json   # start from an example and edit it
lostwave design --help-spec                                 # the reference below
```

## What to trust

The quality of a designed sound is the quality of its parts. Be honest about them:

- `hit` uses the body model of the `impact` preset (dense structural modes, louder and longer low modes, contact
  click, small secondary hits). Materials are variations of that model.
- `preset` layers are the library's presets; see the README for which ones were approved by ear.
- `tone`, `noise` and `crackle` are raw building blocks (oscillators, filtered noise, random clicks). Alone they
  sound synthetic. Use them as texture, filtered and quiet, under a `hit` or a preset, not as the main body.
- Known traps: a sine with a falling pitch sounds like a cheap game effect; a sawtooth through vowel-like formant
  filters sounds like a voice; `rope` is a rope over a block, not a door or a hinge.

## How to work with it

1. Start from an example or from one `hit` or preset that is closest to the object.
2. Render several seeds and listen. The seed changes details (mode frequencies, noise), not the design.
3. Change **one layer at a time**. Every layer has its own random generator derived from (seed, layer index, layer
   `seed`), so editing one layer leaves the others bit-identical. To re-roll only one layer, change its `seed`.
4. Mistakes are reported with their place: `layers[2].filter.kind: lowpass | highpass | ...`. Unknown keys are errors,
   so a typo never silently does nothing.

## Reference

```text
spec = {"layers": [layer, ...], "dur": s?, "fx": {...}?, "peak_db": -1?, "loop": false?}
Curve = number, or [[t, value], ...] points in seconds from the layer start (linear; freq/pitch in octaves).
Every layer: type, at (start s, 0), dur, gain_db (0), env, filter (dict or list), drive (0..1), crush (bits),
  pan (curve -1..1; makes the sound stereo), reverse (bool), seed (int, re-rolls only this layer).
env: {"attack": s, "hold": s, "decay": tau s} | {"adsr": [a, d, s, r]} | [[t, v], ...]   (default: flat)
filter: {"kind": lowpass|highpass|bandpass|notch|peak|lowshelf|highshelf, "freq": Curve, "q": Curve, "gain_db"}
types:
  noise   color: white|pink|brown
  tone    wave: sine|saw|square|tri; freq: Curve Hz or note "A4"; pw (square); unison: n; spread: cents;
          vibrato: {"rate": Hz, "depth": semitones}; fm: {"ratio": r, "index": Curve}; harmonics: [amp, ...]
  hit     material: wood|metal|glass|plastic|stone|skin|ceramic; size (1); hardness 0..1 (0.5); ring (x decay, 1);
          pitch (x, 1); bounces: n (dropped object, 0); rattle 0..1 (small secondary hits, 0.3)
          (the body model of the impact preset: dense modes, low ones louder and longer, contact click)
  crackle rate: Curve per s; tone: Hz (3000); sharpness 0..1 (0.5); var 0..2 (loudness spread, 0.8)
  preset  name: any lostwave preset; params: {...}
fx (whole sound): filter, drive, crush, delay {"time","feedback","mix"}, reverb {"rt60","mix","size","damp",
  "predelay"}
```

Output: mono, or stereo if any layer has `pan` or a stereo preset is used. Peak is normalized to `peak_db` (-1 dBFS);
the sound starts and ends in silence. With `"loop": true` and `"dur"` the result is a seamless loop of that length.
Same seed, same spec: bitwise-identical output.

## Examples

These are also available as `lostwave design --example NAME` and `lostwave.designer.EXAMPLES`. A test renders every
JSON block on this page.

### `crate_drop`

Wooden crate dropped on a floor: two bounces, loose boards rattle.

```json
{
 "description": "Wooden crate dropped on a floor: two bounces, loose boards rattle",
 "layers": [
  {
   "type": "hit",
   "material": "wood",
   "size": 1.8,
   "bounces": 2,
   "rattle": 0.5,
   "dur": 2.0
  }
 ],
 "fx": {
  "reverb": {
   "rt60": 0.9,
   "mix": 0.18,
   "size": 1.0
  }
 }
}
```

### `tin_can_drop`

Empty tin can dropped on concrete: quick bounces.

```json
{
 "description": "Empty tin can dropped on concrete: quick bounces",
 "layers": [
  {
   "type": "hit",
   "material": "metal",
   "size": 0.35,
   "bounces": 5,
   "rattle": 0.2,
   "ring": 0.4,
   "dur": 1.6
  }
 ]
}
```

### `bottle_on_table`

Glass bottle put down hard on a wooden table.

```json
{
 "description": "Glass bottle put down hard on a wooden table",
 "layers": [
  {
   "type": "hit",
   "material": "glass",
   "size": 0.6,
   "hardness": 0.7,
   "rattle": 0.0
  },
  {
   "type": "hit",
   "material": "wood",
   "size": 1.2,
   "hardness": 0.4,
   "rattle": 0.1,
   "gain_db": -6
  }
 ]
}
```

### `steps_on_metal_crate`

A footstep on a metal crate standing on the floor: the step preset plus a heavily damped crate body that rattles.

```json
{
 "description": "A footstep on a metal crate standing on the floor: the step preset plus a heavily damped crate body that rattles",
 "layers": [
  {
   "type": "preset",
   "name": "footstep",
   "params": {
    "surface": "metal",
    "style": "classic"
   }
  },
  {
   "type": "hit",
   "material": "metal",
   "size": 2.5,
   "hardness": 0.2,
   "ring": 0.15,
   "rattle": 0.5,
   "gain_db": -8
  }
 ]
}
```

### `static_layered`

Radio static from two static presets with different settings: a dense dark crackle bed and a sparse bright one on top (a listener's idea).

```json
{
 "description": "Radio static from two static presets with different settings: a dense dark crackle bed and a sparse bright one on top (a listener's idea)",
 "dur": 4.0,
 "layers": [
  {
   "type": "preset",
   "name": "static",
   "params": {
    "dur": 4.0,
    "crackle": 0.8,
    "whine": 0.0,
    "lofi": true
   },
   "filter": {
    "kind": "lowpass",
    "freq": 3500
   }
  },
  {
   "type": "preset",
   "name": "static",
   "params": {
    "dur": 4.0,
    "crackle": 0.2,
    "whine": 0.4,
    "lofi": false
   },
   "filter": {
    "kind": "highpass",
    "freq": 1500
   },
   "gain_db": -7,
   "pan": 0.3
  }
 ]
}
```
