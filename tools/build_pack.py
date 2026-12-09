"""Сборка «lostwave Horror Pack vol.1»: все пресеты с вариантами, вся музыка со стемами, громкость по LUFS,
понятные имена файлов, CC0, README_PACK.txt, каталог CSV и zip.

    python tools/build_pack.py                      # -> out/pack/lostwave_horror_pack_vol1/ + .zip
    python tools/build_pack.py --quick              # маленькая проверка (2 варианта, 4 такта)
    python tools/build_pack.py --bits 16            # меньше размер

Звук целиком синтезирован lostwave; сторонних сэмплов нет. Рендер детерминирован: тот же seed - те же файлы.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lostwave as lw  # noqa: E402
from lostwave import loudness  # noqa: E402

NAME = "lostwave_horror_pack_vol1"
TITLE = "lostwave Horror Pack vol.1"

# категория -> [(пресет, подпись в имени файла, параметры)]
SFX: Dict[str, List[Tuple[str, str, dict]]] = {
    "Footsteps": [("footstep", f"footstep_{s}", {"surface": s}) for s in ("concrete", "wood", "metal", "gravel")],
    "Friction": [("rope", "rope_on_wood", {"material": "wood"}),
                 ("rope", "steel_cable_on_metal", {"material": "metal"}),
                 ("scrape", "metal_scrape", {})],
    "Impacts": [("impact", "impact_heavy_wood", {"metal": 0.0}),
                ("impact", "impact_heavy_metal", {"metal": 0.6}),
                ("impact", "impact_small", {"size": 0.5, "metal": 0.3}),
                ("drip", "water_drip", {})],
    "Stingers": [("stinger", "stinger_jump_scare", {}), ("bell", "bell_distant", {})],
    "Ambience": [("drone", "drone_loop", {}), ("ambience", "room_tone_loop", {}),
                 ("fluorescent", "fluorescent_hum", {}), ("static", "radio_static", {})],
    "Body": [("breath", "breath_calm", {}), ("breath", "breath_panic", {"panic": 0.9}),
             ("heartbeat", "heartbeat", {}), ("whisper", "whispers", {})],
    "Voices": [("speech", "speech_male_calm", {"voice": "male", "lang": 3}),
               ("speech", "speech_female_scared", {"voice": "female", "mood": "scared", "lang": 3}),
               ("speech", "speech_old_behind_wall", {"voice": "old", "mood": "sad", "lang": 5, "muffle": 0.6}),
               ("speech", "speech_creature_angry", {"voice": "creature", "mood": "angry", "lang": 9}),
               ("murmur", "murmur_alone", {}), ("murmur", "murmur_crowd", {"voices": 6, "dur": 12.0}),
               ("humming", "humming_lullaby", {}), ("humming", "humming_lullaby_syllables", {"style": "folk"})],
    "Analog": [("vhs", "vhs_tape_bed", {}), ("crt_whine", "crt_whine_pal", {"standard": "pal"}),
               ("crt_whine", "crt_whine_ntsc", {"standard": "ntsc"}), ("vinyl_crackle", "vinyl_crackle", {}),
               ("numbers_station", "numbers_station", {}), ("radio_tuning", "radio_tuning", {}),
               ("geiger", "geiger_low", {"intensity": 0.15}), ("geiger", "geiger_high", {"intensity": 0.8}),
               ("relay", "relay_click", {}), ("relay", "switchboard_clicks", {"clicks": 6}),
               ("typewriter", "typewriter", {}), ("distant_siren", "air_raid_siren_wail", {"kind": "wail"}),
               ("distant_siren", "siren_yelp", {"kind": "yelp"})],
    "Interface": [("ui_click", f"ui_{k}", {"kind": k}) for k in ("tap", "tick", "toggle_on", "toggle_off", "key")]
    + [("notify", f"notify_{k}", {"kind": k}) for k in ("message", "success", "error", "warning", "reminder")]
    + [("whoosh", "whoosh", {})],
    "Game": [("jump", f"jump_{s}", {"style": s}) for s in ("retro", "cartoon", "soft")]
    + [("coin", f"coin_{s}", {"style": s}) for s in ("retro", "chime")]
    + [("powerup", f"powerup_{s}", {"style": s}) for s in ("retro", "magic", "sparkle")]
    + [("hit", f"hit_{k}", {"kind": k}) for k in ("punch", "sword", "blunt", "retro")]
    + [("explosion", "explosion_near", {}), ("explosion", "explosion_far", {"distance": 0.7}),
       ("explosion", "firecracker", {"kind": "firecracker"})]
    + [("laser", f"laser_{s}", {"style": s}) for s in ("retro", "blaster", "zap")]
    + [("gunshot", f"gunshot_{k}", {"kind": k}) for k in ("pistol", "rifle", "shotgun")],
    "Jingles": [("jingle", f"jingle_{k}_{s}", {"kind": k, "style": s})
                for k in ("win", "levelup", "lose", "gameover", "start", "secret", "doom")
                for s in ("retro", "dark")],
    "Nature": [("rain", "rain_street_loop", {}), ("rain", "rain_storm_loop", {"intensity": 0.9, "thunder": True}),
               ("rain", "rain_on_window_loop", {"surface": "window"}), ("wind", "wind_loop", {}),
               ("fire", "campfire_loop", {}), ("water", "stream_loop", {}), ("water", "waves_loop", {"kind": "waves"})],
}
LOOPS = {"drone", "ambience", "rain", "wind", "fire", "water"}

README = """{title}
{line}

{n_sfx} sound effects and {n_music} music loops with stems, made for horror and atmospheric games.
Every sound was synthesized by lostwave, an open-source Python library: no recorded samples were used.

  Library and source: https://github.com/pul1otbabuli/lostwave
  Listen online:      https://pul1otbabuli.github.io/lostwave/

LICENSE
  CC0 1.0 (public domain dedication). Use these files in commercial and non-commercial games, videos and other
  projects. No credit required; "Sound: lostwave" is appreciated. Full text in LICENSE.txt.

FORMAT
  WAV, 48 kHz, {bits}-bit PCM. One-shot effects are mono or stereo as rendered; music is stereo.
  Loudness: effects about {sfx_lufs:g} LUFS, music about {music_lufs:g} LUFS (ITU-R BS.1770), true peak at most
  -1 dBTP. Sparse clicks (geiger, relay, vinyl crackle, footsteps) are quieter on purpose: the limiter does not
  crush their transients to reach the target.

LAYOUT
  SFX/<Category>/lostwave_<sound>_<NN>.wav   several variations of each sound; put them in a random container
                                             (UE5 Sound Cue Random, FMOD multi instrument, Godot
                                             AudioStreamRandomizer) so repeats are never identical.
  SFX/Ambience/*_loop_*.wav                  seamless loops: enable looping on import.
  Music/<style>/lostwave_<style>_loop.wav    full mix, a seamless loop of exactly {bars} bars ("ballad" is a whole
                                             song with a sung vocal: intro, verse, chorus, verse, chorus, outro).
  Music/<style>/stems/*.wav                  the same loop split into layers; the stems sum exactly to the mix.
                                             Start them on the same sample and fade layers in and out for
                                             adaptive music.
  Music/<style>/lostwave_<style>.mid         the notes (one MIDI track per stem) for re-orchestration in a DAW.
  Music/<style>/lostwave_<style>.json        bpm, meter, bars, key and loop length in samples.
  catalog.csv                                every file with its category, preset, parameters, seed, length
                                             and measured loudness.

REGENERATE OR MAKE MORE
  pip install lostwave
  lostwave variants footstep -n 20 --set surface=gravel --lufs -o more_steps
  lostwave song dark_ambient --seed 42 --bars 32 --stems --midi --lufs -o my_ambient

Built with lostwave {version}.
"""

CC0 = """Creative Commons Legal Code - CC0 1.0 Universal (public domain dedication)

The audio files in this pack were generated with lostwave by its author, who has dedicated them to the public
domain under CC0 1.0 Universal. To the extent possible under law, the author has waived all copyright and related
or neighboring rights to these files. You can copy, modify, distribute and use them, even for commercial purposes,
all without asking permission.

Full legal text: https://creativecommons.org/publicdomain/zero/1.0/legalcode
Summary:         https://creativecommons.org/publicdomain/zero/1.0/

The lostwave software itself is MIT-licensed: https://github.com/pul1otbabuli/lostwave
"""


def build(out: Path, variants: int = 6, bars: int = 16, bits: int = 24, seed: int = 1, make_zip: bool = True,
          log=print) -> Dict[str, object]:
    t0 = time.time()
    root = out / NAME
    if root.exists():
        shutil.rmtree(root)
    rows = []
    for cat, items in SFX.items():
        for preset, label, params in items:
            n = 1 if preset in LOOPS else variants
            for i in range(n):
                s = seed + i
                x = lw.make(preset, seed=s, lufs=loudness.SFX_LUFS, **params)
                rel = Path("SFX") / cat / f"lostwave_{label}_{i + 1:02d}.wav"
                lw.write_wav(root / rel, x, bits=bits)
                rows.append({"file": rel.as_posix(), "category": cat, "kind": "loop" if preset in LOOPS else "sfx",
                             "preset": preset, "params": " ".join(f"{k}={v}" for k, v in params.items()),
                             "seed": s, "seconds": round(len(x) / lw.SR, 3),
                             "channels": 1 if x.ndim == 1 else x.shape[1],
                             "lufs": round(loudness.lufs(x), 1), "true_peak_dbtp": round(loudness.true_peak_db(x), 1)})
            log(f"sfx   {cat:10s} {label:24s} x{n}")
    for style in lw.STYLES:
        song = lw.compose(style, seed=seed, bars=None if style == "ballad" and bars >= 16 else bars)  # песня целиком
        mix, stems = song.render(loop=True, lufs=loudness.MUSIC_LUFS)
        d = Path("Music") / style
        files = [(d / f"lostwave_{style}_loop.wav", mix, "mix")]
        files += [(d / "stems" / f"lostwave_{style}_stem_{k}.wav", v, f"stem:{k}") for k, v in stems.items()]
        for rel, x, kind in files:
            lw.write_wav(root / rel, x, bits=bits)
            rows.append({"file": rel.as_posix(), "category": "Music", "kind": kind, "preset": style,
                         "params": f"bpm={song.bpm:g} bars={song.bars} key={song.key} scale={song.scale.mode}",
                         "seed": seed, "seconds": round(len(x) / lw.SR, 3), "channels": 2,
                         "lufs": round(loudness.lufs(x), 1), "true_peak_dbtp": round(loudness.true_peak_db(x), 1)})
        lw.music.write_midi(song, root / d / f"lostwave_{style}.mid")
        info = song.info(loop=True, stems=list(stems))
        info["mix"] = f"lostwave_{style}_loop.wav"
        info["stems"] = [{"name": k, "file": f"stems/lostwave_{style}_stem_{k}.wav"} for k in stems]
        info["midi"] = f"lostwave_{style}.mid"
        info["length_samples"] = len(mix)
        import json
        (root / d / f"lostwave_{style}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        log(f"music {style:20s} {len(stems)} stems, {len(mix) / lw.SR:.1f} s")
    with open(root / "catalog.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_sfx = sum(1 for r in rows if r["category"] != "Music")
    (root / "README_PACK.txt").write_text(README.format(
        title=TITLE, line="=" * len(TITLE), n_sfx=n_sfx, n_music=len(lw.STYLES), bits=bits, bars=bars,
        sfx_lufs=loudness.SFX_LUFS, music_lufs=loudness.MUSIC_LUFS, version=lw.__version__), encoding="utf-8")
    (root / "LICENSE.txt").write_text(CC0, encoding="utf-8")
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    zpath = None
    if make_zip:
        zpath = out / f"{NAME}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(out).as_posix())
    res = {"dir": root, "zip": zpath, "files": len(rows), "sfx": n_sfx, "bytes": size,
           "zip_bytes": zpath.stat().st_size if zpath else 0, "seconds": time.time() - t0}
    log(f"-> {root}  {len(rows)} WAV, {size / 1e6:.0f} MB"
        + (f", zip {res['zip_bytes'] / 1e6:.0f} MB" if zpath else "") + f"  ({res['seconds']:.0f} s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "out" / "pack"))
    ap.add_argument("--variants", type=int, default=6, help="вариантов одиночного SFX (5-8)")
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--bits", type=int, default=24, choices=[16, 24])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="2 варианта, 4 такта, без zip")
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    if a.quick:
        build(Path(a.out), variants=2, bars=4, bits=a.bits, seed=a.seed, make_zip=False)
    else:
        build(Path(a.out), variants=a.variants, bars=a.bars, bits=a.bits, seed=a.seed, make_zip=not a.no_zip)


if __name__ == "__main__":
    main()
