"""Набор ассетов для движка: SFX с вариантами + музыка со стемами, разложенные по папкам + manifest.json.

    lostwave pack --engine ue5 --out out/pack_ue5
    lw.pack.build("godot", "out/pack_godot", presets=["footstep", "rope"], styles=["dark_ambient"])

Структура папок учитывает привычки движка:
  * ue5:   Audio/SFX/<Name>/A_<Name>_01.wav,  Audio/Music/<Style>/A_<Style>_Mix.wav + Stems/
  * godot: audio/sfx/<name>/<name>_01.wav,    audio/music/<style>/mix.wav + stems/
  * unity: Assets/Audio/SFX/<Name>/<Name>_01.wav, Assets/Audio/Music/<Style>/<Style>_Mix.wav + Stems/
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import __version__, make
from .core import SR
from .io import PathLike, write_wav
from .loudness import MUSIC_LUFS, SFX_LUFS, TP_CEIL
from .music import STYLES, compose, write_midi
from .presets import REGISTRY

LOOP_PRESETS = ("drone", "ambience")


def _pascal(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_"))


ENGINES: Dict[str, Dict[str, Callable[..., str]]] = {
    "ue5": {
        "sfx": lambda n, i: f"Audio/SFX/{_pascal(n)}/A_{_pascal(n)}_{i:02d}.wav",
        "mix": lambda s: f"Audio/Music/{_pascal(s)}/A_{_pascal(s)}_Mix.wav",
        "stem": lambda s, st: f"Audio/Music/{_pascal(s)}/Stems/A_{_pascal(s)}_{_pascal(st)}.wav",
        "json": lambda s: f"Audio/Music/{_pascal(s)}/song.json",
    },
    "godot": {
        "sfx": lambda n, i: f"audio/sfx/{n}/{n}_{i:02d}.wav",
        "mix": lambda s: f"audio/music/{s}/mix.wav",
        "stem": lambda s, st: f"audio/music/{s}/stems/{st}.wav",
        "json": lambda s: f"audio/music/{s}/song.json",
    },
    "unity": {
        "sfx": lambda n, i: f"Assets/Audio/SFX/{_pascal(n)}/{_pascal(n)}_{i:02d}.wav",
        "mix": lambda s: f"Assets/Audio/Music/{_pascal(s)}/{_pascal(s)}_Mix.wav",
        "stem": lambda s, st: f"Assets/Audio/Music/{_pascal(s)}/Stems/{_pascal(s)}_{_pascal(st)}.wav",
        "json": lambda s: f"Assets/Audio/Music/{_pascal(s)}/song.json",
    },
}
"""Шаблоны путей по движкам (POSIX-пути относительно корня набора)."""


def build(engine: str, out: PathLike, presets: Optional[Sequence[str]] = None, variants: int = 4,
          styles: Optional[Sequence[str]] = None, bars: Optional[int] = None, seed: int = 1, bits: int = 24,
          log: Optional[Callable[[str], None]] = None, lufs: bool = False) -> Dict[str, Any]:
    """Отрендерить набор для движка engine (ue5 | godot | unity) в папку out и записать manifest.json.

    presets/styles - подмножество (None - все; пустой список - ничего). variants - сколько вариантов
    одиночного SFX (seed, seed+1, ...); петли drone/ambience рендерятся в одном варианте.
    bars - длина музыки в тактах (None - по умолчанию стиля). Возвращает manifest (dict).
    lufs=True - громкость по BS.1770: SFX к loudness.SFX_LUFS (-16), музыка к MUSIC_LUFS (-18),
    true peak не выше -1 dBTP; иначе - нормализация по пику, как раньше.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine: {' | '.join(ENGINES)}")
    lay = ENGINES[engine]
    root = Path(out)
    presets = sorted(REGISTRY) if presets is None else list(presets)
    styles = list(STYLES) if styles is None else list(styles)
    for p in presets:
        if p not in REGISTRY:
            raise ValueError(f"нет пресета {p!r}")
    for s in styles:
        if s not in STYLES:
            raise ValueError(f"нет стиля {s!r}")
    say = log or (lambda _m: None)
    manifest: Dict[str, Any] = {"tool": "lostwave", "version": __version__, "engine": engine, "sample_rate": SR,
                                "bits": bits, "seed": seed, "license": "CC0-1.0", "sfx": [], "music": []}
    if lufs:
        manifest["loudness"] = {"sfx_lufs": SFX_LUFS, "music_lufs": MUSIC_LUFS, "true_peak_dbtp": TP_CEIL}
    for name in presets:
        loop = name in LOOP_PRESETS
        files: List[str] = []
        channels = 1
        for i in range(1 if loop else max(int(variants), 1)):
            x = make(name, seed=seed + i, lufs=SFX_LUFS if lufs else None)
            channels = 1 if x.ndim == 1 else x.shape[1]
            rel = lay["sfx"](name, i + 1)
            write_wav(root / rel, x, bits=bits)
            files.append(rel)
        manifest["sfx"].append({"preset": name, "loop": loop, "channels": channels, "files": files})
        say(f"sfx   {name:12s} x{len(files)}")
    for style in styles:
        song = compose(style, seed=seed, bars=bars)
        mix, stems = song.render(loop=True, lufs=MUSIC_LUFS if lufs else None)
        rel_mix = lay["mix"](style)
        write_wav(root / rel_mix, mix, bits=bits)
        stem_list = []
        for st, x in stems.items():
            rel = lay["stem"](style, st)
            write_wav(root / rel, x, bits=bits)
            stem_list.append({"name": st, "file": rel})
        info = song.info(loop=True, stems=[s["name"] for s in stem_list])
        info["stems"] = [{"name": s["name"], "file": Path(s["file"]).relative_to(Path(rel_mix).parent).as_posix()}
                         for s in stem_list]
        info["mix"] = Path(rel_mix).name
        info["length_samples"] = len(mix)
        rel_json = lay["json"](style)
        rel_mid = Path(rel_json).with_suffix(".mid").as_posix()
        write_midi(song, root / rel_mid)
        info["midi"] = Path(rel_mid).name
        (root / rel_json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["music"].append({"style": style, "bpm": song.bpm, "beats_per_bar": song.beats_per_bar,
                                  "bars": song.bars, "loop_samples": song.loop_samples, "key": song.key,
                                  "scale": song.scale.mode, "mix": rel_mix, "stems": stem_list,
                                  "song_json": rel_json, "midi": rel_mid})
        say(f"music {style:18s} {len(stem_list)} стемов, {song.loop_samples / SR:.1f} с")
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
