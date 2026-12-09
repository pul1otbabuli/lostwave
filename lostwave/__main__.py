"""CLI:
  python -m lostwave list
  python -m lostwave render rope -o out/rope.wav --seed 3 --set material=metal --set dur=2
  python -m lostwave variants footstep -o out/steps -n 8 --set surface=wood
  python -m lostwave all -o out/ -n 3
  python -m lostwave check
  python -m lostwave styles
  python -m lostwave song dark_ambient -o out/ambient --seed 3 --bars 16 --key A --scale phrygian --stems
  python -m lostwave pack --engine ue5 --out out/pack_ue5 --variants 6
  python -m lostwave design my_sound.json -o out/my_sound.wav -n 4     # звук из слоёв (см. docs/design.md)
  python -m lostwave design --example crate_drop -o out/door.wav
  python -m lostwave design --help-spec
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import REGISTRY, loudness, make
from .core import SR, peak_db, rms_db
from .io import write_wav
from .music import STYLE_DEFAULTS, STYLES, compose
from .music.theory import SCALES


def _parse_value(v: str) -> Any:
    low = v.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def _parse_sets(items: Optional[List[str]]) -> Dict[str, Any]:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise SystemExit(f"--set ожидает key=value, получено {it!r}")
        out[k.strip()] = _parse_value(v)
    return out


def cmd_list(_: argparse.Namespace) -> None:
    for name, fn in sorted(REGISTRY.items()):
        sig = inspect.signature(fn)
        params = ", ".join(f"{p.name}={p.default!r}" for p in sig.parameters.values() if p.name != "seed")
        doc = (fn.__doc__ or "").strip().splitlines()[0]
        print(f"{name:13s} {doc}\n{'':13s} ({params})\n")


def cmd_render(a: argparse.Namespace) -> None:
    t0 = time.time()
    x = make(a.name, seed=a.seed, lufs=a.lufs, **_parse_sets(a.set))
    p = write_wav(a.output or f"{a.name}.wav", x, bits=a.bits, sr=a.sr)
    print(f"{p}  {len(x) / SR:.2f}s  peak {peak_db(x):.1f} dB  rms {rms_db(x):.1f} dB  "
          f"{loudness.lufs(x):.1f} LUFS  ({time.time() - t0:.1f}s)")


def cmd_variants(a: argparse.Namespace) -> None:
    params = _parse_sets(a.set)
    out = Path(a.output or f"out/{a.name}")
    for i in range(a.n):
        x = make(a.name, seed=a.seed + i, lufs=a.lufs, **params)
        print(write_wav(out / f"{a.name}_{i + 1:02d}.wav", x, bits=a.bits, sr=a.sr))


def cmd_all(a: argparse.Namespace) -> None:
    for name in sorted(REGISTRY):
        n = 1 if name in ("drone", "ambience") else a.n
        for i in range(n):
            x = make(name, seed=a.seed + i, lufs=a.lufs)
            write_wav(Path(a.output or "out") / name / f"{name}_{i + 1:02d}.wav", x, bits=a.bits, sr=a.sr)
        print("ok", name, n)


def cmd_check(_: argparse.Namespace) -> None:
    bad = 0
    print(f"{'preset':13s} {'sec':>6s} {'peak dB':>8s} {'rms dB':>8s}  status")
    for name in sorted(REGISTRY):
        x = make(name, seed=1)
        ok = bool(np.all(np.isfinite(x))) and peak_db(x) <= 0.0 and rms_db(x) > -50 and len(x) > 100
        bad += not ok
        print(f"{name:13s} {len(x) / SR:6.2f} {peak_db(x):8.1f} {rms_db(x):8.1f}  {'OK' if ok else 'FAIL'}")
    sys.exit(1 if bad else 0)


def cmd_styles(_: argparse.Namespace) -> None:
    for name, fn in STYLES.items():
        d = STYLE_DEFAULTS[name]
        doc = " ".join((fn.__doc__ or "").split())
        print(f"{name:18s} {d['bpm']:>4} bpm  {d['beats_per_bar']}/4  {d['bars']:>2} тактов  "
              f"{d['key']} {d['scale']}\n{'':18s} {doc}\n")


def cmd_song(a: argparse.Namespace) -> None:
    t0 = time.time()
    extra = _parse_sets(a.set)
    if a.vocal:
        extra.update(vocal=a.vocal, vocal_style=a.vocal_style)
        if a.lang is not None:
            extra["lang"] = a.lang
    song = compose(a.style, seed=a.seed, bars=a.bars, bpm=a.bpm, key=a.key, scale=a.scale, **extra)
    info = song.export(a.output or f"out/{a.style}", loop=a.loop, stems=a.stems, bits=a.bits,
                       lufs=a.lufs, midi=a.midi)
    print(json.dumps({k: info[k] for k in ("style", "seed", "bpm", "bars", "beats_per_bar", "key", "scale",
                                           "loop", "loop_samples", "length_samples")}, ensure_ascii=False))
    print(f"-> {Path(a.output or f'out/{a.style}')}  ({time.time() - t0:.1f}s)")


def _csv(v: Optional[str]) -> Optional[List[str]]:
    if v is None:
        return None
    return [x.strip() for x in v.split(",") if x.strip()]


def cmd_pack(a: argparse.Namespace) -> None:
    from .pack import build
    t0 = time.time()
    m = build(a.engine, a.out, presets=_csv(a.presets), variants=a.variants, styles=_csv(a.styles), bars=a.bars,
              seed=a.seed, bits=a.bits, log=print, lufs=a.lufs)
    print(f"-> {Path(a.out) / 'manifest.json'}  ({len(m['sfx'])} SFX, {len(m['music'])} треков, "
          f"{time.time() - t0:.1f}s)")


def cmd_say(a: argparse.Namespace) -> None:
    from . import voice
    t0 = time.time()
    if a.text:
        x = voice.speak(" ".join(a.text), voice=a.voice, mood=a.mood, seed=a.seed, pitch=a.pitch, rate=a.rate,
                        muffle=a.muffle, room=a.room, whisper=a.whisper)
    else:
        x = voice.babble(seed=a.seed, dur=a.dur, lang=a.lang, voice=a.voice, mood=a.mood, pitch=a.pitch,
                         rate=a.rate, muffle=a.muffle, room=a.room, whisper=a.whisper)
    if a.lufs is not None:
        x = loudness.normalize(x, a.lufs)
    p = write_wav(a.output or "say.wav", x, bits=a.bits)
    print(f"{p}  {len(x) / SR:.2f}s  ({time.time() - t0:.1f}s)")


def cmd_mcp(a: argparse.Namespace) -> None:
    from .mcp import serve
    for stream, kw in ((sys.stdin, {}), (sys.stdout, {"newline": "\n"})):
        try:
            stream.reconfigure(encoding="utf-8", **kw)
        except (AttributeError, ValueError):
            pass
    serve(Path(a.out))


def cmd_design(a: argparse.Namespace) -> None:
    from .designer import EXAMPLES, HELP, DesignError, design, load
    if a.help_spec:
        print(HELP)
        print("examples: " + ", ".join(EXAMPLES))
        return
    if a.example:
        if a.example not in EXAMPLES:
            raise SystemExit(f"нет примера {a.example!r}; есть: {', '.join(EXAMPLES)}")
        spec = EXAMPLES[a.example]
        if a.print:
            print(json.dumps(spec, ensure_ascii=False, indent=1))
            return
    elif a.spec:
        spec = load(a.spec)
    else:
        raise SystemExit("нужен файл описания (или строка JSON), --example NAME или --help-spec")
    stem = a.example or (Path(a.spec).stem if a.spec and not a.spec.lstrip().startswith("{") else "design")
    for i in range(a.n):
        t0 = time.time()
        try:
            x = design(spec, seed=a.seed + i)
        except DesignError as e:
            raise SystemExit(f"ошибка в описании: {e}") from e
        if a.lufs is not None:
            x = loudness.normalize(x, a.lufs, loop=bool(spec.get("loop", False)))
        out = a.output or f"{stem}.wav"
        if a.n > 1:
            out = str(Path(out).with_name(f"{Path(out).stem}_{i + 1:02d}{Path(out).suffix or '.wav'}"))
        p = write_wav(out, x, bits=a.bits, sr=a.sr)
        print(f"{p}  {len(x) / SR:.2f}s  peak {peak_db(x):.1f} dB  {loudness.lufs(x):.1f} LUFS  "
              f"({time.time() - t0:.1f}s)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lostwave", description="Процедурный звук и музыка для игр (48 кГц).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="пресеты SFX и их параметры").set_defaults(fn=cmd_list)
    sub.add_parser("check", help="самопроверка пресетов").set_defaults(fn=cmd_check)
    sub.add_parser("styles", help="музыкальные стили").set_defaults(fn=cmd_styles)
    for nm, fn in (("render", cmd_render), ("variants", cmd_variants), ("all", cmd_all)):
        p = sub.add_parser(nm)
        if nm != "all":
            p.add_argument("name", choices=sorted(REGISTRY))
            p.add_argument("--set", action="append", help="параметр пресета: key=value")
        if nm != "render":
            p.add_argument("-n", type=int, default=4, help="сколько вариантов")
        p.add_argument("-o", "--output")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--bits", type=int, default=24, choices=[16, 24, 32])
        p.add_argument("--sr", type=int, default=SR, help="частота файла (ресемплинг из 48000)")
        p.add_argument("--lufs", type=float, nargs="?", const=loudness.SFX_LUFS, default=None, metavar="LUFS",
                       help=f"громкость по BS.1770 вместо пика (без числа: {loudness.SFX_LUFS:g}), true peak -1 dBTP")
        p.set_defaults(fn=fn)
    p = sub.add_parser("design", help="собрать звук из слоёв по описанию JSON (lw.design)")
    p.add_argument("spec", nargs="?", help="файл .json или строка JSON с описанием")
    p.add_argument("--example", help="взять готовый пример (список: --help-spec)")
    p.add_argument("--print", action="store_true", help="с --example: напечатать его JSON для правки")
    p.add_argument("--help-spec", action="store_true", help="справка по формату описания")
    p.add_argument("-n", type=int, default=1, help="сколько вариантов (seed, seed+1, ...)")
    p.add_argument("-o", "--output")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bits", type=int, default=24, choices=[16, 24, 32])
    p.add_argument("--sr", type=int, default=SR)
    p.add_argument("--lufs", type=float, nargs="?", const=loudness.SFX_LUFS, default=None, metavar="LUFS")
    p.set_defaults(fn=cmd_design)
    p = sub.add_parser("song", help="сочинить музыку в стиле")
    p.add_argument("style", choices=list(STYLES))
    p.add_argument("-o", "--output")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bars", type=int)
    p.add_argument("--bpm", type=float)
    p.add_argument("--key")
    p.add_argument("--scale", choices=list(SCALES))
    p.add_argument("--stems", action="store_true", help="писать стемы stems/*.wav")
    p.add_argument("--midi", action="store_true", help="писать song.mid (ноты, дорожка на каждый стем)")
    p.add_argument("--vocal", choices=["female", "male", "child", "old", "creature"],
                   help="голос поёт мелодию на выдуманном языке (у ballad по умолчанию female)")
    p.add_argument("--vocal-style", default="folk", choices=["folk", "classical", "hum", "chant"])
    p.add_argument("--lang", type=int, help="номер выдуманного языка (по умолчанию = seed)")
    p.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True,
                   help="бесшовная петля (по умолчанию) или --no-loop - с хвостом")
    p.add_argument("--bits", type=int, default=24, choices=[16, 24, 32])
    p.add_argument("--set", action="append", help="параметр стиля: key=value")
    p.add_argument("--lufs", type=float, nargs="?", const=loudness.MUSIC_LUFS, default=None, metavar="LUFS",
                   help=f"громкость микса по BS.1770 (без числа: {loudness.MUSIC_LUFS:g}), true peak -1 dBTP")
    p.set_defaults(fn=cmd_song)
    p = sub.add_parser("pack", help="набор ассетов для движка + manifest.json")
    p.add_argument("--engine", required=True, choices=["ue5", "godot", "unity"])
    p.add_argument("--out", required=True)
    p.add_argument("--presets", help="через запятую (по умолчанию все); пустая строка - без SFX")
    p.add_argument("--styles", help="через запятую (по умолчанию все); пустая строка - без музыки")
    p.add_argument("--variants", type=int, default=4, help="вариантов одиночного SFX")
    p.add_argument("--bars", type=int, help="длина музыки в тактах")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bits", type=int, default=24, choices=[16, 24, 32])
    p.add_argument("--lufs", action="store_true", help="громкость по BS.1770: SFX -16, музыка -18 LUFS")
    p.set_defaults(fn=cmd_pack)
    p = sub.add_parser("say", help="речь на выдуманном языке: свой текст латиницей или сгенерированный")
    p.add_argument("text", nargs="*", help='например "ka-li mo, tena ru?" (без текста - язык --lang, --dur с)')
    p.add_argument("-o", "--output")
    p.add_argument("--voice", default="male", choices=["male", "female", "child", "old", "creature"])
    p.add_argument("--mood", default="calm", choices=["calm", "angry", "scared", "sad", "pray", "mumble"])
    p.add_argument("--lang", type=int, default=0)
    p.add_argument("--dur", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pitch", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--muffle", type=float, default=0.0, help="0..1: за стеной")
    p.add_argument("--room", type=float, default=0.15)
    p.add_argument("--whisper", action="store_true")
    p.add_argument("--lufs", type=float, nargs="?", const=loudness.SFX_LUFS, default=None)
    p.add_argument("--bits", type=int, default=24, choices=[16, 24, 32])
    p.set_defaults(fn=cmd_say)
    p = sub.add_parser("mcp", help="MCP-сервер (stdio) для ИИ-агентов: list_presets, render_sfx, compose_song, pack")
    p.add_argument("--out", default="lostwave_out", help="корень, внутри которого сервер пишет файлы")
    p.set_defaults(fn=cmd_mcp)
    return ap


def _utf8_console() -> None:
    """Консоль Windows по умолчанию в cp1252/cp866: без этого русский вывод падает с UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[List[str]] = None) -> None:
    _utf8_console()
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
