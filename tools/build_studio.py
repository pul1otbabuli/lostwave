"""Собрать данные для браузерной студии docs/studio/ (Pyodide): исходники lostwave в zip и presets.json
(параметры пресетов из сигнатур + подсказки для интерфейса: диапазоны слайдеров, варианты выбора).

    python tools/build_studio.py                 # -> docs/studio/lostwave.zip, docs/studio/presets.json
    python tools/build_studio.py --out out/studio

Страница (index.html, studio.js, worker.js) написана руками и лежит в docs/studio/. Python работает в браузере
через Pyodide (numpy и scipy из его CDN), звук считает тот же код, что и `pip install lostwave`.
Зависимостей кроме самого lostwave нет (описания берутся из tools/build_demo.py разбором исходника).
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lostwave as lw  # noqa: E402
from lostwave.music.compose import STYLE_DEFAULTS  # noqa: E402

VOICES = ["male", "female", "child", "old", "creature"]
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# варианты строковых параметров: (пресет или "*", параметр) -> список
CHOICES: Dict[Tuple[str, str], list] = {
    ("footstep", "surface"): ["concrete", "wood", "metal", "gravel"],
    ("footstep", "style"): ["modal", "classic"],
    ("scrape", "surface"): ["metal", "stone"],
    ("scrape", "style"): ["modal", "classic"],
    ("breath", "style"): ["natural", "classic"],
    ("rope", "style"): ["pull", "sway"],
    ("hit", "style"): ["foley", "classic"],
    ("gunshot", "style"): ["real", "classic"],
    ("typewriter", "style"): ["mechanical", "classic"],
    ("relay", "style"): ["small", "classic"],
    ("vinyl_crackle", "style"): ["record", "classic"],
    ("rope", "material"): ["wood", "metal"],
    ("crt_whine", "standard"): ["pal", "ntsc"],
    ("distant_siren", "kind"): ["wail", "yelp"],
    ("speech", "voice"): VOICES,
    ("speech", "mood"): ["calm", "angry", "scared", "sad", "pray", "mumble"],
    ("humming", "voice"): VOICES,
    ("humming", "style"): ["hum", "folk", "classical", "chant"],
    ("humming", "key"): NOTES,
    ("fluorescent", "mains"): [50.0, 60.0],
    ("vinyl_crackle", "rpm"): [33.33, 45.0, 78.0],
    ("ui_click", "kind"): ["tap", "tick", "toggle_on", "toggle_off", "key"],
    ("ui_click", "material"): ["plastic", "wood", "glass", "metal", "soft", "pop", "synthetic"],
    ("explosion", "kind"): ["blast", "firecracker"],
    ("notify", "kind"): ["message", "success", "error", "warning", "reminder"],
    ("notify", "tone"): ["glass", "marimba", "soft", "retro"],
    ("jump", "style"): ["retro", "cartoon", "soft"],
    ("coin", "style"): ["retro", "pulse", "arpeggio", "chime"],
    ("powerup", "style"): ["retro", "magic", "sparkle"],
    ("hit", "kind"): ["punch", "sword", "blunt", "retro"],
    ("laser", "style"): ["retro", "blaster", "zap"],
    ("gunshot", "kind"): ["pistol", "rifle", "shotgun"],
    ("jingle", "kind"): ["win", "levelup", "lose", "gameover", "start", "secret", "doom"],
    ("jingle", "style"): ["retro", "bright", "dark"],
    ("rain", "surface"): ["street", "leaves", "roof", "window", "water"],
    ("fire", "size"): ["candle", "campfire", "bonfire"],
    ("water", "kind"): ["stream", "waves", "drip", "bubbles", "boil"],
}
# числовые диапазоны: (min, max, step) по имени параметра; (пресет, параметр) - уточнение
RANGES: Dict[Any, Tuple[float, float, float]] = {
    "dur": (0.3, 30.0, 0.1),
    "f0": (40.0, 1200.0, 1.0),
    "pitch": (50.0, 2000.0, 1.0),
    "root": (20.0, 200.0, 0.1),
    "bpm": (30.0, 180.0, 1.0),
    "per_min": (4.0, 40.0, 1.0),
    "wpm": (10.0, 120.0, 1.0),
    "interval": (0.05, 2.0, 0.01),
    "size": (0.2, 3.0, 0.05),
    "weight": (0.2, 2.0, 0.05),
    "clicks": (1, 20, 1),
    "stations": (1, 8, 1),
    "voices": (1, 8, 1),
    "lang": (0, 99, 1),
    ("stinger", "pitch"): (100.0, 2000.0, 1.0),
    ("gunshot", "echo"): (0.0, 3.0, 0.01),
    ("relay", "size"): (0.2, 2.0, 0.05),
    "tempo": (0.5, 2.0, 0.05),
    **{(p, "pitch"): (0.5, 2.0, 0.01) for p in ("ui_click", "notify", "jump", "coin", "laser", "powerup")},
    ("numbers_station", "pitch"): (0.25, 3.0, 0.01),
    "caliber": (0.3, 3.0, 0.05),
    ("fire", "roar"): (0.0, 8.0, 0.1),
    ("fire", "crackle"): (0.0, 4.0, 0.05),
    ("water", "period"): (4.0, 20.0, 0.5),
    ("laser", "dur"): (0.1, 1.5, 0.01),
    ("powerup", "dur"): (0.2, 3.0, 0.05),
    ("whoosh", "dur"): (0.2, 3.0, 0.05),
    ("explosion", "dur"): (1.0, 10.0, 0.1),
}
UNIT = (0.0, 1.0, 0.01)
# длительность по умолчанию в студии короче, чем в библиотеке: в браузере (Pyodide) звук считается в разы
# медленнее, а чтобы послушать, хватает нескольких секунд. Ползунок dur по-прежнему до 30 с.
STUDIO_DUR: Dict[str, float] = {"ambience": 5.0, "rain": 5.0, "fire": 5.0, "water": 5.0, "wind": 5.0,
                                "drone": 6.0, "distant_siren": 8.0, "humming": 6.0, "vinyl_crackle": 5.0,
                                "heartbeat": 5.0, "radio_tuning": 6.0, "bell": 5.0,
                                "numbers_station": 8.0}


def _literal(src: str, name: str) -> Dict[str, str]:
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    return {}


def _texts() -> Tuple[Dict[str, str], Dict[str, str]]:
    src = (ROOT / "tools" / "build_demo.py").read_text(encoding="utf-8")
    return _literal(src, "EN_SFX"), _literal(src, "EN_STYLES")


def param_spec(preset: str, name: str, default: Any) -> Dict[str, Any]:
    """Описание одного параметра для интерфейса: select | bool | range."""
    ch = CHOICES.get((preset, name))
    if ch is not None:
        if default not in ch:
            raise ValueError(f"{preset}.{name}: значение по умолчанию {default!r} не среди вариантов {ch}")
        return {"name": name, "kind": "select", "default": default, "choices": ch}
    if isinstance(default, bool):
        return {"name": name, "kind": "bool", "default": default}
    if isinstance(default, str):
        raise ValueError(f"{preset}.{name}: строковый параметр без списка вариантов в CHOICES")
    if isinstance(default, (int, float)):
        lo, hi, step = RANGES.get((preset, name)) or RANGES.get(name) or (UNIT if 0 <= default <= 1 else
                                                                          (0.0, max(1.0, default * 3), 0.01))
        if not lo <= default <= hi:
            raise ValueError(f"{preset}.{name}: значение по умолчанию {default} вне диапазона {lo}..{hi}")
        return {"name": name, "kind": "range", "default": default, "min": lo, "max": hi, "step": step,
                "int": isinstance(default, int)}
    raise ValueError(f"{preset}.{name}: неподдерживаемый тип {type(default).__name__}")


def presets_json() -> Dict[str, Any]:
    en_sfx, en_styles = _texts()
    sfx = {}
    for name in sorted(lw.REGISTRY):
        fn = lw.REGISTRY[name]
        params = [param_spec(name, p.name, STUDIO_DUR.get(name, p.default) if p.name == "dur" else p.default)
                  for p in inspect.signature(fn).parameters.values()
                  if p.name != "seed" and p.default is not inspect.Parameter.empty]
        doc = (fn.__doc__ or "").strip().splitlines()[0]
        sfx[name] = {"description": en_sfx.get(name, doc), "params": params}
    styles = {}
    for name in lw.STYLES:
        d = STYLE_DEFAULTS.get(name, {})
        styles[name] = {"description": en_styles.get(name, ""), "bars": int(d.get("bars", 16)),
                        "bpm": d.get("bpm"), "key": d.get("key"),
                        "beats_per_bar": int(d.get("beats_per_bar", 4))}
    return {"version": lw.__version__, "sample_rate": lw.SR, "sfx": sfx, "styles": styles, "voices": VOICES}


def build(out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    pkg = ROOT / "lostwave"
    files = sorted(p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts)
    with zipfile.ZipFile(out / "lostwave.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    data = presets_json()
    (out / "presets.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"zip": out / "lostwave.zip", "files": len(files), "bytes": (out / "lostwave.zip").stat().st_size,
            "presets": len(data["sfx"]), "styles": len(data["styles"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "studio"))
    r = build(Path(ap.parse_args().out))
    print(f"-> {r['zip']}  {r['files']} files, {r['bytes'] / 1024:.0f} KB; {r['presets']} presets, "
          f"{r['styles']} styles")


if __name__ == "__main__":
    main()
