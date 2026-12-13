"""Конструктор звука: любой SFX описывается слоями (JSON-совместимый dict), без кода.

    lw.design({"layers": [
        {"type": "hit", "material": "wood", "size": 1.5},
        {"type": "noise", "color": "pink", "dur": 0.4, "env": {"attack": 0.01, "decay": 0.1},
         "filter": {"kind": "bandpass", "freq": [[0, 3000], [0.4, 400]], "q": 1.2}},
    ]}, seed=1)

Описание одно и то же для Python, CLI (``lostwave design spec.json``) и MCP (инструмент ``design_sfx``), поэтому
ИИ-агент может собрать звук, для которого нет пресета. Полная справка: ``docs/design.md`` и ``HELP`` ниже.

Детерминизм: у каждого слоя свой генератор, выведенный из (seed, номер слоя, seed слоя). Правка одного слоя
не меняет звучание остальных - удобно доводить звук по шагам.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from . import env, osc
from .core import SR, Canvas, Seed, Signal, fade, loopable, n_of, normalize, pan, rng_from, t_axis, trim_tail
from .fx import bitcrush, dc_block, delay, filt, reverb, sat
from .presets import REGISTRY, _contact, _excite, _modal_ir

HELP = """\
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
"""

_COMMON = {"type", "at", "dur", "gain_db", "env", "filter", "drive", "crush", "pan", "reverse", "seed", "name_"}
_KEYS = {
    "noise": {"color"},
    "tone": {"wave", "freq", "pw", "unison", "spread", "vibrato", "fm", "harmonics"},
    "hit": {"material", "size", "hardness", "ring", "pitch", "bounces", "rattle"},
    "crackle": {"rate", "tone", "sharpness", "var"},
    "preset": {"name", "params"},
}
_SPEC_KEYS = {"layers", "dur", "fx", "peak_db", "loop", "seed", "name", "description"}
_FX_KEYS = {"filter", "drive", "crush", "delay", "reverb"}
_FILTER_KINDS = ("lowpass", "highpass", "bandpass", "notch", "peak", "lowshelf", "highshelf")
# Материал - вариация модели пресета impact (одобрен на слух): плотный набор мод в широкой полосе, низкие громче
# и дольше, щелчок контакта в начале, мелкие вторичные удары (дребезг).
# (нижняя частота при size=1, верхняя, число мод, затухание на 100 Гц, наклон затухания, звон выше 300 Гц,
#  наклон громкости по частоте, длительность контакта, громкость щелчка)
_MATERIALS = {
    "wood": (60.0, 6000.0, 40, 0.12, -0.55, 0.0, -0.28, 0.0015, 0.15),
    "metal": (80.0, 9000.0, 28, 0.25, -0.35, 6.0, -0.15, 0.0005, 0.08),
    # стекло и керамика: немного высоких мод, гаснут за десятые доли секунды, громкий щелчок.
    # (С долгим «металлическим» звоном и низом от 300 Гц они звучали как колокол или таз - забраковано на слух.)
    "glass": (1800.0, 12000.0, 10, 0.67, -0.5, 0.0, 0.0, 0.0002, 0.25),
    "plastic": (150.0, 7000.0, 34, 0.06, -0.5, 0.0, -0.2, 0.0008, 0.2),
    "stone": (50.0, 5000.0, 44, 0.08, -0.7, 0.0, -0.35, 0.001, 0.2),
    "skin": (40.0, 1500.0, 24, 0.08, -0.6, 0.0, -0.5, 0.005, 0.0),
    "ceramic": (1200.0, 9000.0, 12, 0.35, -0.5, 0.0, -0.1, 0.0003, 0.3),
}


class DesignError(ValueError):
    """Ошибка в описании звука: сообщение говорит, где именно (layers[2].filter.kind ...)."""


# ------------------------------------------------------------------ разбор описания
def load(spec: Union[Dict[str, Any], str, Path]) -> Dict[str, Any]:
    """dict, строка JSON или путь к .json -> dict."""
    if isinstance(spec, dict):
        return spec
    if isinstance(spec, Path) or (isinstance(spec, str) and not spec.lstrip().startswith("{")):
        return json.loads(Path(spec).read_text(encoding="utf-8"))
    try:
        return json.loads(spec)
    except json.JSONDecodeError as e:
        raise DesignError(f"spec: не JSON ({e})") from e


def _num(v: Any, where: str, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DesignError(f"{where}: нужно число, а не {v!r}")
    v = float(v)
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        rng = f" ({lo}..{hi})" if lo is not None or hi is not None else ""
        raise DesignError(f"{where}: {v} вне допустимого{rng}")
    return v


def _check_keys(d: Dict[str, Any], allowed: set, where: str) -> None:
    extra = sorted(set(d) - allowed)
    if extra:
        raise DesignError(f"{where}: неизвестные ключи {extra}; можно: {sorted(allowed)}")


def _freq_value(v: Any, where: str) -> float:
    if isinstance(v, str):
        from .music.theory import hz
        try:
            return hz(v)
        except Exception as e:      # noqa: BLE001  (любой разбор имени ноты)
            raise DesignError(f"{where}: не нота {v!r} (пример: 'A4', 'C#3')") from e
    return _num(v, where, 1.0, SR * 0.45)


def curve(v: Any, dur: float, where: str, log: bool = False, lo: Optional[float] = None,
          hi: Optional[float] = None) -> Union[float, Signal]:
    """Число или [[t, v], ...] -> число или массив длины n_of(dur). log=True - интерполяция по октавам."""
    if not isinstance(v, (list, tuple)):
        return _freq_value(v, where) if log else _num(v, where, lo, hi)
    if not v:
        raise DesignError(f"{where}: пустой список точек")
    pts = []
    for i, p in enumerate(v):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise DesignError(f"{where}[{i}]: точка должна быть [время, значение]")
        t = _num(p[0], f"{where}[{i}][0]", 0.0)
        val = _freq_value(p[1], f"{where}[{i}][1]") if log else _num(p[1], f"{where}[{i}][1]", lo, hi)
        pts.append((t, val))
    pts.sort(key=lambda p: p[0])
    ts = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    tt = t_axis(n_of(dur))
    if log:
        return np.exp2(np.interp(tt, ts, np.log2(vs)))
    return np.interp(tt, ts, vs)


def _envelope(v: Any, dur: float, where: str) -> Signal:
    n = n_of(dur)
    if v is None:
        return np.ones(n)
    if isinstance(v, (list, tuple)):
        return np.clip(np.asarray(curve(v, dur, where, lo=0.0), dtype=float) * np.ones(n), 0.0, None)
    if not isinstance(v, dict):
        raise DesignError(f"{where}: env - это {{attack, hold, decay}}, {{adsr: [a, d, s, r]}} или [[t, v], ...]")
    if "adsr" in v:
        _check_keys(v, {"adsr"}, where)
        a = v["adsr"]
        if not isinstance(a, (list, tuple)) or len(a) != 4:
            raise DesignError(f"{where}.adsr: нужно [attack, decay, sustain, release]")
        a = [_num(x, f"{where}.adsr[{i}]", 0.0) for i, x in enumerate(a)]
        return env.adsr(dur, max(a[0], 1e-4), max(a[1], 1e-4), min(a[2], 1.0), max(a[3], 1e-4))
    _check_keys(v, {"attack", "hold", "decay"}, where)
    att = max(_num(v.get("attack", 0.002), f"{where}.attack", 0.0), 1e-4)
    hold = _num(v.get("hold", 0.0), f"{where}.hold", 0.0)
    t = t_axis(n)
    e = np.clip(t / att, 0.0, 1.0)
    if "decay" in v:
        tau = max(_num(v["decay"], f"{where}.decay", 0.0), 1e-4)
        e = e * np.exp(-np.clip(t - att - hold, 0.0, None) / tau)
    return e


# ------------------------------------------------------------------ источники
def _src_noise(L: Dict[str, Any], dur: float, rng, where: str) -> Signal:
    color = L.get("color", "white")
    if color not in ("white", "pink", "brown"):
        raise DesignError(f"{where}.color: white | pink | brown")
    return osc.noise(dur, color, rng)


def _src_tone(L: Dict[str, Any], dur: float, rng, where: str) -> Signal:
    wave = L.get("wave", "sine")
    if wave not in ("sine", "saw", "square", "tri"):
        raise DesignError(f"{where}.wave: sine | saw | square | tri")
    f = curve(L.get("freq", 440.0), dur, f"{where}.freq", log=True)
    if "vibrato" in L:
        vb = L["vibrato"]
        if not isinstance(vb, dict):
            raise DesignError(f"{where}.vibrato: {{rate: Гц, depth: полутона}}")
        _check_keys(vb, {"rate", "depth"}, f"{where}.vibrato")
        rate = _num(vb.get("rate", 5.0), f"{where}.vibrato.rate", 0.0, 40.0)
        depth = _num(vb.get("depth", 0.3), f"{where}.vibrato.depth", 0.0, 12.0)
        f = f * 2 ** (depth / 12 * env.lfo(dur, rate))
    unison = int(_num(L.get("unison", 1), f"{where}.unison", 1, 16))
    spread = _num(L.get("spread", 12.0), f"{where}.spread", 0.0, 200.0)
    harm = L.get("harmonics")
    out = np.zeros(n_of(dur))
    for k in range(unison):
        det = 0.0 if unison == 1 else spread * (k / (unison - 1) - 0.5)
        fk = f * 2 ** (det / 1200)
        if harm is not None:
            if not isinstance(harm, (list, tuple)) or not harm:
                raise DesignError(f"{where}.harmonics: список громкостей гармоник [1, 0.5, 0.2, ...]")
            amps = [_num(a, f"{where}.harmonics[{i}]", 0.0) for i, a in enumerate(harm)]
            x = osc.additive([fk * (i + 1) for i in range(len(amps))], amps, dur, rng)
        elif "fm" in L:
            fmd = L["fm"]
            if not isinstance(fmd, dict):
                raise DesignError(f"{where}.fm: {{ratio, index}}")
            _check_keys(fmd, {"ratio", "index"}, f"{where}.fm")
            x = osc.fm(fk, _num(fmd.get("ratio", 2.0), f"{where}.fm.ratio", 0.01, 32.0),
                       curve(fmd.get("index", 2.0), dur, f"{where}.fm.index", lo=0.0, hi=100.0), dur, rng)
        elif wave == "sine":
            x = osc.sine(fk, dur, rng)
        elif wave == "saw":
            x = osc.saw(fk, dur, rng)
        elif wave == "tri":
            x = osc.tri(fk, dur, rng)
        else:
            x = osc.square(fk, dur, pw=curve(L.get("pw", 0.5), dur, f"{where}.pw", lo=0.02, hi=0.98), rng=rng)
        out += x
    return out / unison ** 0.5


def _src_hit(L: Dict[str, Any], dur: float, rng, where: str) -> Signal:
    mat = L.get("material", "wood")
    if mat not in _MATERIALS:
        raise DesignError(f"{where}.material: {' | '.join(_MATERIALS)}")
    size = _num(L.get("size", 1.0), f"{where}.size", 0.05, 20.0)
    hard = _num(L.get("hardness", 0.5), f"{where}.hardness", 0.0, 1.0)
    ring = _num(L.get("ring", 1.0), f"{where}.ring", 0.05, 10.0)
    pitch = _num(L.get("pitch", 1.0), f"{where}.pitch", 0.1, 10.0)
    bounces = int(_num(L.get("bounces", 0), f"{where}.bounces", 0, 30))
    rattle = _num(L.get("rattle", 0.3), f"{where}.rattle", 0.0, 1.0)
    lo, hi, nm, tau100, slope, metal_ring, tilt, tc, click = _MATERIALS[mat]
    lo_f = lo * pitch / size ** 0.5
    freqs = np.exp(rng.uniform(np.log(lo_f), np.log(max(hi * pitch, lo_f * 2)), nm))
    freqs = np.minimum(freqs, SR * 0.44)
    taus = tau100 * size ** 0.6 * (freqs / 100) ** slope * rng.uniform(0.6, 1.4, nm)
    taus = np.clip(taus * (1 + metal_ring * (freqs > 300)) * ring, 0.004, 4.0)
    amps = rng.uniform(0.3, 1.0, nm) * (freqs / 150) ** tilt
    n = n_of(dur)
    exc = np.zeros(n)
    tcont = tc * (1.6 - 1.2 * hard) * size ** 0.5

    def strike(t: float, amp: float, tcc: float) -> None:
        h = _contact(tcc) * amp
        i = n_of(t)
        if i < n:
            exc[i: i + len(h)] += h[: n - i]

    t, amp, gap = 0.0, 1.0, 0.18 * size ** 0.5
    for _ in range(bounces + 1):           # подскоки: всё чаще и тише
        strike(t, amp, tcont)
        t += gap * float(rng.uniform(0.85, 1.1))
        gap *= 0.62
        amp *= 0.55
    for _ in range(int(round(rattle * 10))):   # дребезг: мелкие вторичные удары, как у impact
        strike(float(rng.uniform(0.012, 0.22)) * size ** 0.5, float(rng.uniform(0.04, 0.2)),
               float(rng.uniform(0.0006, 0.002)))
    x = _excite(exc, _modal_ir(freqs, taus, amps, rng))
    if click > 0:                          # щелчок контакта поверх тела (жёсткие тела - громче)
        m = n_of(0.01)
        cr = filt(osc.noise(0.01, "white", rng) * env.perc(0.01, 0.0003, 0.0025), "highpass", 2000)
        x[:m] += click * (0.5 + hard) * cr[: min(m, n)] * np.max(np.abs(x)) / (np.max(np.abs(cr)) + 1e-12)
    return filt(x, "highpass", 28)


def _src_crackle(L: Dict[str, Any], dur: float, rng, where: str) -> Signal:
    n = n_of(dur)
    rate = np.asarray(curve(L.get("rate", 20.0), dur, f"{where}.rate", lo=0.0, hi=20000.0)) * np.ones(n)
    tone = _num(L.get("tone", 3000.0), f"{where}.tone", 50.0, SR * 0.45)
    sharp = _num(L.get("sharpness", 0.5), f"{where}.sharpness", 0.0, 1.0)
    var = _num(L.get("var", 0.8), f"{where}.var", 0.0, 2.0)
    hits = (rng.random(n) < rate / SR) * np.exp(rng.normal(0.0, var, n))
    tau = 0.004 * (1.0 - 0.9 * sharp) + 0.0002
    m = n_of(tau * 6)
    click = filt(osc.noise(m / SR, "white", rng), "bandpass", tone, q=0.8 + 2.0 * (1 - sharp))
    click *= np.exp(-t_axis(m) / tau)
    from scipy.signal import fftconvolve
    return fftconvolve(hits, click)[:n]


def _src_preset(L: Dict[str, Any], rng, where: str) -> Signal:
    name = L.get("name")
    if name not in REGISTRY:
        raise DesignError(f"{where}.name: нет пресета {name!r}; есть: {', '.join(sorted(REGISTRY))}")
    params = L.get("params", {})
    if not isinstance(params, dict):
        raise DesignError(f"{where}.params: нужен объект параметров пресета")
    try:
        return np.asarray(REGISTRY[name](seed=int(rng.integers(1 << 31)), **params), dtype=float)
    except (TypeError, ValueError) as e:
        raise DesignError(f"{where}: {name}: {e}") from e


_DEFAULT_DUR = {"noise": 0.5, "tone": 0.5, "hit": 1.5, "crackle": 1.0}


# ------------------------------------------------------------------ обработка
def _filters(x: Signal, spec: Any, dur: float, where: str) -> Signal:
    if spec is None:
        return x
    items = spec if isinstance(spec, list) else [spec]
    for i, fs in enumerate(items):
        w = f"{where}[{i}]" if isinstance(spec, list) else where
        if not isinstance(fs, dict):
            raise DesignError(f"{w}: фильтр - это {{kind, freq, q}}")
        _check_keys(fs, {"kind", "freq", "q", "gain_db"}, w)
        kind = fs.get("kind", "lowpass")
        if kind not in _FILTER_KINDS:
            raise DesignError(f"{w}.kind: {' | '.join(_FILTER_KINDS)}")
        if "freq" not in fs:
            raise DesignError(f"{w}.freq: обязательный параметр (Гц или [[t, Гц], ...])")
        d = len(x) / SR
        f = curve(fs["freq"], d, f"{w}.freq", log=True)
        q = curve(fs.get("q", 0.707), d, f"{w}.q", lo=0.1, hi=60.0)
        g = _num(fs.get("gain_db", 0.0), f"{w}.gain_db", -48.0, 48.0)
        blk = 64 if isinstance(f, np.ndarray) or isinstance(q, np.ndarray) else None
        kw = {"gain_db": g} if kind in ("peak", "lowshelf", "highshelf") else {}
        if blk:
            kw["block"] = blk
        x = filt(x, kind, f, q=q, **kw) if x.ndim == 1 else np.stack(
            [filt(x[:, c], kind, f, q=q, **kw) for c in range(x.shape[1])], axis=1)
    return x


def _drive_crush(x: Signal, d: Dict[str, Any], where: str) -> Signal:
    if "drive" in d:
        dr = _num(d["drive"], f"{where}.drive", 0.0, 1.0)
        if dr > 0:
            pk = np.max(np.abs(x)) + 1e-12
            x = sat(x / pk * (1 + 6 * dr), 1 + 3 * dr) * pk
    if "crush" in d:
        bits = int(_num(d["crush"], f"{where}.crush", 2, 16))
        pk = np.max(np.abs(x)) + 1e-12
        x = bitcrush(x / pk, bits) * pk
    return x


def _layer(L: Any, i: int, total: Optional[float], base: int) -> tuple:
    where = f"layers[{i}]"
    if not isinstance(L, dict):
        raise DesignError(f"{where}: слой - это объект с ключом type")
    typ = L.get("type")
    if typ not in _KEYS:
        raise DesignError(f"{where}.type: {' | '.join(_KEYS)}")
    _check_keys(L, _COMMON | _KEYS[typ], where)
    at = _num(L.get("at", 0.0), f"{where}.at", 0.0, 600.0)
    lseed = int(_num(L.get("seed", 0), f"{where}.seed", 0))
    rng = np.random.default_rng([base, i, lseed])
    if typ == "preset":
        x = _src_preset(L, rng, where)
        if "dur" in L:
            x = x[: n_of(_num(L["dur"], f"{where}.dur", 0.001, 600.0))]
        dur = len(x) / SR
    else:
        default = (total - at) if total is not None and total > at else _DEFAULT_DUR[typ]
        dur = _num(L.get("dur", default), f"{where}.dur", 0.001, 600.0)
        x = {"noise": _src_noise, "tone": _src_tone, "hit": _src_hit, "crackle": _src_crackle}[typ](
            L, dur, rng, where)
    e = _envelope(L.get("env"), dur, f"{where}.env")
    x = x * (e[:, None] if x.ndim == 2 else e)[: len(x)]
    if L.get("reverse", False):
        x = x[::-1].copy()
    x = _filters(x, L.get("filter"), dur, f"{where}.filter")
    x = _drive_crush(x, L, where)
    x = x * 10 ** (_num(L.get("gain_db", 0.0), f"{where}.gain_db", -96.0, 24.0) / 20)
    if typ != "preset":                    # без щелчков на краях слоя
        x = fade(x, 0.0005, 0.002)
    if "pan" in L:
        p = curve(L["pan"], len(x) / SR, f"{where}.pan", lo=-1.0, hi=1.0)
        x = pan(x if x.ndim == 1 else x.mean(axis=1), p)
    return x, at


# ------------------------------------------------------------------ главное
def design(spec: Union[Dict[str, Any], str, Path], seed: Seed = 0) -> Signal:
    """см. _design; результат - lw.Sound (как у make: .save, .play, .duration)."""
    from .sound import Sound
    return Sound(_design(spec, seed))


def _design(spec: Union[Dict[str, Any], str, Path], seed: Seed = 0) -> Signal:
    """Собрать звук по описанию слоёв (см. HELP / docs/design.md). seed - как у пресетов; spec["seed"], если
    задан, прибавляется к нему (удобно хранить вариант прямо в описании)."""
    spec = load(spec)
    if not isinstance(spec, dict):
        raise DesignError("spec: нужен объект {layers: [...]}")
    _check_keys(spec, _SPEC_KEYS, "spec")
    layers = spec.get("layers")
    if not isinstance(layers, list) or not layers:
        raise DesignError("spec.layers: нужен непустой список слоёв")
    total = _num(spec["dur"], "spec.dur", 0.01, 600.0) if "dur" in spec else None
    loop = bool(spec.get("loop", False))
    if loop and total is None:
        raise DesignError("spec.loop: для петли нужна длина spec.dur")
    base = int(rng_from(seed).integers(1 << 31)) + int(_num(spec.get("seed", 0), "spec.seed", 0))
    xfade = min(1.0, total / 4) if loop and total is not None else 0.0
    render_total = total + xfade if total is not None else None
    c = Canvas(render_total or 0.0)
    for i, L in enumerate(layers):
        x, at = _layer(L, i, render_total, base)
        c.add(x, at)
    x = c.result()
    if render_total is not None:
        x = x[: n_of(render_total)]
    fxd = spec.get("fx", {})
    if not isinstance(fxd, dict):
        raise DesignError("spec.fx: нужен объект")
    _check_keys(fxd, _FX_KEYS, "spec.fx")
    x = _filters(x, fxd.get("filter"), len(x) / SR, "spec.fx.filter")
    x = _drive_crush(x, fxd, "spec.fx")
    if "delay" in fxd:
        dd = fxd["delay"]
        if not isinstance(dd, dict):
            raise DesignError("spec.fx.delay: {time, feedback, mix}")
        _check_keys(dd, {"time", "feedback", "mix"}, "spec.fx.delay")
        x = delay(x, time=_num(dd.get("time", 0.3), "spec.fx.delay.time", 0.001, 5.0),
                  feedback=_num(dd.get("feedback", 0.4), "spec.fx.delay.feedback", 0.0, 0.95),
                  mix=_num(dd.get("mix", 0.3), "spec.fx.delay.mix", 0.0, 1.0))
    if "reverb" in fxd:
        rv = fxd["reverb"]
        if not isinstance(rv, dict):
            raise DesignError("spec.fx.reverb: {rt60, mix, size, damp, predelay}")
        _check_keys(rv, {"rt60", "mix", "size", "damp", "predelay"}, "spec.fx.reverb")
        x = reverb(x, rt60=_num(rv.get("rt60", 1.5), "spec.fx.reverb.rt60", 0.05, 30.0),
                   damp=_num(rv.get("damp", 5000.0), "spec.fx.reverb.damp", 200.0, 20000.0),
                   predelay=_num(rv.get("predelay", 0.02), "spec.fx.reverb.predelay", 0.0, 1.0),
                   mix=_num(rv.get("mix", 0.25), "spec.fx.reverb.mix", 0.0, 1.0),
                   size=_num(rv.get("size", 1.0), "spec.fx.reverb.size", 0.1, 5.0),
                   seed=int(np.random.default_rng([base, 1 << 20]).integers(1 << 30)))
    peak = _num(spec.get("peak_db", -1.0), "spec.peak_db", -60.0, -0.1)
    if not np.any(x):
        raise DesignError("spec: получилась тишина (проверьте gain_db, env и время слоёв)")
    if loop:
        x = dc_block(x)
        return normalize(loopable(x[: n_of(render_total)], xfade), peak)
    if total is not None:
        x = x[: n_of(total)]
        return normalize(fade(dc_block(x), 0.0005, min(0.05, total / 10)), peak)
    return normalize(fade(dc_block(trim_tail(x, -70, 0.02)), 0.0005, 0.02), peak)


# Примеры - только из частей, которым можно доверять (модель тела impact и пресеты). Названия - что это есть.
EXAMPLES: Dict[str, Dict[str, Any]] = {
    "crate_drop": {"description": "Wooden crate dropped on a floor: two bounces, loose boards rattle",
                   "layers": [{"type": "hit", "material": "wood", "size": 1.8, "bounces": 2, "rattle": 0.5,
                               "dur": 2.0}],
                   "fx": {"reverb": {"rt60": 0.9, "mix": 0.18, "size": 1.0}}},
    "tin_can_drop": {"description": "Empty tin can dropped on concrete: quick bounces",
                     "layers": [{"type": "hit", "material": "metal", "size": 0.35, "bounces": 5, "rattle": 0.2,
                                 "ring": 0.4, "dur": 1.6}]},
    "bottle_on_table": {"description": "Glass bottle put down hard on a wooden table",
                        "layers": [{"type": "hit", "material": "glass", "size": 0.6, "hardness": 0.7, "rattle": 0.0},
                                   {"type": "hit", "material": "wood", "size": 1.2, "hardness": 0.4, "rattle": 0.1,
                                    "gain_db": -6}]},
    "steps_on_metal_crate": {"description": "A footstep on a metal crate standing on the floor: the step preset "
                                            "plus a heavily damped crate body that rattles",
                             "layers": [{"type": "preset", "name": "footstep",
                                         "params": {"surface": "metal", "style": "classic"}},
                                        {"type": "hit", "material": "metal", "size": 2.5, "hardness": 0.2,
                                         "ring": 0.15, "rattle": 0.5, "gain_db": -8}]},
    "static_layered": {"description": "Radio static from two static presets with different settings: a dense dark "
                                      "crackle bed and a sparse bright one on top (a listener's idea)",
                       "dur": 4.0,
                       "layers": [{"type": "preset", "name": "static",
                                   "params": {"dur": 4.0, "crackle": 0.8, "whine": 0.0, "lofi": True},
                                   "filter": {"kind": "lowpass", "freq": 3500}},
                                  {"type": "preset", "name": "static",
                                   "params": {"dur": 4.0, "crackle": 0.2, "whine": 0.4, "lofi": False},
                                   "filter": {"kind": "highpass", "freq": 1500}, "gain_db": -7, "pan": 0.3}]},
}


__all__ = ["design", "load", "curve", "HELP", "EXAMPLES", "DesignError"]
