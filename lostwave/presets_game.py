"""Звук для игр любого жанра и для приложений: интерфейс (клики, уведомления, переходы), игровые действия
(прыжок, монетка, усиление, удар, взрыв, лазер, выстрел) и короткие джинглы (победа, поражение, новый уровень).

Регистрируются в общем ``presets.REGISTRY``: ``lw.make("ui_click", seed=1)``. Почти у всех есть style:
``retro`` - чиптюн-эстетика (прямоугольник/шум, как в 8-битных играх, но без алиасинга), остальные стили -
физичнее (модальные тела, шум через фильтры), чтобы звучало не как «синус с экспонентой».
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import fftconvolve

from . import env, osc
from .core import SR, Canvas, Seed, Signal, check_positive, fade, n_of, normalize, pan, rng_from, t_axis, trim_tail
from .core import to_stereo as to_st
from .fx import bitcrush, delay, filt, reverb, sat
from .presets import _contact, _excite, _modal_ir, register
from .presets import _finish as _finish_base


def _finish(x: Signal, fin: float, fout: float, peak: float) -> Signal:
    """Как presets._finish, но среднее точно ноль: у коротких импульсных волн (pw != 0.5) постоянная составляющая,
    которую фильтр 10 Гц за 0.2 с не уберёт. Вычитаем её окном Ханна (края остаются нулями, это ниже 1 Гц).
    Перед звуком 1 мс тишины: атака с первого сэмпла иначе даёт щелчок на старте."""
    x = np.asarray(x, dtype=float)
    x = np.concatenate([np.zeros((n_of(0.001),) + x.shape[1:]), x])   # 1 мс тишины: удар не с нулевого сэмпла
    x = np.asarray(_finish_base(x, fin, fout, peak), dtype=float)
    w = np.hanning(len(x))
    w = w[:, None] if x.ndim == 2 else w
    return normalize(x - w * (x.sum(axis=0) / w.sum()), peak)


def _choice(name: str, value: str, allowed: Sequence[str]) -> str:
    if value not in allowed:
        raise ValueError(f"{name}: {' | '.join(allowed)}")
    return value


def _sweep(f0: float, f1: float, dur: float, curve: float = 1.0) -> Signal:
    """Кривая частоты f0 -> f1 по экспоненте (в октавах); curve < 1 - быстро в начале."""
    x = np.linspace(0.0, 1.0, n_of(dur)) ** curve
    return f0 * (f1 / f0) ** x


def _tone(kind: str, f: float, dur: float, rng, vel: float = 1.0) -> Signal:
    """Одна нота «колокольчика» для интерфейса и джинглов. kind: glass | marimba | soft | retro | bell."""
    if kind == "retro":
        x = osc.square(f * (1 + 0.004 * env.lfo(dur, 6.0)), dur, pw=0.25, rng=rng)
        x = filt(x, "lowpass", 7000) * env.adsr(dur, 0.002, 0.06, 0.55, min(0.08, dur * 0.4))
        return x * vel * 0.6
    if kind == "soft":
        x = osc.additive([f, 2 * f, 3 * f], [1.0, 0.18, 0.05], dur, rng)
        return x * env.adsr(dur, 0.006, 0.12, 0.35, min(0.25, dur * 0.6)) * vel
    if kind == "marimba":   # деревянный брусок: обертоны 1 : 3.93 : 9.54, быстро затухающие
        ratios, taus = [1.0, 3.93, 9.54], [0.35, 0.06, 0.02]
        amps = [1.0, 0.35, 0.12]
    elif kind == "bell":
        ratios, taus = [0.5, 1.0, 1.19, 1.56, 2.0, 2.66, 3.01], [1.6, 1.1, 0.8, 0.6, 0.5, 0.35, 0.25]
        amps = [0.35, 1.0, 0.45, 0.35, 0.4, 0.2, 0.15]
    else:                   # glass: свободный металлический/стеклянный брусок 1 : 2.756 : 5.404
        ratios, taus = [1.0, 2.756, 5.404, 8.93], [0.6, 0.25, 0.1, 0.05]
        amps = [1.0, 0.4, 0.18, 0.06]
    fr = [f * r for r in ratios if f * r < SR * 0.45]
    x = osc.modal(fr, taus[:len(fr)], amps[:len(fr)], dur, rng)
    mallet = filt(osc.noise(0.004, "white", rng) * env.perc(0.004, 0.0002, 0.0008), "bandpass", min(f * 4, 9000), q=0.8)
    x[: len(mallet)] += 0.15 * mallet
    return fade(x, 0.0015, min(0.05, dur / 4)) * vel


# ============================================================ интерфейс (игры и приложения)
_UI_KINDS = ("tap", "tick", "toggle_on", "toggle_off", "key")
_UI_MATERIALS = ("plastic", "wood", "glass", "metal", "soft", "pop", "synthetic")


def _ui_body(material: str, brightness: float, size: float, pitch: float, rng):
    """Моды тела клика: (частоты, затухания, громкости, длительность контакта). brightness 0..1 сдвигает
    моды вверх и делает удар жёстче; size - размер тела (больше - ниже и дольше звенит)."""
    sh = 2 ** (1.6 * (brightness - 0.5)) * pitch / size ** 0.5
    if material == "plastic":    # корпус телефона/мыши: плотные короткие моды + глухое тело
        f = np.exp(rng.uniform(np.log(1400), np.log(7000), 12)) * sh
        t = rng.uniform(0.0015, 0.005, 12) * size ** 0.5
        f = np.concatenate([f, [rng.uniform(220, 380) * sh]])
        t = np.concatenate([t, [0.007 * size]])
        a = np.concatenate([rng.uniform(0.2, 0.7, 12), [1.0]])
        tc = 0.00035
    elif material == "wood":     # деревянная кнопка/доска: средние моды, высокие гаснут быстро
        f = np.exp(rng.uniform(np.log(500), np.log(3500), 10)) * sh
        t = 0.012 * (f / 800) ** -0.7 * rng.uniform(0.7, 1.3, 10) * size ** 0.5
        a = rng.uniform(0.4, 1.0, 10)
        tc = 0.0006
    elif material == "glass":    # стекло: мало мод, высокие и звонкие
        f = np.exp(rng.uniform(np.log(2500), np.log(9000), 5)) * sh
        t = rng.uniform(0.02, 0.06, 5) * size ** 0.5
        a = rng.uniform(0.4, 1.0, 5)
        tc = 0.00015
    elif material == "metal":    # металлическая кнопка/защёлка: неравномерные моды, долгий звон
        f = np.exp(rng.uniform(np.log(1800), np.log(11000), 9)) * sh
        t = rng.uniform(0.03, 0.12, 9) * size ** 0.5
        a = rng.uniform(0.3, 1.0, 9)
        tc = 0.0002
    else:                        # soft: резина/фетр - мягкий удар почти без звона
        f = np.exp(rng.uniform(np.log(150), np.log(1200), 8)) * sh
        t = rng.uniform(0.003, 0.012, 8) * size ** 0.5
        a = rng.uniform(0.4, 1.0, 8)
        tc = 0.0025
    f = np.minimum(f, SR * 0.44)
    return f, t, a, tc * (1.6 - brightness)


def _pop(pitch: float, size: float, rng) -> Signal:
    """«Поп» как у лопнувшего пузыря/щелчка губами: короткий синус, высота резко взлетает."""
    d = 0.035 * size ** 0.5
    f = 380 * pitch / size ** 0.5 * float(rng.uniform(0.95, 1.05))
    x = osc.sine(_sweep(f, f * 2.6, d, 0.35), d, rng) * env.perc(d, 0.0008, d * 0.25)
    return x


@register
def ui_click(seed: Seed = 0, kind: str = "tap", material: str = "plastic", brightness: float = 0.5,
             size: float = 1.0, pitch: float = 1.0, room: float = 0.0) -> Signal:
    """Клик интерфейса для игр и приложений. kind: tap (касание кнопки) | tick (короткий тик: прокрутка,
    наведение) | toggle_on | toggle_off (переключатель: два щелчка, второй выше/ниже) | key (клавиша: нажатие и
    дно хода). material: plastic | wood | glass | metal | soft (резина, фетр) | pop (пузырь/щелчок губами) |
    synthetic (первая версия: тонкий синтетический «ток»). brightness 0..1 - жёсткость и яркость; size - размер
    тела; pitch - множитель высоты; room - немного пространства (0 - сухо, как в приложениях)."""
    _choice("kind", kind, _UI_KINDS)
    _choice("material", material, _UI_MATERIALS)
    check_positive(pitch, "pitch")
    check_positive(size, "size")
    brightness = float(np.clip(brightness, 0.0, 1.0))
    if material == "synthetic":
        return _ui_click_synthetic(seed, kind, pitch, room)
    rng = rng_from(seed)
    hits = {"tap": [(0.002, 1.0, 1.0)], "tick": [(0.002, 0.6, 1.0)],
            "key": [(0.002, 0.7, 1.0), (0.011, 1.0, 0.85)],              # (время, громкость, сдвиг высоты)
            "toggle_on": [(0.002, 0.9, 1.0), (0.05, 1.0, 1.26)],
            "toggle_off": [(0.002, 0.9, 1.0), (0.05, 1.0, 0.79)]}[kind]
    c = Canvas()
    if material == "pop":
        for t, amp, r in hits:
            c.add(_pop(pitch * r * (1.5 if kind == "tick" else 1.0), size * (0.5 if kind == "tick" else 1.0), rng)
                  * amp, t)
    else:
        f, taus, amps, tc = _ui_body(material, brightness, size, pitch, rng)
        if kind == "tick":       # тик: только верхние моды и очень короткий контакт
            keep = f > np.median(f)
            f, taus, amps, tc = f[keep], taus[keep] * 0.6, amps[keep], tc * 0.4
        for t, amp, r in hits:
            ir = _modal_ir(f * r, taus, amps * float(rng.uniform(0.85, 1.0)), rng)
            x = _excite(np.pad(_contact(tc * (1.4 if (kind == "key" and r != 1.0) else 1.0)), (0, len(ir))), ir)
            noise = filt(osc.noise(0.003, "white", rng) * env.perc(0.003, 0.0001, 0.0006), "highpass", 2500)
            x[: len(noise)] += (0.1 + 0.3 * brightness) * noise * np.max(np.abs(x)) / (np.max(np.abs(noise)) + 1e-12)
            c.add(x * amp, t)
    x = filt(c.result(), "highpass", 90)
    if room > 0:
        x = reverb(x, rt60=0.35, damp=7000, mix=0.35 * room, size=0.4, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.01), 0.0002, 0.01, -1)


def _ui_click_synthetic(seed: Seed, kind: str, pitch: float, room: float) -> Signal:
    """Первая версия ui_click (material="synthetic"): «тонкий» синтетический клик с почти гармоническими модами."""
    rng = rng_from(seed)
    dur = 0.16
    n = n_of(dur)
    exc = np.zeros(n)

    def hit(t: float, tc: float, amp: float = 1.0) -> None:
        h = _contact(tc) * amp
        k = n_of(t)
        exc[k: k + len(h)] += h[: max(0, n - k)]

    base = 1250.0 * pitch * float(rng.uniform(0.95, 1.05))
    if kind == "tick":
        hit(0.003, 0.00015)
        freqs = base * np.array([2.6, 3.9, 5.3])
        taus = [0.004, 0.003, 0.002]
    elif kind == "key":
        hit(0.003, 0.0003)
        hit(0.011, 0.0012, 0.8)                          # дно хода
        freqs = np.concatenate([base * np.array([1.9, 3.1, 4.4]), [320.0, 610.0, 940.0]])
        taus = [0.006, 0.004, 0.003, 0.018, 0.012, 0.009]
    elif kind in ("toggle_on", "toggle_off"):
        hit(0.003, 0.0004)
        hit(0.05, 0.0004, 0.85)
        freqs = base * np.array([1.0, 2.32, 4.25])
        taus = [0.02, 0.012, 0.006]
    else:
        hit(0.003, 0.0006)
        freqs = base * np.array([1.0, 2.32, 4.25, 6.63])
        taus = [0.022, 0.014, 0.008, 0.005]
    amps = np.linspace(1.0, 0.35, len(freqs))
    if kind in ("toggle_on", "toggle_off"):     # второй щелчок выше (вкл.) или ниже (выкл.)
        r = 1.26 if kind == "toggle_on" else 0.79
        a, b = exc.copy(), exc.copy()
        a[n_of(0.03):] = 0.0
        b[: n_of(0.03)] = 0.0
        x = _excite(a, _modal_ir(freqs, taus, amps, rng)) + _excite(b, _modal_ir(freqs * r, taus, amps, rng))
    else:
        x = _excite(exc, _modal_ir(freqs, taus, amps, rng))
    body = filt(_excite(exc, _modal_ir([170.0 * pitch], [0.006], [1.0], rng)), "lowpass", 900)
    x = x + 0.25 * body / (np.max(np.abs(body)) + 1e-12) * np.max(np.abs(x))
    x = filt(x, "highpass", 120)
    if room > 0:
        x = reverb(x, rt60=0.35, damp=7000, mix=0.35 * room, size=0.4, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.01), 0.0002, 0.01, -1)


_NOTIFY = {   # интервалы в полутонах от тоники и доли длительности
    "message": [(0, 0.0), (7, 0.11)],
    "success": [(0, 0.0), (4, 0.08), (7, 0.16), (12, 0.24)],
    "error": [(-5, 0.0), (-6, 0.13)],
    "warning": [(0, 0.0), (0, 0.16)],
    "reminder": [(7, 0.0), (0, 0.14), (7, 0.28)],
}


@register
def notify(seed: Seed = 0, kind: str = "message", tone: str = "glass", pitch: float = 1.0, room: float = 0.3) -> Signal:
    """Звук уведомления и обратной связи (приложения, игры, сайты). kind: message | success | error | warning |
    reminder; tone: glass (стеклянный брусок) | marimba (дерево) | soft (мягкий синтезатор) | retro (8 бит).
    Короткий и негромкий по характеру: его можно слышать сто раз в день."""
    _choice("kind", kind, tuple(_NOTIFY))
    _choice("tone", tone, ("glass", "marimba", "soft", "retro"))
    check_positive(pitch, "pitch")
    rng = rng_from(seed)
    root = {"glass": 1046.5, "marimba": 523.25, "soft": 659.25, "retro": 880.0}[tone] * pitch
    root *= 2 ** (int(rng.integers(-2, 3)) / 12)
    c = Canvas()
    for i, (semi, t) in enumerate(_NOTIFY[kind]):
        nd = 0.9 if tone in ("glass", "marimba") else 0.35
        vel = 1.0 if i == len(_NOTIFY[kind]) - 1 else 0.8
        c.add(_tone(tone, root * 2 ** (semi / 12), nd, rng, vel), t * float(rng.uniform(0.97, 1.03)))
    x = c.result()
    if room > 0:
        x = reverb(x, rt60=0.8, damp=6000, mix=0.25 * room, size=0.6, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.02), 0.001, 0.05, -1)


@register
def whoosh(seed: Seed = 0, dur: float = 0.7, size: float = 1.0, sweep: bool = True) -> Signal:
    """Свист пролёта: переход в видео и интерфейсе, взмах меча или руки, пролетающий предмет. size - размер
    (больше - ниже и тяжелее); sweep - пролёт слева направо в стерео."""
    check_positive(dur)
    check_positive(size, "size")
    rng = rng_from(seed)
    peak = float(rng.uniform(0.38, 0.5))
    t = np.linspace(0.0, 1.0, n_of(dur))
    bell = np.exp(-((t - peak) / (0.17 + 0.05 * rng.random())) ** 2)       # громкость: подлёт - пик - уход
    f_lo, f_hi = 300.0 / size ** 0.6, 2600.0 / size ** 0.5
    fc = f_lo + (f_hi - f_lo) * bell ** 1.5                                  # центр полосы с громкостью (Доплер)
    air = filt(osc.noise(dur, "pink", rng), "bandpass", fc, q=1.3, block=64)
    body = filt(osc.noise(dur, "brown", rng), "bandpass", fc * 0.35, q=0.9, block=64)
    x = (air + 0.6 * body) * bell
    x = x * (1 + 0.15 * env.drift(dur, 18.0, rng))                          # турбулентность
    x = fade(x, 0.01, 0.05)
    if sweep:
        x = pan(x, np.clip((t - peak) * 2.2, -0.85, 0.85))
    return _finish(x, 0.005, 0.05, -1)


# ============================================================ игровые действия
@register
def jump(seed: Seed = 0, style: str = "retro", pitch: float = 1.0) -> Signal:
    """Прыжок. style: retro (8-битный «вжик» вверх) | cartoon (мультяшный «боинг» на пружине) | soft (реалистичный:
    толчок ногами и шорох одежды)."""
    _choice("style", style, ("retro", "cartoon", "soft"))
    check_positive(pitch, "pitch")
    rng = rng_from(seed)
    v = float(rng.uniform(0.94, 1.06)) * pitch
    if style == "retro":
        dur = 0.24
        f = _sweep(250 * v, 640 * v, dur, 0.55)
        x = osc.square(f, dur, pw=env.points([(0, 0.5), (dur, 0.22)], dur), rng=rng)
        x = filt(x, "lowpass", 6500) * env.adsr(dur, 0.002, 0.05, 0.7, 0.1)
        return _finish(x, 0.001, 0.03, -2)
    if style == "cartoon":
        dur = 0.42
        tt = t_axis(n_of(dur))
        wobble = 1 + 0.06 * np.exp(-tt / 0.12) * np.sin(2 * np.pi * 16 * tt)       # пружина
        f = 210 * v * (1 + 1.1 * (1 - np.exp(-tt / 0.06))) * wobble
        x = osc.additive([f, 2 * f], [1.0, 0.2], dur, rng) * env.perc(dur, 0.004, 0.16)
        return _finish(x, 0.002, 0.04, -2)
    dur = 0.32
    push = filt(osc.noise(0.06, "brown", rng), "lowpass", 500) * env.perc(0.06, 0.002, 0.015)
    cloth = filt(osc.noise(dur, "pink", rng), "bandpass", _sweep(700, 2400, dur, 0.6), q=1.2, block=64)
    cloth *= env.points([(0, 0), (0.03, 1.0), (0.12, 0.6), (dur, 0)], dur)
    x = 0.6 * cloth
    x[: len(push)] += push / (np.max(np.abs(push)) + 1e-12) * 0.8
    return _finish(x, 0.001, 0.04, -2)


@register
def coin(seed: Seed = 0, style: str = "retro", pitch: float = 1.0) -> Signal:
    """Подобрать монетку / предмет. style: retro (8 бит: треугольник звукочипа, короткая нота и прыжок на квинту,
    громкость гаснет ступеньками по кадрам) | pulse (голый квадрат, прыжок на кварту или квинту) | arpeggio
    (быстрое арпеджио вверх, первая версия retro) | chime (металлический звон с искрами)."""
    _choice("style", style, ("retro", "pulse", "arpeggio", "chime"))
    check_positive(pitch, "pitch")
    rng = rng_from(seed)
    if style == "retro":    # треугольник звукочипа (4 бита) + тихий импульс 25 %, нота и прыжок на квинту
        root = 987.8 * pitch * 2 ** (int(rng.integers(-2, 3)) / 12)
        c = Canvas()
        for f, t0, d in ((root, 0.0, 0.06), (root * 1.5, 0.06, 0.5)):
            m = n_of(d)
            ph = (t_axis(m) * f) % 1.0
            x = 0.9 * np.round((1 - 4 * np.abs(ph - 0.5)) * 7.5) / 7.5 + 0.3 * osc.square(f, d, pw=0.25, rng=rng)
            if d > 0.1:     # громкость гаснет ступеньками раз в кадр (60 Гц), 16 уровней
                x *= np.round(np.exp(-np.floor(t_axis(m) * 60) / 60 / 0.14) * 15) / 15
            c.add(x, t0)
        x = fade(filt(c.result(), "lowpass", 12000), 0.0005, 0.01)
        return _finish(x / (np.max(np.abs(x)) + 1e-12) * 0.5, 0.0005, 0.01, -1)
    root = 1046.5 * pitch * 2 ** (int(rng.integers(-2, 3)) / 12)
    c = Canvas()
    if style == "pulse":
        iv = 5 if rng.random() < 0.6 else 7
        for f, t0, d, v in ((root * 2 ** (-iv / 24), 0.0, 0.07, 0.85), (root * 2 ** (iv / 24), 0.07, 0.5, 1.0)):
            m = n_of(d)
            frames = np.floor(t_axis(m) * 60.0)                        # громкость меняется раз в кадр (60 Гц)
            lvl = np.clip(1.0 - frames / (d * 60.0), 0.0, 1.0) if d > 0.1 else np.ones(m)
            lvl = np.round(lvl * 15) / 15                               # 16 уровней громкости
            x = osc.square(f, d, pw=0.5 if d > 0.1 else 0.25, rng=rng) * lvl
            c.add(fade(filt(x, "lowpass", 9000), 0.0005, 0.004) * v * 0.6, t0)
        return _finish(c.result(), 0.0005, 0.01, -1)
    if style == "arpeggio":
        steps = [0, 4, 7, 12] if rng.random() < 0.5 else [0, 7, 12]
        for i, s in enumerate(steps):
            last = i == len(steps) - 1
            d = 0.32 if last else 0.05
            c.add(_tone("retro", root * 2 ** (s / 12), d, rng, 1.0 if last else 0.85), i * 0.045)
        x = c.result()
    else:
        c.add(_tone("glass", root * 1.5, 1.2, rng), 0.0)
        c.add(_tone("glass", root * 2.0, 1.0, rng, 0.6), 0.06)
        for _ in range(int(rng.integers(3, 7))):       # искры
            f = float(rng.uniform(4000, 9000))
            c.add(osc.sine(f, 0.08, rng) * env.perc(0.08, 0.001, 0.015) * float(rng.uniform(0.1, 0.25)),
                  float(rng.uniform(0.02, 0.25)))
        x = reverb(c.result(), rt60=0.9, damp=8000, mix=0.18, size=0.5, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.02), 0.001, 0.04, -1)


@register
def powerup(seed: Seed = 0, style: str = "retro", dur: float = 0.8, pitch: float = 1.0, dark: float = 0.5) -> Signal:
    """Усиление / новый предмет / лечение / заклинание. style: retro (стремительное арпеджио вверх на две октавы) |
    magic (собирающаяся сила: шёпот резонансов по аккорду, раскрывающийся пэд и колокола на пике) | sparkle
    (мультяшные искорки: колокольчики по пентатонике вверх, для казуальных и детских игр). dur - время набора;
    pitch - множитель высоты; dark 0..1 - для magic: мрачнее (минор, ниже, глуше) или светлее (мажор)."""
    _choice("style", style, ("retro", "magic", "sparkle"))
    check_positive(dur)
    check_positive(pitch, "pitch")
    dark = float(np.clip(dark, 0.0, 1.0))
    rng = rng_from(seed)
    root = 392.0 * 2 ** (int(rng.integers(-2, 3)) / 12) * pitch
    c = Canvas()
    if style == "magic":
        x = _magic_swell(root, dur, dark, rng)
    elif style == "retro":
        chord = [0, 4, 7] if rng.random() < 0.6 else [0, 5, 7]
        steps = [o * 12 + s for o in range(3) for s in chord]
        dt = max(dur * 0.8 / len(steps), 0.02)
        for i, s in enumerate(steps):
            c.add(_tone("retro", root * 2 ** (s / 12), dt * 1.6 if i < len(steps) - 1 else 0.25, rng,
                        0.7 + 0.3 * i / len(steps)), i * dt)
        x = c.result()
    else:
        pent = [0, 2, 4, 7, 9]
        steps = [o * 12 + s for o in range(3) for s in pent][: int(rng.integers(9, 13))]
        dt = dur * 0.7 / len(steps)
        for i, s in enumerate(steps):
            f = root * 2 * 2 ** (s / 12)
            c.add(pan(_tone("glass", f, 0.9, rng, 0.5 + 0.5 * i / len(steps)), float(rng.uniform(-0.6, 0.6))), i * dt)
        sh = osc.noise(dur, "white", rng) * env.points([(0, 0), (dur * 0.6, 1), (dur, 0)], dur)
        c.add(filt(sh, "bandpass", _sweep(3000, 9000, dur), q=2.0, block=64) * 0.08, 0.0)
        x = reverb(c.result(), rt60=1.4, damp=7000, mix=0.3, size=0.8, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.03), 0.001, 0.08, -1)


def _magic_swell(root: float, dur: float, dark: float, rng) -> Signal:
    """Набор силы: шум через узкие резонаторы на нотах аккорда (шёпот, «хор воздуха»), под ним расстроенный пэд с
    открывающимся фильтром, на пике - колокола и мягкий выдох. Ниже и плотнее «искорок»."""
    base = root / 4 * 2 ** (-5 * dark / 12)                      # 70..100 Гц: магия «с весом»
    chord = [0, 7, 12, 15, 19, 26] if dark >= 0.5 else [0, 7, 12, 16, 19, 26]
    swell = max(dur, 0.3)
    tail = 2.5
    total = swell + tail
    n = n_of(total)
    t = t_axis(n)
    rise = np.clip(t / swell, 0, 1) ** 2.2                         # медленно, потом быстрее
    fall = np.exp(-np.clip(t - swell, 0, None) / 0.5)
    shape = rise * fall
    c = Canvas(total, stereo=True)
    # 1) шёпот резонансов: каждый канал - свой шум, ноты аккорда октавой и двумя выше
    for ch, p in ((0, -0.7), (1, 0.7)):
        air = np.zeros(n)
        src = osc.noise(total, "white", rng)
        for i, s in enumerate(chord):
            f = base * 4 * 2 ** (s / 12) * (1 + 0.003 * (ch - 0.5))
            if f < 9000:
                air += filt(src, "bandpass", f, q=45) / (1 + 0.3 * i)
        air *= (1 + 0.25 * env.lfo(total, 5.3 + ch * 0.4)) * shape
        c.add(pan(air / (np.max(np.abs(air)) + 1e-12), p) * 0.8)
    # 2) пэд: расстроенные пилы, фильтр открывается вместе с набором
    pad = np.zeros(n)
    for s in chord[:4]:
        for det in (-0.006, 0.0, 0.007):
            pad += osc.saw(base * 2 ** (s / 12) * (1 + det) * (1 + 0.002 * env.drift(total, 0.3, rng)), total, rng)
    pad = filt(pad, "lowpass", 180 + (3200 - 1800 * dark) * rise, q=1.2, block=128) * shape
    c.add(pan(pad / (np.max(np.abs(pad)) + 1e-12), env.lfo(total, 0.4) * 0.5) * 0.55)
    # 3) пик: колокола на нотах аккорда + выдох (шумовой «пуф», расходящийся в стороны)
    for i, s in enumerate(chord[1:5]):
        bell = _tone("bell", base * 4 * 2 ** (s / 12), tail, rng, 0.55 - 0.08 * i)
        c.add(pan(bell, (-1) ** i * 0.5), swell + 0.03 * i)
    puff = filt(osc.noise(1.2, "pink", rng), "lowpass", _sweep(5000, 400, 1.2), q=0.7, block=64)
    c.add(pan(puff * env.perc(1.2, 0.01, 0.3), 0.0) * 0.35, swell - 0.01)
    x = reverb(c.result(), rt60=3.2, damp=5000 - 2500 * dark, mix=0.35, size=1.4, seed=int(rng.integers(1 << 30)))
    return x


def _hit_foley(kind: str, size: float, rng) -> Signal:
    """Удары второй версии (первая - style="classic")."""
    if kind == "retro":     # шумовой канал звукочипа: шум «выборка-хранение», его частота падает; громкость
        dur = 0.18          # ступеньками по кадрам; в первом кадре - низкий прямоугольный толчок
        n = n_of(dur)
        rate = 9000.0 / size * np.exp(-t_axis(n) / 0.05) + 900.0 / size
        ph = np.floor(np.cumsum(rate) / SR).astype(np.int64)
        x = rng.choice([-1.0, 1.0], size=int(ph[-1]) + 1)[ph]
        frames = np.floor(t_axis(n) * 60.0)
        x *= np.round(np.clip(1.0 - frames / (dur * 60.0), 0.0, 1.0) ** 1.5 * 15) / 15
        k = n_of(2 / 60)
        thump = osc.square(_sweep(180 / size, 90 / size, 2 / 60, 1.0), 2 / 60, rng=rng)
        x[:k] += 0.7 * thump[:k] * np.linspace(1.0, 0.3, k)
        return _finish(filt(x, "lowpass", 10000), 0.0005, 0.01, -1)
    if kind == "punch":     # кулак: короткий свист руки, глухой удар по телу (низкие моды мягкого тела)
        dur = 0.5           # и шлепок кожи/кожаной перчатки
        n = n_of(dur)
        ti = float(rng.uniform(0.05, 0.08))
        sw = filt(osc.noise(ti, "pink", rng), "bandpass", _sweep(500, 1500, ti, 1.0), q=1.2, block=64)
        sw *= np.sin(0.5 * np.pi * np.linspace(0, 1, len(sw))) ** 2
        exc = np.zeros(n)
        h = _contact(0.007 * size ** 0.5)
        exc[n_of(ti): n_of(ti) + len(h)] += h
        freqs = np.exp(rng.uniform(np.log(45 / size ** 0.5), np.log(900), 22))
        taus = np.clip(0.06 * (freqs / 100) ** -0.6 * rng.uniform(0.6, 1.4, 22), 0.004, 0.12)
        thud = _excite(exc, _modal_ir(freqs, taus, rng.uniform(0.4, 1.0, 22) * (freqs / 100) ** -0.4, rng))
        ex2 = np.zeros(n)
        h2 = _contact(0.0006)
        ex2[n_of(ti + 0.001): n_of(ti + 0.001) + len(h2)] += h2
        f2 = np.exp(rng.uniform(np.log(700), np.log(5000), 16))
        slap = _excite(ex2, _modal_ir(f2, rng.uniform(0.002, 0.008, 16), rng.uniform(0.3, 1.0, 16), rng))
        x = _norm(thud) + 0.7 * _norm(slap)
        x[: len(sw)] += 0.12 * sw / (np.max(np.abs(sw)) + 1e-12)
        x = sat(x * 1.2, 1.3)
        return _finish(trim_tail(filt(x, "highpass", 35), -60, 0.02), 0.0005, 0.04, -1)
    # sword: лязг двух клинков - плотный набор неравномерных высоких мод (как в первой версии, которую
    # приняли на слух; ровный строй бруска с биениями звучал «волшебным мечом»), скрежет клинка по клинку
    # и длинный хвост помещения
    dur = 2.6
    n = n_of(dur)
    exc = np.zeros(n)
    h = _contact(0.0003 * size ** 0.5)
    exc[: len(h)] += h
    slide_d = float(rng.uniform(0.08, 0.2))
    sl = osc.impulses(slide_d, float(rng.uniform(1500, 3500)), rng, jitter=0.6, amp_var=0.8)
    sl *= np.linspace(0.3, 0.0, len(sl)) ** 1.5
    exc[n_of(0.004): n_of(0.004) + len(sl)] += sl[: n - n_of(0.004)]
    nm = 28
    freqs = np.exp(rng.uniform(np.log(800 / size ** 0.5), np.log(10000), nm))
    taus = np.clip(rng.uniform(0.12, 0.7, nm) * (freqs / 2000) ** -0.5, 0.03, 0.9)
    x = _excite(exc, _modal_ir(freqs, taus, rng.uniform(0.3, 1.0, nm), rng))
    scr = filt(osc.noise(0.12, "white", rng), "bandpass", float(rng.uniform(3500, 5500)), q=1.5)
    scr *= env.perc(0.12, 0.002, 0.03)
    x[: len(scr)] += 0.45 * scr * np.max(np.abs(x)) / (np.max(np.abs(scr)) + 1e-12)
    x = reverb(filt(x, "highpass", 200), rt60=2.2, damp=5000, mix=0.3, size=1.0, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.05), 0.0003, 0.15, -1)


@register
def hit(seed: Seed = 0, kind: str = "punch", size: float = 1.0, style: str = "foley") -> Signal:
    """Удар в бою. kind: punch (кулак: свист руки, глухой удар по телу, шлепок) | sword (лязг клинков: плотные
    металлические моды, скрежет и долгий хвост) | blunt (дубина/палка по дереву) | retro (8 бит: шумовой канал
    звукочипа с падающей частотой). style: foley - вторая версия; classic - первая (blunt одинаков в обоих)."""
    _choice("kind", kind, ("punch", "sword", "blunt", "retro"))
    _choice("style", style, ("foley", "classic"))
    check_positive(size, "size")
    rng = rng_from(seed)
    if style == "foley" and kind != "blunt":
        return _hit_foley(kind, size, rng)
    if kind == "retro":
        dur = 0.22
        x = osc.noise(dur, "white", rng) * env.perc(dur, 0.001, 0.05)
        x = filt(x, "lowpass", _sweep(6000, 500, dur, 0.5), block=64)
        x = x + 0.6 * osc.square(_sweep(420 / size, 70 / size, dur, 0.4), dur, rng=rng) * env.perc(dur, 0.001, 0.06)
        return _finish(bitcrush(x, 7, 3), 0.0005, 0.03, -1)
    dur = {"punch": 0.35, "sword": 1.6, "blunt": 0.6}[kind]
    n = n_of(dur)
    exc = np.zeros(n)
    tc = {"punch": 0.006, "sword": 0.0003, "blunt": 0.0018}[kind] * size ** 0.5
    h = _contact(tc)
    exc[: len(h)] += h
    if kind == "punch":     # тело: мягкие низкие моды + шлепок по коже + шорох одежды до удара
        freqs = np.exp(rng.uniform(np.log(70 / size), np.log(400), 10))
        x = _excite(exc, _modal_ir(freqs, rng.uniform(0.015, 0.05, 10), rng.uniform(0.5, 1.0, 10), rng))
        slap = filt(osc.noise(0.03, "white", rng) * env.perc(0.03, 0.0003, 0.004), "bandpass", 2500, q=0.7)
        x[: len(slap)] += 0.35 * slap * np.max(np.abs(x)) / (np.max(np.abs(slap)) + 1e-12)
        x = sat(x * 1.5, 1.6)
    elif kind == "sword":   # клинок: длинные высокие моды, неравномерно расстроенные; короткий скрежет
        freqs = np.exp(rng.uniform(np.log(900), np.log(9500), 16))
        taus = rng.uniform(0.15, 0.9, 16) * (freqs / 2000) ** -0.4
        x = _excite(exc, _modal_ir(freqs, taus, rng.uniform(0.3, 1.0, 16), rng))
        scr = filt(osc.noise(0.12, "white", rng), "bandpass", 4500, q=1.5) * env.perc(0.12, 0.002, 0.03)
        x[: len(scr)] += 0.4 * scr * np.max(np.abs(x)) / (np.max(np.abs(scr)) + 1e-12)
        x = reverb(x, rt60=1.0, damp=6000, mix=0.15, size=0.6, seed=int(rng.integers(1 << 30)))
    else:                   # дерево
        freqs = np.exp(rng.uniform(np.log(120 / size), np.log(3500), 18))
        taus = 0.05 * (freqs / 300) ** -0.5 * rng.uniform(0.6, 1.4, 18)
        x = _excite(exc, _modal_ir(freqs, taus, rng.uniform(0.3, 1.0, 18), rng))
    x = filt(x, "highpass", 40)
    return _finish(trim_tail(x, -60, 0.02), 0.0003, 0.05, -1)


def _pressure(tc: float) -> Signal:
    """Волна давления (как её пишет микрофон): короткий положительный горб и длинное слабое разрежение.
    Это не тон и не «синус с падением высоты»: один период без высоты, только толчок воздуха."""
    pos = _contact(tc)
    neg = -0.38 * _contact(tc * 2.6)
    return np.concatenate([pos, neg])


def _norm(x: Signal) -> Signal:
    return x / (np.max(np.abs(x)) + 1e-12)


@register
def explosion(seed: Seed = 0, size: float = 1.0, distance: float = 0.0, dur: float = 6.0, debris: bool = True,
              kind: str = "blast", drive: float = 0.7, shockwave: float = 0.0) -> Signal:
    """Взрыв. kind: blast (тяжёлый взрыв: волна давления, перегруженный бас, рёв, раскатистый гул на секунды,
    обломки) | firecracker (лёгкий хлопок: петарда, салют; первая версия пресета). size - мощность (2-3 - очень
    большой); distance 0..1 - вдали (без треска, глуше, гул дольше); drive 0..1 - перегруз, как у микрофона рядом
    со взрывом; debris - падающие обломки; shockwave 0..1 - ударная волна: N-волна (резкий скачок давления и
    провал), проносящийся порыв воздуха и дрожь стёкол/железа вокруг. Стерео."""
    _choice("kind", kind, ("blast", "firecracker"))
    check_positive(dur)
    check_positive(size, "size")
    distance = float(np.clip(distance, 0.0, 1.0))
    drive = float(np.clip(drive, 0.0, 1.0))
    shockwave = float(np.clip(shockwave, 0.0, 1.0))
    if kind == "firecracker":
        return _explosion_firecracker(seed, size, distance, dur, debris)
    rng = rng_from(seed)
    n = n_of(dur)
    tt = t_axis(n)
    s = size ** 0.5
    near = 1.0 - distance
    # ядро (общее для обоих каналов): волна давления + огненный выброс + перегруженный бас
    press = np.zeros(n)
    pw = _pressure(0.022 * s * float(rng.uniform(0.85, 1.15)))
    press[: len(pw)] = pw[:n]
    press = filt(press, "lowpass", 220, q=0.7)
    blast = (osc.noise(dur, "brown", rng) + 0.15 * osc.noise(dur, "white", rng)) * env.perc(dur, 0.002, 0.3 * s)
    blast = filt(blast, "lowpass", 250 + 7000 * near * np.exp(-tt / (0.09 * s)), q=0.9, block=64)
    boom = filt(osc.noise(dur, "brown", rng), "lowpass", 130, q=0.9) * env.perc(dur, 0.006, 0.9 * s)
    boom = filt(sat(_norm(boom) * (2 + 6 * drive), 2.5), "lowpass", 600, q=0.6)   # перегруз даёт «рычание» баса
    core = 1.6 * _norm(press) + 1.0 * _norm(blast) + 1.1 * _norm(boom)
    if distance < 0.6:       # треск фронта ударной волны: только вблизи
        crack = filt(osc.noise(0.03, "white", rng), "highpass", 900) * env.perc(0.03, 0.0001, 0.005)
        core[: len(crack)] += 0.9 * (1 - distance / 0.6) * _norm(crack)
    # каналы: свой раскатистый гул и свои обломки - взрыв широкий
    chans = []
    for _ch in range(2):
        r = np.random.default_rng(int(rng.integers(1 << 30)))
        roll_env = env.points([(0, 0), (0.08, 1.0), (min(0.6 * s, 0.7 * dur), 0.7), (dur, 0)], dur)
        roll = filt(osc.noise(dur, "brown", r), "lowpass", 75 + 60 * near, q=0.8) * roll_env
        roll *= np.clip(1 + 0.7 * env.drift(dur, 1.6, r), 0.1, None)               # перекаты гула
        mid = filt(osc.noise(dur, "pink", r), "bandpass", 300, q=0.6) * env.perc(dur, 0.03, 0.7 * s)
        x = core + (0.9 + 0.5 * distance) * _norm(roll) + 0.35 * near * _norm(mid)
        if debris:
            exc = np.zeros(n)
            t = 0.25
            while t < min(dur - 0.1, 3.0 * s):
                k = n_of(t)
                h = _contact(float(r.uniform(0.0003, 0.003))) * float(r.uniform(0.1, 1.0)) * np.exp(-t / (1.0 * s))
                exc[k: k + len(h)] += h[: max(0, n - k)]
                t += float(r.exponential(0.045))
            freqs = np.exp(r.uniform(np.log(200), np.log(7000), 18))
            deb = _excite(exc, _modal_ir(freqs, r.uniform(0.005, 0.05, 18), r.uniform(0.3, 1.0, 18), r))
            x += 0.16 * near * _norm(deb)
        chans.append(x)
    x = np.stack(chans, axis=1)
    rev_seed = int(rng.integers(1 << 30))
    if shockwave > 0:
        x = x + shockwave * _shockwave(n, s, near, np.random.default_rng(int(rng.integers(1 << 30))))
    x = sat(x * (1 + 2.5 * drive + 1.5 * shockwave), 1 + 1.5 * drive)               # общий перегруз
    if distance > 0:
        x = filt(x, "lowpass", 15000 * near ** 2 + 400, q=0.6, order=2)
    x = reverb(x, rt60=2.5 + 2.0 * distance, damp=2000, mix=0.2 + 0.4 * distance, size=2.5, seed=rev_seed)
    return _finish(trim_tail(x, -60, 0.2), 0.0005, 0.6, -1)


def _shockwave(n: int, s: float, near: float, r) -> Signal:
    """Ударная волна (стерео, длина n): N-волна, порыв воздуха слева направо, дрожь стёкол и железа."""
    out = np.zeros((n, 2))
    # N-волна: мгновенный скачок, линейный спад в минус, мгновенный возврат (длительность растёт с мощностью)
    m = n_of(0.012 * s)
    nw = np.linspace(1.0, -1.0, m)
    nw = filt(np.concatenate([nw, np.zeros(n_of(0.05))]), "lowpass", 9000 * near + 1500, q=0.6)
    out[: len(nw)] += 2.2 * nw[:, None]
    # порыв: воздух проносится мимо, полоса уходит вниз, панорама едет слева направо
    d = min(1.2 * s, n / SR)
    k = n_of(d)
    rush = filt(osc.noise(d, "pink", r), "bandpass", _sweep(4000, 250, d, 0.5), q=0.8, block=64)
    rush = sat(rush / (np.max(np.abs(rush)) + 1e-12) * 3, 2.0) * env.perc(d, 0.004, 0.25 * s)
    out[:k] += 1.2 * pan(rush, np.linspace(-0.8, 0.8, k))
    # дрожь стёкол/железа: плотная очередь мелких ударов по звонким модам, затухает за ~1 с
    for c in range(2):
        rate = 900 * np.exp(-t_axis(n) / (0.35 * s)) * near
        exc = (r.random(n) < rate / SR) * r.lognormal(0, 0.6, n)
        freqs = np.exp(r.uniform(np.log(1500), np.log(9000), 12))
        rat = _excite(exc, _modal_ir(freqs, r.uniform(0.01, 0.06, 12), r.uniform(0.3, 1.0, 12), r))
        out[:, c] += 0.25 * rat / (np.max(np.abs(rat)) + 1e-12)
    return out


def _explosion_firecracker(seed: Seed, size: float, distance: float, dur: float, debris: bool) -> Signal:
    """Первая версия explosion (kind="firecracker"): лёгкий хлопок - петарда, салют, маленький заряд."""
    rng = rng_from(seed)
    n = n_of(dur)
    tt = t_axis(n)
    s = size ** 0.5
    blast = osc.noise(dur, "brown", rng) * env.perc(dur, 0.004, 0.22 * s)
    blast = filt(blast, "lowpass", 300 + 3500 * np.exp(-tt / (0.12 * s)), q=0.8, block=64)  # фильтр «закрывается»
    boom = filt(osc.noise(dur, "brown", rng), "lowpass", 110, q=0.7, order=2) * env.perc(dur, 0.008, 0.55 * s)
    sub = filt(osc.noise(dur, "white", rng), "bandpass", 48 / s ** 0.3, q=2.5) * env.perc(dur, 0.01, 0.4 * s)
    roll = filt(osc.noise(dur, "pink", rng), "lowpass", 420, q=0.7) * env.perc(dur, 0.05, 1.1 * s)
    roll *= 1 + 0.5 * env.drift(dur, 3.0, rng)
    x = (1.0 * blast / (np.max(np.abs(blast)) + 1e-12) + 0.9 * boom / (np.max(np.abs(boom)) + 1e-12)
         + 0.5 * sub / (np.max(np.abs(sub)) + 1e-12) + 0.45 * roll / (np.max(np.abs(roll)) + 1e-12))
    if distance < 0.6:       # треск фронта ударной волны: только вблизи
        crack = filt(osc.noise(0.02, "white", rng), "highpass", 700) * env.perc(0.02, 0.0002, 0.004)
        x[: len(crack)] += 0.8 * (1 - distance / 0.6) * crack / (np.max(np.abs(crack)) + 1e-12)
    if debris:
        exc = np.zeros(n)
        t = 0.15
        while t < min(dur - 0.1, 2.5 * s):
            k = n_of(t)
            h = _contact(float(rng.uniform(0.0003, 0.002))) * float(rng.uniform(0.2, 1.0)) * np.exp(-t / (0.8 * s))
            exc[k: k + len(h)] += h[: max(0, n - k)]
            t += float(rng.exponential(0.06))
        freqs = np.exp(rng.uniform(np.log(300), np.log(6000), 14))
        deb = _excite(exc, _modal_ir(freqs, rng.uniform(0.005, 0.04, 14), rng.uniform(0.3, 1.0, 14), rng))
        x += 0.12 * deb / (np.max(np.abs(deb)) + 1e-12)
    x = sat(x, 1.3)
    if distance > 0:
        x = filt(x, "lowpass", 16000 * (1 - distance) ** 2 + 500, q=0.6, order=2)
    x = reverb(x, rt60=2.2 + 1.5 * distance, damp=2500, mix=0.25 + 0.4 * distance, size=2.0,
               seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.1), 0.0005, 0.4, -1)


@register
def laser(seed: Seed = 0, style: str = "retro", pitch: float = 1.0, dur: float = 0.3) -> Signal:
    """Лазер / бластер. style: retro (8-битный «пиу» вниз) | blaster (пружинистый sci-fi выстрел: дисперсионный
    свист вниз с металлическим эхом) | zap (электрический разряд)."""
    _choice("style", style, ("retro", "blaster", "zap"))
    check_positive(pitch, "pitch")
    check_positive(dur)
    rng = rng_from(seed)
    v = pitch * float(rng.uniform(0.94, 1.06))
    if style == "retro":
        x = osc.square(_sweep(1700 * v, 180 * v, dur, 0.6), dur, pw=0.35, rng=rng)
        x = filt(x, "lowpass", 7000) * env.perc(dur, 0.001, dur * 0.4)
        return _finish(x, 0.0005, 0.03, -2)
    if style == "zap":
        tt = t_axis(n_of(dur))
        car = 900 * v * (1 + 0.5 * env.drift(dur, 60.0, rng))
        x = osc.fm(car, 1.41, 6 * np.exp(-tt / (dur * 0.5)), dur, rng)
        x = x * (0.5 + 0.5 * (osc.noise(dur, "white", rng) > 0.2)) * env.perc(dur, 0.001, dur * 0.35)
        return _finish(filt(x, "highpass", 300), 0.0005, 0.03, -2)
    # blaster: несколько дисперсионных свистов (как от пружины), затем короткое металлическое эхо
    d = max(dur, 0.25)
    c = Canvas(d)
    for k in range(4):
        lag = 0.004 * k
        f = _sweep(5200 * v / (1 + 0.15 * k), 260 * v, d - lag, 0.35)
        c.add(osc.sine(f, d - lag, rng) * env.perc(d - lag, 0.0008, (d - lag) * 0.3) / (1 + k), lag)
    x = c.result()
    x = delay(x, time=0.028, feedback=0.45, mix=0.3, damp=4000)
    return _finish(trim_tail(x, -55, 0.02), 0.0005, 0.04, -2)


_GUNS = {   # треск: tau, срез; корпус: частота, tau; давление: tc; бас: tau, срез; хвост rt60;
    # mix: громкости слоёв (треск, корпус, давление, бас) - характер оружия
    "pistol": dict(crack=(0.0012, 1500), body=(1100, 0.012), press=0.006, boom=(0.07, 170), rt=1.8,
                   mix=(1.0, 1.3, 1.1, 0.5)),
    "rifle": dict(crack=(0.0009, 2200), body=(1500, 0.016), press=0.008, boom=(0.11, 140), rt=2.8,
                  mix=(1.5, 0.7, 1.5, 0.9)),
    "shotgun": dict(crack=(0.0022, 900), body=(600, 0.035), press=0.013, boom=(0.18, 110), rt=2.3,
                    mix=(0.6, 1.1, 1.9, 1.5)),
}


# вторая версия выстрела: (положительная фаза волны дульного выстрела, с; полоса и затухание «газового» хлопка;
# длительность толчка давления; затухание низкого гула; длина хвоста на улице, с; механика затвора)
_GUNS2 = {
# mix: громкости слоёв (волна, газы, толчок давления, гул): пистолет - сухой хлопок середины, дробовик - низ
    "pistol": dict(T=0.0005, gas=(1700.0, 0.011), punch=0.003, boom=0.07, tail=1.8, mech=True, bang=(0.02, 1900.0),
                   mix=(1.0, 1.1, 0.45, 0.25)),
    "rifle": dict(T=0.0008, gas=(1300.0, 0.016), punch=0.0045, boom=0.1, tail=2.6, mech=True, bang=(0.028, 1500.0),
                  mix=(1.2, 0.8, 0.8, 0.55)),
    "shotgun": dict(T=0.0013, gas=(800.0, 0.028), punch=0.007, boom=0.16, tail=2.2, mech=False, bang=(0.04, 800.0),
                    mix=(0.8, 0.6, 1.2, 1.2)),
}


GUN_TUNE = {"bang": 2.6, "gas": 0.3, "boom": 1.2, "mech": 0.4, "tail": 1.0}
"""Громкости слоёв второй версии выстрела (подбирались на слух)."""


def _friedlander(T: float, n: int) -> Signal:
    """Волна давления взрыва (форма Фридлендера): мгновенный скачок, спад через ноль за T и долгое
    слабое разрежение. Без высоты тона: это щелчок-удар, а не «пиу»."""
    t = t_axis(n)
    return (1 - t / T) * np.exp(-1.6 * t / T) * (t < 8 * T)


def _rolling_tail(x: Signal, length: float, r) -> Signal:
    """Хвост выстрела на улице: эхо от земли, деревьев и зданий - это сам выстрел, повторённый десятками
    отражений (пачки отражений приходят волнами, каждое следующее тише и темнее). Раньше хвост был шумом с
    волнами громкости - на слух это ветер."""
    n = len(x)
    ir = np.zeros(n)
    for _ in range(int(r.integers(5, 9))):                        # пачка: стена, опушка, дом
        c = float(r.uniform(0.12, length))
        w = float(r.uniform(0.01, 0.06))
        a = float(r.uniform(0.3, 1.0)) * np.exp(-c / (0.35 * length))
        for _k in range(int(r.integers(4, 12))):
            k = n_of(c + float(r.normal(0.0, w)))
            if n_of(0.09) <= k < n:
                ir[k] += a * float(r.uniform(0.2, 1.0)) * float(r.choice([-1.0, 1.0]))
    t = t_axis(n)
    near = filt(x, "lowpass", 6000, q=0.6, order=2)              # далёкое отражение: верх уходит, но не
    far = filt(x, "lowpass", 2000, q=0.6, order=2)               # весь (тёмный хвост звучал «глушителем»)
    k = np.exp(-t / (0.25 * length))
    y = fftconvolve(near, ir * k)[:n] + fftconvolve(far, ir * (1 - k))[:n]
    return y / (np.max(np.abs(y)) + 1e-12)


def _gunshot_real(kind: str, distance: float, indoor: bool, caliber: float, drive: float, echo: float,
                  rng) -> Signal:
    g = _GUNS2[kind]
    cal = caliber ** 0.5
    near = 1.0 - distance
    dur = 3.2
    n = n_of(dur)
    # 1) дульная волна + отражение от земли (через 1-4 мс, темнее)
    T = g["T"] * cal * float(rng.uniform(0.9, 1.1))
    blast = _friedlander(T, n)
    gd = n_of(float(rng.uniform(0.001, 0.004)))
    blast[gd:] += 0.6 * filt(blast, "lowpass", 3000)[: n - gd]
    # 2) хлопок газов: шум с мгновенной атакой и быстрым спадом
    gf, gt = g["gas"]
    gas = filt(osc.noise(dur, "white", rng), "bandpass", gf / cal * float(rng.uniform(0.85, 1.15)), q=0.7)
    gas *= env.perc(dur, 0.0002, gt * cal)
    # 3) толчок давления и низкий гул (без синуса с падением высоты)
    press = np.zeros(n)
    pw = _pressure(g["punch"] * cal)
    press[: len(pw)] = pw
    press = filt(press, "lowpass", 300, q=0.7)
    boom = filt(osc.noise(dur, "brown", rng), "lowpass", 160 / cal, q=0.8) * env.perc(dur, 0.002, g["boom"] * cal)
    # 4) «бах»: громкий удар в середине 150-1500 Гц (без него слышны только шипение газов и механика -
    # «как с глушителем», так оценил слушатель)
    bd, bf = g["bang"]
    bang = filt(filt(osc.noise(dur, "white", rng), "lowpass", bf / cal, q=0.7), "highpass", 140, q=0.7)
    bang *= env.perc(dur, 0.0003, bd * cal)
    mb, mg, mp, mo = g["mix"]
    x = (mb * near * _norm(blast) + GUN_TUNE["gas"] * mg * _norm(gas) + mp * (1 + 0.4 * distance) * _norm(press)
         + GUN_TUNE["boom"] * mo * _norm(boom) + GUN_TUNE["bang"] * (0.6 + 0.4 * near) * _norm(bang))
    if kind == "rifle" and distance < 0.7:   # сверхзвуковая пуля: N-волна чуть раньше дульной
        m = n_of(0.0004)
        x[:m] += 1.0 * near * np.linspace(1.0, -1.0, m)
    if g["mech"] and distance < 0.5:         # затвор: два металлических щелчка
        for tm, a in ((float(rng.uniform(0.03, 0.05)), 0.08 * GUN_TUNE["mech"]),
                      (float(rng.uniform(0.07, 0.1)), 0.05 * GUN_TUNE["mech"])):
            e = np.zeros(n)
            k = n_of(tm)
            e[k: k + n_of(0.0003)] = 1.0
            fr = np.exp(rng.uniform(np.log(1800), np.log(9000), 10))
            x += a * near * _norm(_excite(e, _modal_ir(fr, rng.uniform(0.003, 0.015, 10), rng.uniform(0.4, 1, 10),
                                                         rng)))
    # микрофон рядом с выстрелом перегружается: жёсткое ограничение даёт «плотность» удара
    x = np.tanh(x * (2.0 + 6.0 * drive)) / np.tanh(2.0 + 6.0 * drive)
    if distance > 0:
        x = filt(x, "lowpass", 14000 * near ** 2 + 700, q=0.6, order=2)
    seeds = rng.integers(1 << 30, size=3)
    if indoor:
        c = Canvas(dur, stereo=True)
        c.add(to_st(x))
        for _ in range(int(rng.integers(4, 8))):                     # ранние отражения от стен
            c.add(pan(filt(x, "lowpass", 6000) * float(rng.uniform(0.15, 0.35)), float(rng.uniform(-0.8, 0.8))),
                  float(rng.uniform(0.004, 0.035)))
        y = reverb(c.result(), rt60=0.5 + 0.25 * cal, damp=7000, mix=0.4, size=0.7, seed=int(seeds[0]))
    elif 0.18 * echo + 0.45 * distance > 0:   # раскаты на улице: по умолчанию нет (слушателю сухой выстрел
        L = g["tail"] * (0.8 + 0.4 * distance)  # понравился больше), издалека слышно в основном эхо
        tl = np.stack([_rolling_tail(x, L, np.random.default_rng(int(sd))) for sd in seeds[:2]], axis=1)
        tl = tl / (np.max(np.abs(tl)) + 1e-12) * (0.18 * echo + 0.45 * distance) * GUN_TUNE["tail"]
        y = to_st(x) + tl
    else:
        y = to_st(x)
    return _finish(trim_tail(y, -60, 0.1), 0.0002, 0.3, -1)


@register
def gunshot(seed: Seed = 0, kind: str = "pistol", distance: float = 0.0, indoor: bool = False,
            caliber: float = 1.0, drive: float = 0.7, style: str = "real", echo: float = 0.0) -> Signal:
    """Выстрел. kind: pistol (сухой резкий) | rifle (громче, сверхзвуковой щелчок пули, долгий хвост) | shotgun
    (тупой, басовитый, широкий). Слои: треск, корпус, волна давления, бас газов, механика затвора; всё через
    перегруз, как у микрофона рядом с выстрелом. caliber - калибр (больше - ниже и тяжелее); drive 0..1 -
    перегруз; distance 0..1 - вдали (верх уходит, остаётся глухой хлопок и эхо); indoor - в помещении.
    echo 0..3 - раскаты эха на улице (по умолчанию 0: сухой выстрел; издалека эхо есть всегда).
    style: real - вторая версия (волна давления Фридлендера, хлопок газов, эхо на улице из отражений самого выстрела);
    classic - первая (одному слушателю показалась непригодной)."""
    _choice("kind", kind, tuple(_GUNS))
    _choice("style", style, ("real", "classic"))
    check_positive(caliber, "caliber")
    distance = float(np.clip(distance, 0.0, 1.0))
    drive = float(np.clip(drive, 0.0, 1.0))
    rng = rng_from(seed)
    if style == "real":
        return _gunshot_real(kind, distance, indoor, caliber, drive, float(np.clip(echo, 0.0, 3.0)), rng)
    g = _GUNS[kind]
    v = lambda: float(rng.uniform(0.88, 1.12))  # noqa: E731  (разброс между выстрелами)
    cal = caliber ** 0.5
    dur = 1.2
    n = n_of(dur)
    ctau, chp = g["crack"]
    crack = filt(osc.noise(dur, "white", rng) * env.perc(dur, 0.0001, ctau * v()), "highpass", chp * v(), q=0.6)
    bf, btau = g["body"]
    body = filt(osc.noise(dur, "white", rng), "bandpass", bf * v() / cal, q=0.9) * env.perc(dur, 0.0003, btau * v())
    press = np.zeros(n)
    pw = _pressure(g["press"] * cal * v())
    press[: len(pw)] = pw
    press = filt(press, "lowpass", 400, q=0.7)
    boom_tau, boom_f = g["boom"]
    boom = filt(osc.noise(dur, "brown", rng), "lowpass", boom_f / cal, q=0.9) * env.perc(dur, 0.001, boom_tau * cal)
    near = 1.0 - distance
    mc, mb, mp, mo = g["mix"]
    x = (mc * near * _norm(crack) + mb * _norm(body) + mp * (1 + 0.3 * distance) * _norm(press)
         + mo * _norm(boom))
    if kind == "rifle" and distance < 0.7:   # N-волна пули: двухполярный щелчок до выстрела
        m = n_of(0.0004)
        x[:m] += 0.9 * np.linspace(1.0, -1.0, m)
    if distance < 0.5:                       # механика: затвор/гильза
        k = n_of(float(rng.uniform(0.05, 0.09)))
        e = np.zeros(n)
        e[k: k + n_of(0.0003)] = 1.0
        freqs = np.exp(rng.uniform(np.log(1500), np.log(8000), 8))
        mech = _excite(e, _modal_ir(freqs, rng.uniform(0.004, 0.02, 8), rng.uniform(0.4, 1.0, 8), rng))
        x += 0.07 * _norm(mech)
    x = sat(x * (1 + 2.5 * drive), 1 + 1.5 * drive)                   # перегруз: плотный, «бьющий» выстрел
    if distance > 0:
        x = filt(x, "lowpass", 14000 * near ** 2 + 600, q=0.6, order=2)
    if indoor:
        x = reverb(x, rt60=0.9, damp=6000, mix=0.35, size=0.7, seed=int(rng.integers(1 << 30)))
    else:
        c = Canvas(stereo=True)
        c.add(x)
        for _ in range(int(rng.integers(2, 4))):               # эхо от зданий/кромки леса
            echo = filt(x, "lowpass", 1800, q=0.6) * float(rng.uniform(0.08, 0.2))
            c.add(pan(echo, float(rng.uniform(-0.7, 0.7))), float(rng.uniform(0.15, 0.7)))
        x = reverb(c.result(), rt60=g["rt"], damp=2500, mix=0.18 + 0.35 * distance, size=2.5, predelay=0.05,
                   seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.1), 0.0002, 0.3, -1)


# ============================================================ джинглы
_JINGLES = {   # (полутоны от тоники, начало в долях, длительность в долях); гамма - из kind
    "win": ([(0, 0, .5), (4, .5, .5), (7, 1, .5), (12, 1.5, .5), (9, 2.5, .5), (11, 3, .5), (12, 3.5, 2.5)], "major"),
    "levelup": ([(s, i * .25, .3) for i, s in enumerate([0, 2, 4, 5, 7, 9, 11])] + [(12, 1.75, 2.0)], "major"),
    "lose": ([(7, 0, 1), (6, 1, 1), (5, 2, 1), (4, 3, 3)], "minor"),
    "gameover": ([(7, 0, 1), (8, 1, 1), (7, 2, 1), (3, 3, 1), (2, 4, 1), (0, 5, 3)], "minor"),
    "doom": ([(12, 0, .75), (7, .75, .75), (3, 1.5, .75), (0, 2.25, .75), (-1, 3, .5), (0, 3.5, 3)], "minor"),
    "start": ([(0, 0, .5), (0, .5, .25), (7, 1, .75), (12, 2, 2)], "major"),
    "secret": ([(0, 0, .5), (4, .5, .5), (8, 1, .5), (14, 1.5, 2.5)], "whole"),
}
_BASS = {"win": [(0, 0, 1.5), (5, 1.5, 1), (7, 2.5, 1), (0, 3.5, 2.5)], "levelup": [(0, 0, 1.75), (0, 1.75, 2)],
         "lose": [(0, 0, 2), (-4, 2, 4)], "gameover": [(0, 0, 2), (-4, 2, 2), (-5, 4, 1), (0, 5, 3)],
         "doom": [(0, 0, 1.5), (-4, 1.5, 1.5), (-5, 3, 3.5)],
         "start": [(0, 0, 1), (-5, 1, 1), (0, 2, 2)], "secret": [(0, 0, 4)]}


@register
def jingle(seed: Seed = 0, kind: str = "win", style: str = "retro", tempo: float = 1.0) -> Signal:
    """Короткая музыкальная фраза-событие. kind: win | levelup | lose | gameover | start | secret | doom
    (зловещий спуск с проседающим концом; первая версия gameover);
    style: retro (8-битная мелодия с басом) | bright (колокольчики и щипковые) | dark (рояль и струнные, для
    мрачных игр). tempo - множитель скорости."""
    _choice("kind", kind, tuple(_JINGLES))
    _choice("style", style, ("retro", "bright", "dark"))
    check_positive(tempo, "tempo")
    from .music.instruments import play
    rng = rng_from(seed)
    mel, _mode = _JINGLES[kind]
    beat = 60.0 / {"win": 150.0, "levelup": 150.0, "start": 150.0, "gameover": 84.0}.get(kind, 96.0) / tempo
    root_m = int(rng.integers(0, 7)) + (72 if style == "retro" else 67)
    hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)  # noqa: E731
    c = Canvas()
    for semi, st, d in mel:
        f = hz(root_m + semi)
        if style == "retro":
            x = _tone("retro", f, d * beat * 0.92, rng, 0.9)
            if kind in ("lose", "doom") and st == mel[-1][1]:   # «ваа-ваа»: последний тон проседает
                x = osc.square(f * 2 ** (-0.6 * np.linspace(0, 1, len(x)) ** 2), len(x) / SR, pw=0.5, rng=rng)
                x = filt(x, "lowpass", 5000) * env.adsr(len(x) / SR, 0.004, 0.1, 0.6, 0.2) * 0.6
        elif style == "bright":
            x = play("music_box" if f > 600 else "pluck", f, d * beat, 0.8, rng)
        else:
            x = play("felt_piano", f, d * beat * 1.5, 0.7, rng)
        c.add(x, st * beat)
    for semi, st, d in _BASS[kind]:
        f = hz(root_m - 24 + semi)
        if style == "retro":
            x = osc.tri(f, d * beat * 0.95, rng) * env.adsr(d * beat * 0.95, 0.003, 0.05, 0.8, 0.05) * 0.5
        elif style == "bright":
            x = play("pluck", f, d * beat, 0.6, rng) * 0.7
        else:
            x = play("strings", f, d * beat * 1.2, 0.5, rng) * 0.6
        c.add(x, st * beat)
    x = c.result()
    if style != "retro":
        x = reverb(x, rt60=1.6 if style == "dark" else 1.0, damp=5000, mix=0.25, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60, 0.05), 0.002, 0.15, -1)

