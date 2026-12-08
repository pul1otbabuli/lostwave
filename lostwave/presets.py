"""Готовые хоррор-звуки. Каждый пресет: f(seed=0, **параметры) -> np.ndarray (моно или стерео).

Принципы, по которым они сделаны (и которым стоит следовать в своих звуках):
  1. Слои: тело (низ) + текстура (шум/трение) + щелчок/атака (верх) + пространство.
  2. Шум в каждом слое - чистые осцилляторы звучат как «пищалка».
  3. Всё движется: питч падает, срез фильтра гуляет, громкость дышит (env.drift).
  4. Случайность от seed: каждый вызов с другим seed - другой, но того же характера звук.
  5. Грязь: лёгкое насыщение + реверб склеивают слои в один звук.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from . import env, osc
from .core import (
    SR,
    Canvas,
    Seed,
    Signal,
    check_positive,
    fade,
    loopable,
    mix,
    n_of,
    normalize,
    pan,
    rng_from,
    t_axis,
    trim_tail,
)
from .fx import bitcrush, dc_block, filt, reverb, sat, tremolo

Preset = Callable[..., Signal]
REGISTRY: Dict[str, Preset] = {}
"""Все пресеты по имени: ``REGISTRY["creak"](seed=3, material="metal")``."""

LOOP_SEARCH = 0.05
"""Сколько секунд (максимум) петли drone/ambience могут быть длиннее dur: подбор фазы шва."""


def register(fn: Preset) -> Preset:
    """Декоратор: добавить функцию-пресет в REGISTRY под её именем."""
    REGISTRY[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------ помощники
def _thump(f0: float, f1: float, dur: float, tau: float, bend: float = 0.03, rng: Seed = None) -> Signal:
    """Низкий «бум»: синус с быстрым падением высоты f0 -> f1, затухание tau, мягкий конец."""
    t = t_axis(n_of(dur))
    f = f1 + (f0 - f1) * np.exp(-t / bend)
    return fade(osc.sine(f, dur, rng) * env.decay(dur, tau), 0.0, min(0.05, dur / 4))


def _burst(dur: float, tau: float, color: str = "white", rng: Seed = None, attack: float = 0.0005) -> Signal:
    """Короткий шумовой всплеск (щелчок, атака)."""
    return osc.noise(dur, color, rng) * env.perc(dur, attack, tau)


def _stickslip(dur: float, rate, rng: Seed, jitter: float = 0.6, rough: float = 0.6) -> Signal:
    """Трение «прилипание-скольжение»: поезд неровных импульсов."""
    return osc.impulses(dur, rate, rng, jitter=jitter, amp_var=rough)


def _resonate(x: Signal, freqs: Sequence[float], qs: Sequence[float], gains: Sequence[float],
              mod: Optional[Signal] = None) -> Signal:
    """Пропустить сигнал через банк резонаторов (формант дерева/металла/рта)."""
    out = np.zeros_like(x)
    for f, q, g in zip(freqs, qs, gains):
        fc = f if mod is None else f * mod
        out += g * filt(x, "bandpass", fc, q=q)
    return out


def _modal_layer(freqs, taus, amps, dur: float, rng: Seed) -> Signal:
    """Модальный слой с мягким концом (без щелчка, если моды не успели затухнуть)."""
    return fade(osc.modal(freqs, taus, amps, dur, rng), 0.0, min(0.25, dur / 3))


def _add_head(x: Signal, y: Signal) -> Signal:
    """x[:len(y)] += y с защитой от разной длины (x не удлиняется)."""
    k = min(len(x), len(y))
    x[:k] += y[:k]
    return x


def _render_loop(render: Callable[[float], Signal], dur: float, xfade: float, preroll: float = 2.5) -> Signal:
    """Отрендерить длиннее, срезать разгон реверба, убрать DC и сделать бесшовную петлю
    (длина dur .. dur + LOOP_SEARCH)."""
    total = dur + xfade + preroll + LOOP_SEARCH
    x = dc_block(render(total))
    a = n_of(preroll)
    x = x[a: a + n_of(dur + xfade + LOOP_SEARCH)]
    return loopable(x, xfade, search=LOOP_SEARCH)


def _finish(x: Signal, fin: float, fout: float, peak: float) -> Signal:
    """Финал одиночного звука: убрать DC, фейды, нормализация пика."""
    return normalize(fade(dc_block(x), fin, fout), peak)


# ------------------------------------------------------------------ пресеты
@register
def drone(seed: Seed = 0, dur: float = 12.0, root: float = 41.2, dark: float = 0.6, tension: float = 0.35,
          loop: bool = True) -> Signal:
    """Тёмный гудящий дрон-фон. root - основной тон (Гц), dark 0..1 - глухость, tension 0..1 - диссонанс.

    loop=True: бесшовная петля длиной dur..dur+0.05 с (шов подбирается по фазе низких тонов).
    """
    check_positive(dur)
    check_positive(root, "root")
    rng = rng_from(seed)

    def render(total: float) -> Signal:
        sub = osc.sine(root * (1 + 0.004 * env.drift(total, 0.15, rng)), total, rng) * 0.9
        saws = np.zeros(n_of(total))
        for _ in range(4):
            cents = rng.uniform(-22, 22)
            octv = rng.choice([1, 2])
            f = root * octv * 2 ** (cents / 1200) * (1 + 0.004 * env.drift(total, rng.uniform(0.1, 0.4), rng))
            saws += osc.saw(f, total, rng) * 0.18
        cutoff = (180 + 1800 * (1 - dark)) * 2 ** (env.drift(total, 0.12, rng) * 1.2)
        pad = filt(saws, "lowpass", cutoff, q=1.3, order=2)
        dis = np.zeros(n_of(total))
        if tension > 0:
            for semi in rng.choice([1, 6, 10, 13], size=2, replace=False):
                f = root * 2 * 2 ** (semi / 12) * (1 + 0.003 * env.drift(total, 0.2, rng))
                swell = 0.5 + 0.5 * env.drift(total, 0.1, rng)
                dis += filt(osc.saw(f, total, rng), "lowpass", 600, order=2) * swell * tension * 0.35
        bed = filt(osc.noise(total, "pink", rng), "lowpass", 450, order=2) * (0.12 + 0.07 * env.drift(total, 0.2, rng))
        x = sat(sub + pad + dis + bed, 1.5)
        return reverb(x, rt60=4.0, damp=2500, mix=0.35, seed=int(rng.integers(1 << 30)))

    if loop:
        x = _render_loop(render, dur, xfade=min(2.0, dur / 4))
        return normalize(x, -6)
    return _finish(trim_tail(render(dur), -60), 0.5, 1.5, -6)


@register
def heartbeat(seed: Seed = 0, dur: float = 8.0, bpm: float = 62.0, intensity: float = 0.7,
              muffled: float = 0.5) -> Signal:
    """Сердцебиение «лаб-даб» с неровностями ритма. intensity - сила, muffled - «под водой/в груди»."""
    check_positive(dur)
    check_positive(bpm, "bpm")
    rng = rng_from(seed)
    c = Canvas(dur + 1.0)
    period = 60.0 / bpm
    t = rng.uniform(0.05, 0.2)
    while t < max(dur - 0.45, 0.0) or t == 0:  # не начинать удар, который не успеет прозвучать
        p = period * rng.uniform(0.94, 1.06)
        for k, (delay, amp) in enumerate([(0.0, 1.0), (0.26 + rng.uniform(-0.02, 0.03), 0.7)]):
            f0 = rng.uniform(85, 105) * (1 - 0.15 * k)
            body = _thump(f0, f0 * 0.5, 0.35, 0.07 + 0.03 * intensity, 0.04, rng)
            tick = filt(_burst(0.05, 0.012, rng=rng), "lowpass", 400 + 600 * (1 - muffled), order=2) * 0.35
            c.add(mix(body, tick), t + delay, amp * rng.uniform(0.85, 1.0) * (0.5 + 0.5 * intensity))
        t += p
    x = c.result()[: n_of(dur)]
    x = filt(x, "lowpass", max(900 - 500 * muffled, 60.0), order=2)
    x = filt(x, "lowshelf", 120, gain_db=4)
    x = reverb(x, rt60=0.9, damp=1500, mix=0.18, seed=int(rng.integers(1 << 30)), stereo=False)
    return _finish(x[: n_of(dur)], 0.01, 0.1, -3)


@register
def creak(seed: Seed = 0, dur: float = 1.6, pitch: float = 170.0, rough: float = 0.6, material: str = "wood",
          room: float = 0.25) -> Signal:
    """Скрип двери/половицы/ржавого шарнира. material: wood | metal. room=0 - сухой моно-звук."""
    check_positive(dur)
    if material not in ("wood", "metal"):
        raise ValueError("material: wood | metal")
    rng = rng_from(seed)
    n = n_of(dur)
    contour = env.points([(0, rng.uniform(0.6, 0.9)), (dur * rng.uniform(0.35, 0.65), rng.uniform(1.05, 1.3)),
                          (dur, rng.uniform(0.7, 1.0))], dur)
    rate = pitch * contour * 2 ** (env.drift(dur, 4.0, rng) * 0.3)
    imp = _stickslip(dur, rate, rng, jitter=0.7, rough=rough)
    if material == "metal":
        freqs = [rng.uniform(900, 1300), rng.uniform(2100, 2900), rng.uniform(3800, 5200)]
        qs, gains = [40, 30, 25], [1.0, 0.7, 0.5]
    else:
        freqs = [rng.uniform(340, 480), rng.uniform(780, 1050), rng.uniform(1500, 2000)]
        qs, gains = [18, 12, 10], [1.0, 0.8, 0.45]
    body = _resonate(imp, freqs, qs, gains, mod=0.85 + 0.3 * (contour - 0.6))
    air = filt(osc.noise(dur, "white", rng), "bandpass", freqs[1], q=2) * 0.04
    amp = np.sin(np.pi * t_axis(n) / dur) ** 0.6 * (0.7 + 0.3 * np.abs(env.drift(dur, 3.0, rng)))
    x = sat((body + air) * amp, 1.6)
    x = filt(x, "highpass", 80)
    if room > 0:
        x = reverb(x, rt60=1.2, mix=room, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.02, 0.1, -3)


@register
def impact(seed: Seed = 0, size: float = 1.0, dur: float = 3.0, metal: float = 0.0, room: float = 0.35) -> Signal:
    """Тяжёлый удар/хлопок двери/падение. size - размер (1 = дверь, 2+ = взрыв/обвал), metal 0..1.

    dur - максимальная длина сухого звука (резонанс обрезается мягким фейдом); реверб добавляет хвост.
    """
    check_positive(dur)
    check_positive(size, "size")
    rng = rng_from(seed)
    body = _thump(rng.uniform(75, 95) / size ** 0.5, rng.uniform(32, 42) / size ** 0.4, min(1.2, dur),
                  0.18 * size, 0.05, rng)
    sw = 6000 * np.exp(-t_axis(n_of(0.35)) / 0.05) + 250
    slap = filt(_burst(0.35, 0.05 * size, rng=rng), "lowpass", sw, q=0.8, order=2)
    click = filt(_burst(0.02, 0.003, rng=rng), "highpass", 2500)
    base = rng.uniform(95, 170) / size ** 0.5 * (1 + 3 * metal)
    ratios = np.array([1.0, 2.32, 3.87, 5.71, 8.13]) * (1 + 0.04 * rng.standard_normal(5))
    taus = np.array([0.30, 0.2, 0.14, 0.09, 0.06]) * size * (1 + 4 * metal)
    modes = _modal_layer(base * ratios, taus, [0.5, 0.4, 0.3, 0.2, 0.15], dur, rng)
    x = mix(body * 0.9, slap * 0.8, click * 0.4, modes * (0.25 + 0.5 * metal))
    x = dc_block(sat(x, 1.8, asym=0.1))
    if room > 0:
        x = reverb(x, rt60=1.5 + 0.75 * size, damp=3000, mix=room, size=1.2, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -65), 0.001, 0.2, -1.5)


@register
def footstep(seed: Seed = 0, surface: str = "concrete", weight: float = 1.0, room: float = 0.0) -> Signal:
    """Один шаг. surface: concrete | wood | metal | gravel. Для игры рендерьте 6-10 вариантов (разные seed)."""
    if surface not in ("concrete", "wood", "metal", "gravel"):
        raise ValueError("surface: concrete | wood | metal | gravel")
    rng = rng_from(seed)
    w = weight * rng.uniform(0.85, 1.15)
    c = Canvas(0.7)
    heel_f = rng.uniform(150, 230)
    if surface == "gravel":
        c.add(_thump(heel_f * 0.7, 60, 0.15, 0.04 * w, rng=rng), 0, 0.6)
        for _ in range(int(rng.uniform(35, 65))):
            tg = 0.3 * rng.random() ** 1.4
            g = filt(_burst(0.03, rng.uniform(0.003, 0.012), rng=rng), "bandpass", rng.uniform(1800, 6500), q=1.2)
            c.add(g, tg, rng.uniform(0.2, 1.0) * (1 - tg / 0.4))
    else:
        heel = _thump(heel_f, rng.uniform(65, 90), 0.15, 0.035 * w, rng=rng) * 0.9
        slap = filt(_burst(0.08, 0.02, rng=rng), "lowpass", rng.uniform(1400, 2600), order=2) * 0.6
        click = filt(_burst(0.02, 0.004, rng=rng), "highpass", 2500) * 0.35
        parts = [heel, slap, click]
        if surface == "wood":
            parts.append(_modal_layer([rng.uniform(190, 260), rng.uniform(400, 540)], [0.09, 0.06], [0.5, 0.3],
                                      0.4, rng))
        elif surface == "metal":
            f0 = rng.uniform(450, 900)
            parts = [heel * 0.5, click * 1.2,
                     _modal_layer(f0 * np.array([1, 2.76, 5.4]), [0.28, 0.16, 0.08], [0.6, 0.4, 0.25], 0.8, rng)]
        c.add(mix(*parts), 0.0)
        toe_t = rng.uniform(0.07, 0.12)
        toe = filt(_burst(0.07, 0.02, rng=rng), "bandpass", rng.uniform(900, 1600), q=0.8) * 0.45
        c.add(mix(toe, _thump(heel_f * 1.2, 80, 0.08, 0.02, rng=rng) * 0.3), toe_t, 0.8)
    x = filt(c.result(), "highpass", 45)
    if room > 0:
        x = reverb(x, rt60=0.7, mix=room, seed=int(rng.integers(1 << 30)), stereo=False)
    return _finish(trim_tail(x, -50), 0.001, 0.03, -4)


@register
def whisper(seed: Seed = 0, dur: float = 4.0, intensity: float = 0.8, voices: int = 2) -> Signal:
    """Шёпот-бормотание без слов (формантный шум). Несколько «голосов» с разной панорамой."""
    check_positive(dur)
    if int(voices) < 1:
        raise ValueError("voices должен быть >= 1")
    rng = rng_from(seed)
    vowels = [(730, 1090), (270, 2290), (300, 870), (570, 840), (660, 1720), (520, 1190)]
    out = []
    for _ in range(int(voices)):
        nz = osc.noise(dur, "white", rng)
        syl = max(1, int(dur * rng.uniform(3.0, 5.0)))
        margin = min(0.1, dur / 4)
        centers = np.sort(rng.uniform(margin, dur - margin, syl))
        lens = rng.uniform(0.08, 0.22, syl)
        amps = rng.uniform(0.4, 1.0, syl)
        pick = [vowels[i] for i in rng.integers(0, len(vowels), syl)]
        f1 = env.points([(c_, p[0] * rng.uniform(0.92, 1.08)) for c_, p in zip(centers, pick)], dur)
        f2 = env.points([(c_, p[1] * rng.uniform(0.92, 1.08)) for c_, p in zip(centers, pick)], dur)
        voice = (filt(nz, "bandpass", f1, q=6) * 1.0 + filt(nz, "bandpass", f2, q=8) * 0.8 +
                 filt(nz, "highpass", 4500) * 0.25)
        voice = voice * env.window_bursts(dur, centers, lens, amps)
        out.append(pan(voice, env.drift(dur, 0.4, rng) * 0.9))
    x = mix(*out) * intensity
    x = filt(x, "highpass", 250)
    x = reverb(x, rt60=2.5, damp=4000, mix=0.35, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.05, 0.4, -6)


@register
def scrape(seed: Seed = 0, dur: float = 2.5, pitch: float = 420.0, pressure: float = 0.6) -> Signal:
    """Скрежет металла по металлу/камню (волочение, цепь, ржавая петля)."""
    check_positive(dur)
    rng = rng_from(seed)
    n = n_of(dur)
    contour = env.points([(0, 0.7), (dur * 0.4, rng.uniform(1.0, 1.4)), (dur, 0.6)], dur)
    imp = _stickslip(dur, pitch * contour * 2 ** (env.drift(dur, 5.0, rng) * 0.4), rng, jitter=0.9, rough=0.8)
    f0 = rng.uniform(1500, 2400)
    ring = _resonate(imp, [f0, f0 * 1.9, f0 * 2.7, f0 * 3.9], [30, 25, 20, 15], [1.0, 0.7, 0.5, 0.35],
                     mod=0.9 + 0.2 * np.abs(env.drift(dur, 3.0, rng)))
    grit = filt(osc.noise(dur, "white", rng), "highpass", 3500) * (0.15 + 0.15 * pressure)
    amp = np.sin(np.pi * t_axis(n) / dur) ** 0.5 * (0.5 + 0.5 * np.abs(env.drift(dur, 2.5, rng)))
    x = sat((ring * 0.6 + grit) * amp, 1.5 + 2 * pressure)
    x = filt(x, "highpass", 300)
    x = reverb(x, rt60=1.8, mix=0.25, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.02, 0.15, -4)


@register
def static(seed: Seed = 0, dur: float = 4.0, crackle: float = 0.5, whine: float = 0.3, lofi: bool = True) -> Signal:
    """Помехи радио/ТВ: фильтрованный шум, потрескивание, дрейфующий свист."""
    check_positive(dur)
    rng = rng_from(seed)
    n = n_of(dur)
    nz = filt(osc.noise(dur, "white", rng), "highpass", 300)
    nz = filt(nz, "lowpass", 5000, order=2)
    gate = 0.5 + 0.5 * env.drift(dur, 3.0, rng)
    hiss = nz * (0.25 + 0.5 * gate)
    cr = osc.impulses(dur, 40 * crackle + 1, rng, jitter=1.0, amp_var=0.9)
    cr = np.where(rng.random(n) < 0.5, cr, 0) * rng.uniform(0.3, 1.0, n)
    cr = filt(cr, "highpass", 900) * 3.0
    wf = 1800 + 1500 * env.drift(dur, 0.6, rng)
    wh = osc.fm(wf, 0.5, 1.5 * np.abs(env.drift(dur, 1.0, rng)), dur, rng) * whine * 0.2
    wh *= np.clip(env.drift(dur, 0.8, rng) + 0.3, 0, 1)
    x = hiss + cr * crackle + wh
    if lofi:
        x = bitcrush(x, bits=10, down=3)
    x = sat(x, 1.8)
    x = filt(x, "bandpass", 1600, q=0.4)
    return _finish(x, 0.02, 0.1, -6)


@register
def fluorescent(seed: Seed = 0, dur: float = 6.0, mains: float = 50.0, flicker: float = 0.6) -> Signal:
    """Гул и мерцание люминесцентной лампы. mains: 50 (Европа/СНГ) или 60 Гц (США)."""
    check_positive(dur)
    check_positive(mains, "mains")
    rng = rng_from(seed)
    n = n_of(dur)
    hum = np.zeros(n)
    for k in range(1, 14):
        hum += osc.sine(2 * mains * k * (1 + 0.0004 * env.drift(dur, 0.3, rng)), dur, rng) * (1.0 / k ** 0.9)
    hum = dc_block(sat(hum * 0.6, 2.0, asym=0.2), 20.0)
    buzz = filt(osc.noise(dur, "white", rng), "bandpass", 2200, q=2) * 0.08
    gate = np.ones(n)
    clicks = Canvas(dur)
    for _ in range(int(flicker * dur / 1.5)):
        s = rng.uniform(0.3, max(dur - 1.0, 0.4))
        L = rng.uniform(0.1, 0.5)
        t = s
        while t < s + L:
            step = rng.uniform(0.012, 0.045)
            on = rng.random() < 0.45
            a, b = int(t * SR), min(int((t + step) * SR), n)
            gate[a:b] = 1.0 if on else rng.uniform(0.0, 0.15)
            clicks.add(_burst(0.01, 0.002, rng=rng) * 0.6, t)
            t += step
    gate = filt(gate, "lowpass", 600)
    x = (hum + buzz * (1 + 3 * (1 - gate))) * gate
    x = x + filt(clicks.result()[:n], "highpass", 1500) * 0.5
    return _finish(x, 0.05, 0.1, -8)


@register
def stinger(seed: Seed = 0, dur: float = 4.0, pitch: float = 520.0, pre: float = 0.9) -> Signal:
    """Шок-звук (jump scare): нарастание шума -> удар -> визжащий диссонанс."""
    check_positive(dur)
    check_positive(pre, "pre")
    rng = rng_from(seed)
    c = Canvas(pre + dur, stereo=True)
    rn = n_of(pre)
    sweep = 300 * (6000 / 300) ** (np.linspace(0, 1, rn) ** 2)
    riser = filt(osc.noise(pre, "white", rng), "bandpass", sweep, q=1.5) * np.linspace(0, 1, rn) ** 2.5
    c.add(pan(riser, np.linspace(-0.4, 0.4, rn)), 0, 0.5)
    c.add(impact(int(rng.integers(1 << 30)), size=1.6, dur=2.5, metal=0.3, room=0.0), pre, 1.0)
    shriek = np.zeros(n_of(dur))
    for semi in [0, 1, 6, 13, 18]:
        f = pitch * 2 ** ((semi + rng.uniform(-0.25, 0.25)) / 12)
        glide = env.points([(0, -0.3), (0.25, 0.0), (dur, 0.12)], dur, ease=True)
        gl = f * 2 ** glide * (1 + 0.01 * env.drift(dur, 6, rng))
        shriek += osc.saw(gl, dur, rng) * 0.2
    shriek = tremolo(shriek, 27.0, 0.4)
    shriek = filt(sat(shriek, 5.0), "highpass", 250)
    shriek = fade(shriek * env.perc(dur, 0.01, dur * 0.3), 0.0, min(0.5, dur / 3))
    c.add(shriek, pre, 0.55)
    x = reverb(c.result(), rt60=4.5, damp=3500, mix=0.3, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -60), 0.001, 0.4, -1.0)


@register
def drip(seed: Seed = 0, room: float = 0.5) -> Signal:
    """Одна капля. room=0 - сухой моно-звук. Для подвала: в ambience или рандомом с паузами 2-9 с."""
    rng = rng_from(seed)
    f0 = rng.uniform(900, 1700)
    t = t_axis(n_of(0.25))
    f = f0 * (1 + 0.45 * (1 - np.exp(-t / 0.012)))
    x = osc.sine(f, 0.25, rng) * env.perc(0.25, 0.0008, 0.03)
    x = _add_head(x, _burst(0.01, 0.002, rng=rng) * 0.15)
    x = filt(x, "highpass", 500)
    rv_seed = int(rng.integers(1 << 30))
    if room > 0:
        x = reverb(x, rt60=3.0, damp=3500, mix=room, size=1.5, seed=rv_seed)
    return _finish(trim_tail(x, -60), 0.001, 0.1, -6)


@register
def ambience(seed: Seed = 0, dur: float = 20.0, drips: bool = True, rumble: bool = True, loop: bool = True) -> Signal:
    """Фон помещения: ветер/вентиляция, низкий гул, редкие капли и далёкие глухие удары.

    loop=True: бесшовная петля длиной dur..dur+0.05 с.
    """
    check_positive(dur)
    rng = rng_from(seed)

    def render(total: float) -> Signal:
        cut = 260 * 2 ** (env.drift(total, 0.15, rng) * 0.8)
        air = filt(osc.noise(total, "pink", rng), "lowpass", cut, q=0.9, order=2)
        air *= 0.25 + 0.12 * env.drift(total, 0.2, rng)
        hiss_f = 1800 * 2 ** (env.drift(total, 0.1, rng) * 0.5)
        hiss = filt(osc.noise(total, "white", rng), "bandpass", hiss_f, q=0.7) * 0.03
        low = np.zeros(n_of(total))
        if rumble:
            low = osc.sine(rng.uniform(28, 42) * (1 + 0.01 * env.drift(total, 0.1, rng)), total, rng) * 0.35
        c = Canvas(total, stereo=True)
        c.add(pan(air + hiss + low, env.drift(total, 0.1, rng) * 0.3), 0)
        if drips:
            t = rng.uniform(1.0, 4.0)
            while t < total - 1:
                d = drip(int(rng.integers(1 << 30)), room=0.6)
                c.add(pan(d, rng.uniform(-0.9, 0.9)), t, rng.uniform(0.08, 0.3))
                t += rng.uniform(2.5, 9.0)
        for _ in range(int(total / 12)):
            boom = impact(int(rng.integers(1 << 30)), size=rng.uniform(1.0, 1.8), room=0.0)
            far = filt(boom, "lowpass", 280, order=2)
            c.add(pan(far, rng.uniform(-1, 1)), rng.uniform(1, max(total - 3, 1.5)), rng.uniform(0.15, 0.35))
        x = c.result()[: n_of(total)]
        return reverb(x, rt60=2.8, damp=2500, mix=0.3, seed=int(rng.integers(1 << 30)))[: n_of(total)]

    if loop:
        return normalize(_render_loop(render, dur, xfade=min(2.5, dur / 4)), -8)
    return _finish(render(dur), 1.0, 2.0, -8)


@register
def breath(seed: Seed = 0, dur: float = 5.0, per_min: float = 14.0, panic: float = 0.0, close: float = 0.6) -> Signal:
    """Дыхание (вдох-выдох). panic 0..1 учащает и делает рваным. close - насколько «над ухом»."""
    check_positive(dur)
    check_positive(per_min, "per_min")
    rng = rng_from(seed)
    period = 60.0 / (per_min * (1 + 1.4 * max(panic, 0.0)))
    c = Canvas(dur + 1)
    t = rng.uniform(0.0, 0.3)
    while t < dur:
        P = period * rng.uniform(0.9, 1.1)
        for (start, L, f0, f1, amp) in [(0.0, 0.38 * P, 900, 1900, 0.8), (0.46 * P, 0.46 * P, 1500, 650, 1.0)]:
            n = n_of(L)
            nz = osc.noise(L, "white", rng)
            fc = np.linspace(f0, f1, n) * rng.uniform(0.9, 1.1)
            body = filt(nz, "bandpass", fc, q=1.1) + 0.25 * filt(nz, "lowpass", 600)
            c.add(body * np.hanning(n) ** 1.3 * (1 + 0.5 * panic), t + start, amp * rng.uniform(0.8, 1.0))
        t += P
    x = c.result()[: n_of(dur)]
    x = filt(x, "highpass", 120)
    x = reverb(x, rt60=0.8 + 1.5 * (1 - close), mix=0.15 + 0.35 * (1 - close), seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.1, 0.5, -6)


@register
def bell(seed: Seed = 0, f0: float = 196.0, dur: float = 7.0, dull: float = 0.3) -> Signal:
    """Далёкий колокол/гонг. f0 - основной тон, dull 0..1 - насколько глухой."""
    check_positive(dur)
    check_positive(f0, "f0")
    rng = rng_from(seed)
    ratios = np.array([0.5, 1.0, 1.19, 1.56, 2.0, 2.51, 2.74, 3.76, 5.43]) * (1 + 0.003 * rng.standard_normal(9))
    amps = np.array([0.6, 1.0, 0.7, 0.55, 0.5, 0.35, 0.3, 0.2, 0.12]) * (1 - dull) ** np.linspace(0, 2, 9)
    taus = 4.0 * (1.0 / (0.6 + ratios)) * (1 + rng.uniform(-0.15, 0.15, 9))
    x = osc.modal(f0 * ratios, taus, amps, dur, rng)
    x = _add_head(x, _burst(0.03, 0.006, rng=rng) * 0.4)
    x = x * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(2, 4) * t_axis(len(x))) * env.decay(dur, 2.0))
    x = fade(sat(x, 1.3), 0.0, min(0.8, dur / 3))  # без щелчка на обрыве моды до реверба
    x = reverb(x, rt60=4.0, damp=3500, mix=0.35, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -65), 0.002, 0.5, -3)
