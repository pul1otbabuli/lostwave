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
from scipy.signal import fftconvolve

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
    to_stereo,
    trim_tail,
)
from .fx import bitcrush, dc_block, filt, reverb, sat

Preset = Callable[..., Signal]
REGISTRY: Dict[str, Preset] = {}
"""Все пресеты по имени: ``REGISTRY["rope"](seed=3, material="metal")``."""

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


def _modal_ir(freqs, taus, amps, rng: Seed) -> Signal:
    """Импульсная характеристика тела (сумма затухающих мод) длиной до полного затухания."""
    dur = float(min(max(taus) * 7.0, 4.0))
    return fade(osc.modal(freqs, taus, amps, dur, rng), 0.0, min(0.05, dur / 4))


def _excite(exc: Signal, ir: Signal) -> Signal:
    """Возбудить тело: свёртка сигнала возбуждения с ИХ тела (длина как у exc)."""
    return fftconvolve(exc, ir)[: len(exc)]


def _motion(dur: float, rng, lo: float = 0.03) -> Signal:
    """Скорость движения 0..1 (дверь, доска): разгон, неровный ход с притормаживаниями, остановка."""
    k = int(rng.integers(3, 6))
    ts = np.sort(rng.uniform(0.12, 0.88, k)) * dur
    pts = [(0.0, lo)] + [(float(t), float(rng.uniform(0.15, 1.0))) for t in ts] + [(dur, lo)]
    return np.clip(env.points(pts, dur, ease=True) * (1 + 0.08 * env.drift(dur, 5.0, rng)), 0.0, 1.0)


def _rope_sway(rng, dur: float, pitch: float, rough: float, metal: bool) -> Signal:
    """Верёвка под раскачивающимся грузом: нагрузка растёт и спадает с периодом качания, на каждом
    крайнем положении - отдельный скрип (а не сплошное трение: сплошное слушатель принял за пилу).
    Скрип: срывы stick-slip, частота растёт с натяжением; поверх - тихий хруст волокон."""
    n = n_of(dur)
    load = np.zeros(n)
    sway = float(rng.uniform(0.9, 1.6))                       # полупериод качания, с
    t = float(rng.uniform(0.0, 0.25))
    while t < dur - 0.2:
        L = min(sway * float(rng.uniform(0.55, 0.8)), dur - t - 0.05)
        m = n_of(L)
        u = np.linspace(0.0, 1.0, m)
        peak = float(rng.uniform(0.35, 0.6))
        shape = np.where(u < peak, np.sin(0.5 * np.pi * u / peak) ** 2,
                         np.cos(0.5 * np.pi * (u - peak) / (1 - peak)) ** 2) * float(rng.uniform(0.6, 1.0))
        a = n_of(t)
        seg = load[a: a + m]
        load[a: a + m] = np.maximum(seg, shape[: len(seg)])
        t += sway * float(rng.uniform(0.85, 1.15))
    base = pitch * (2.5 if metal else 1.0) * float(rng.uniform(0.85, 1.15))
    f = base * (0.7 + 0.6 * load) * 2 ** (rough * 0.15 * env.drift(dur, 8.0, rng))
    slips = osc.impulses(dur, f, rng, jitter=0.08 + 0.15 * rough, amp_var=0.3 + 0.3 * rough)
    gate = np.clip((load - 0.15) / 0.3, 0.0, 1.0) ** 1.5
    fib = osc.impulses(dur, 300.0 * load + 1.0, rng, jitter=1.0, amp_var=0.9) * load ** 2 * 0.35 * rough
    return slips * gate * (0.4 + 0.6 * load) + filt(fib, "highpass", 2500)


@register
def rope(seed: Seed = 0, dur: float = 1.6, pitch: float = 300.0, rough: float = 0.6, material: str = "wood",
          room: float = 0.25, style: str = "pull") -> Signal:
    """Трение верёвки или троса под нагрузкой. material: wood - верёвка по деревянному блоку
    (блок, балка, швартов, виселица), metal - стальной трос по металлическому блоку (лебёдка, лифт,
    кран). room=0 - сухой моно-звук.

    Трение stick-slip: острые срывы с частотой ~pitch (металл в ~2.5 раза выше), которая плывёт
    за скоростью движения и скачет ступеньками. Срывы идут пачками 15-45 раз в секунду (зерно «кррр»),
    период сильно дрожит (rough). Тело - много мелких сильно задемпфированных мод (неровная гребёнка,
    без гласных формант, иначе выходит голос). На остановке - редкие звонкие щелчки.
    Для дверных скрипов модель не подходит (проверено на слух).

    style: pull - груз тянут (сплошное трение, описано выше; одному слушателю напомнило пилу) | sway -
    груз качается: отдельные скрипы на каждом крайнем положении (берите dur 4-10 с).
    """
    check_positive(dur)
    check_positive(pitch, "pitch")
    if material not in ("wood", "metal"):
        raise ValueError("material: wood | metal")
    if style not in ("pull", "sway"):
        raise ValueError("style: pull | sway")
    metal = material == "metal"
    rng = rng_from(seed)
    n = n_of(dur)
    if style == "sway":
        src = _rope_sway(rng, dur, pitch, rough, metal)
        return _rope_body(src, rng, metal, room)
    v = _motion(dur, rng, lo=0.0)
    on = np.clip((v - 0.1) / 0.2, 0.0, 1.0)
    on = on * on * (3 - 2 * on)
    steps = np.zeros(n)                                  # скачки режима трения
    t_jump = 0.0
    while True:
        t_jump += float(rng.exponential(0.3))
        if t_jump >= dur:
            break
        steps[n_of(t_jump):] += float(rng.choice([-1, 1]) * rng.uniform(0.7, 3.0))
    steps = filt(steps - steps.mean(), "lowpass", 15.0)
    base = pitch * (2.5 if metal else 1.0) * float(rng.uniform(0.85, 1.15))
    f = base * (0.6 + 0.8 * v) * 2 ** (rough * steps / 12 + 0.04 * env.drift(dur, 6.0, rng))
    slips = osc.impulses(dur, f, rng, jitter=0.05 + 0.12 * rough, amp_var=0.4 * rough)
    # зерно: трение цепляет пачками 15-45 Гц, каждая пачка быстро гаснет
    g_rate = float(rng.uniform(15, 30)) * (0.7 + 0.8 * v)
    g_imp = osc.impulses(dur, g_rate, rng, jitter=0.45, amp_var=0.6)
    g_env = fftconvolve(g_imp, np.exp(-np.arange(n_of(0.03)) / (SR * float(rng.uniform(0.008, 0.018)))))[:n]
    g_env /= np.max(g_env) + 1e-12
    grain = (1 - 0.8 * rough) + 0.8 * rough * np.clip(g_env, 0.0, 1.0)
    src = slips * on * grain * (0.35 + 0.65 * v)
    near_stop = np.clip(1.0 - on, 0.0, 1.0) * np.clip(v / 0.05, 0.0, 1.0)
    src = src + osc.impulses(dur, float(rng.uniform(10, 25)), rng, jitter=0.4, amp_var=0.6) * near_stop * 2.0
    return _rope_body(src, rng, metal, room)


def _rope_body(src: Signal, rng, metal: bool, room: float) -> Signal:
    """Тело верёвки/блока: много мелких сильно задемпфированных мод (без гласных формант)."""
    if metal:
        nm, f_lo, f_hi, tau = 26, 700.0, 9000.0, (0.006, 0.03)
    else:
        nm, f_lo, f_hi, tau = 44, 220.0, 6500.0, (0.002, 0.008)
    freqs = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi), nm))
    taus = rng.uniform(*tau, nm) * (1000 / freqs) ** 0.25
    amps = rng.uniform(0.2, 1.0, nm) * (freqs / 1000) ** -0.2
    x = _excite(src, _modal_ir(freqs, taus, amps, rng))
    x = filt(x, "highpass", 500 if metal else 180, order=2)
    if room > 0:
        x = reverb(x, rt60=1.2, mix=room, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.005, 0.08, -3)


def _contact(tc: float) -> Signal:
    """Импульс силы при ударе: полусинус длительностью tc (мягче/тяжелее - длиннее и глуше)."""
    m = max(n_of(tc), 2)
    return np.sin(np.pi * np.arange(m) / (m - 1))


@register
def impact(seed: Seed = 0, size: float = 1.0, dur: float = 3.0, metal: float = 0.0, room: float = 0.35) -> Signal:
    """Тяжёлый удар/хлопок двери/падение. size - размер (1 = дверь, 2+ = обвал), metal 0..1.

    Физическая модель: импульс силы (полусинус, длиннее у больших и мягких тел) возбуждает плотный
    набор мод конструкции (пол, дверь, рама), затем дребезг: несколько мелких вторичных ударов.
    Без синуса с падением высоты и без перегруза. dur - максимальная длина сухого звука.
    """
    check_positive(dur)
    check_positive(size, "size")
    metal = float(np.clip(metal, 0.0, 1.0))
    rng = rng_from(seed)
    n = n_of(dur)
    exc = np.zeros(n)
    hit = _contact((0.0009 + 0.0016 * size) * (1 - 0.5 * metal))
    exc[: len(hit)] += hit
    for _ in range(int(rng.integers(2, 6))):            # дребезг рамы, ручки, мелких предметов
        t0 = n_of(float(rng.uniform(0.012, 0.22) * size ** 0.5))
        h = _contact(float(rng.uniform(0.0006, 0.002))) * float(rng.uniform(0.04, 0.2))
        if t0 + len(h) < n:
            exc[t0: t0 + len(h)] += h
    nm = int(44 - 20 * metal)
    lo_f = 42 / size ** 0.5
    freqs = np.exp(rng.uniform(np.log(lo_f), np.log(6000), nm))
    taus = (0.2 * size ** 0.6) * (freqs / 100) ** -0.55 * rng.uniform(0.6, 1.4, nm)
    taus = np.clip(taus * (1 + 7 * metal * (freqs > 300)), 0.006, 3.0)
    amps = rng.uniform(0.3, 1.0, nm) * (freqs / 150) ** -0.28
    body = _excite(exc, _modal_ir(freqs, taus, amps, rng))
    crack = filt(osc.noise(0.01, "white", rng) * env.perc(0.01, 0.0003, 0.0025), "highpass", 2000)
    body = _add_head(body, crack * 0.15 * (1 - 0.5 * metal) * np.max(np.abs(body)))
    x = filt(body, "highpass", 28)
    if room > 0:
        x = reverb(x, rt60=1.3 + 0.7 * size, damp=3500, mix=room, size=1.2, seed=int(rng.integers(1 << 30)))
    return _finish(trim_tail(x, -65), 0.0005, 0.2, -1.5)


# пол под шагом: (нижняя и верхняя частота мод, число мод, затухание на 100 Гц, наклон затухания,
# предел затухания, наклон громкости). Модель тела как у impact (одобрен на слух): плотный набор мод без
# выраженной высоты. Дерево - глухое: моды гаснут за 50 мс (длинные звучали «стеклянным аквариумом»);
# металл - не дольше 0.18 с, иначе шаг звучит как удар в колокол или в гулком зале.
_FLOORS = {
    "wood": (90.0, 2800.0, 44, 0.03, -0.5, 0.05, -0.6),
    "metal": (160.0, 8000.0, 56, 0.12, -0.4, 0.18, -0.2),
}


def _scatter_protos(n: int, idx: np.ndarray, amps: np.ndarray, protos, rng) -> Signal:
    """Положить прототипы (случайный из списка) в моменты idx с громкостями amps."""
    out = np.zeros(n + max(len(p) for p in protos))
    which = rng.integers(0, len(protos), len(idx))
    for k, pr in enumerate(protos):
        sel = which == k
        if np.any(sel):
            train = np.zeros(n)
            np.add.at(train, idx[sel], amps[sel])
            out[: n + len(pr) - 1] += fftconvolve(train, pr)
    return out[:n]


FLOOR_CREAK = (110.0, 180.0)
"""Частота срывов трения в скрипе половицы (Гц). Низкие моды доски не возбуждаются (тело от 450 Гц), иначе
низкие срывы звучат неприлично; звон тела гаснет за 2-8 мс, иначе слышен металлический трос."""


def _floor_creak(x: Signal, n: int, toe_t: float, rng) -> Signal:
    """Скрип половицы - низкий «стон» доски (из трёх вариантов слушатель выбрал этот): редкие почти
    периодичные срывы трения, частота плавно уходит вверх или вниз; тело - много сильно задемпфированных мод
    дерева (как у верёвки по деревянному блоку) и широкий резонанс доски 650-950 Гц."""
    cd = float(rng.uniform(0.25, 0.5))
    m = n_of(cd)
    t = np.linspace(0, 1, m)
    shape = np.sin(np.pi * t ** 0.7) ** 1.5
    lo, hi = FLOOR_CREAK
    f = float(rng.uniform(lo, hi)) * (1 + 0.3 * np.sin(np.pi * t) * float(rng.uniform(-1, 1)))
    src = osc.impulses(cd, f, rng, jitter=0.06, amp_var=0.3) * shape
    nm = 44
    fr = np.exp(rng.uniform(np.log(450.0), np.log(6500.0), nm))
    ta = rng.uniform(0.002, 0.008, nm) * (1000 / fr) ** 0.25
    am = rng.uniform(0.2, 1.0, nm) * (fr / 1000) ** -0.3
    y = _excite(src, _modal_ir(fr, ta, am, rng))
    y = y + 0.6 * filt(y, "bandpass", float(rng.uniform(650, 950)), q=2.0)
    y = filt(y, "highpass", 250, order=2)
    i0 = n_of(toe_t + float(rng.uniform(0.04, 0.12)))
    if i0 >= n:
        return x
    k = min(len(y), n - i0)
    x = x.copy()
    x[i0: i0 + k] += 0.35 * y[:k] / (np.max(np.abs(y)) + 1e-12)
    return x


def _footstep_modal(rng, surface: str, w: float, room: float, creak: float = 0.5) -> Signal:
    """Шаг на модели тела: пятка и носок (мягкие импульсы силы подошвы) возбуждают моды пола; у металла -
    дребезг настила, у гравия - сотни мелких камешков, каждый со своим коротким звоном."""
    dur = {"metal": 0.9, "wood": 1.0}.get(surface, 0.7)
    n = n_of(dur)
    toe_t = float(rng.uniform(0.07, 0.13))
    scuff = filt(osc.noise(dur, "white", rng), "bandpass", float(rng.uniform(1500, 3200)), q=0.7)
    scuff *= env.points([(0, 0.0), (0.01, 1.0), (toe_t, 0.4), (toe_t + 0.08, 0.0), (dur, 0.0)], dur)
    scuff[n_of(toe_t + 0.08):] = 0.0
    if surface == "gravel":
        # грунт под гравием: глухой низ от сжатия
        exc = np.zeros(n)
        h = _contact(0.012 * w ** 0.5) * w
        exc[: len(h)] += h
        freqs = np.exp(rng.uniform(np.log(45), np.log(700), 14))
        ground = _excite(exc, _modal_ir(freqs, rng.uniform(0.01, 0.04, 14), rng.uniform(0.4, 1.0, 14), rng))
        # камешки: щелчок камня о камень - несколько высоких мод, гаснут за 1-3 мс
        protos = []
        for _ in range(10):
            fr = np.exp(rng.uniform(np.log(1800), np.log(9500), 4))
            protos.append(_modal_ir(fr, rng.uniform(0.0006, 0.0025, 4), rng.uniform(0.4, 1.0, 4), rng))
        cnt = int(rng.uniform(140, 240) * w ** 0.5)
        heel = rng.gamma(1.6, 0.022, cnt // 2)                          # пятка: плотно в первые ~60 мс
        toe = toe_t + rng.gamma(1.8, 0.03, cnt - cnt // 2)             # носок: перекатывание, реже
        ts = np.concatenate([heel, toe])
        ts = ts[ts < dur - 0.05]
        amps = np.exp(rng.normal(0.0, 0.8, len(ts))) * np.exp(-ts / 0.15)
        grains = _scatter_protos(n, (ts * SR).astype(np.int64), amps, protos, rng)
        crunch = filt(osc.noise(dur, "white", rng), "bandpass", 2500, q=0.6)
        crunch *= fftconvolve(np.histogram(ts, bins=n, range=(0, dur))[0].astype(float),
                              np.exp(-np.arange(n_of(0.02)) / (0.006 * SR)))[:n]
        x = (0.8 * ground / (np.max(np.abs(ground)) + 1e-12) + grains / (np.max(np.abs(grains)) + 1e-12)
             + 0.05 * crunch / (np.std(crunch) + 1e-12) + 0.04 * scuff / (np.std(scuff) + 1e-12))
    else:
        lo, hi, nm, tau100, slope, tmax, tilt = _FLOORS[surface]
        freqs = np.exp(rng.uniform(np.log(lo), np.log(hi), nm))
        taus = np.clip(tau100 * (freqs / 100) ** slope * rng.uniform(0.6, 1.4, nm), 0.003, tmax)
        amps = rng.uniform(0.3, 1.0, nm) * (freqs / 150) ** tilt
        ir = _modal_ir(freqs, taus, amps, rng)
        exc = np.zeros(n)

        def strike(t: float, tc: float, a: float) -> None:
            h = _contact(tc) * a
            i = n_of(t)
            exc[i: i + len(h)] += h[: n - i]

        strike(0.0, 0.0045 * w ** 0.5, w)                              # пятка: резиновая подошва
        strike(0.0005, 0.0007, (0.45 if surface == "metal" else 0.18) * w)   # край каблука: щелчок
        strike(toe_t, 0.007, 0.45 * w * float(rng.uniform(0.8, 1.1)))  # носок
        if surface == "metal":                                          # дребезг настила, решётки
            for _ in range(int(rng.integers(3, 7))):
                strike(float(rng.uniform(0.008, 0.12)), float(rng.uniform(0.0004, 0.0012)),
                       float(rng.uniform(0.03, 0.12)) * w)
        # шорох подошвы (scuff) здесь не добавляем: на слух это «шшш» после шага; ход rng сохранён
        x = _excite(exc, ir)
        x = x / (np.max(np.abs(x)) + 1e-12)
        if surface == "wood" and rng.random() < creak:                 # половица скрипит после шага
            x = _floor_creak(x, n, toe_t, rng)
    x = filt(x, "highpass", 45)
    if room > 0:
        x = reverb(x, rt60=0.7, mix=room, seed=int(rng.integers(1 << 30)), stereo=False)
    return _finish(trim_tail(x, -50), 0.001, 0.03, -4)


@register
def footstep(seed: Seed = 0, surface: str = "concrete", weight: float = 1.0, room: float = 0.0,
             style: str = "modal", creak: float = 0.5) -> Signal:
    """Один шаг. surface: concrete | wood | metal | gravel. Для игры рендерьте 6-10 вариантов (разные seed).
    style: modal - дерево, металл и гравий на модели тела (как impact); classic - первая версия
    (бетон в обоих стилях одинаковый). creak 0..1 - доля шагов по дереву, после которых скрипит половица."""
    if surface not in ("concrete", "wood", "metal", "gravel"):
        raise ValueError("surface: concrete | wood | metal | gravel")
    if style not in ("modal", "classic"):
        raise ValueError("style: modal | classic")
    if not 0.0 <= creak <= 1.0:
        raise ValueError("creak: от 0 до 1")
    rng = rng_from(seed)
    if style == "modal" and surface != "concrete":
        return _footstep_modal(rng, surface, weight * rng.uniform(0.85, 1.15), room, creak)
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


def _scrape_modal(rng, dur: float, pitch: float, pressure: float, surface: str) -> Signal:
    """Трение на модели тела: неровный ход (разгон, притормаживания), срывы stick-slip с частотой ~pitch
    и шероховатость поверхности возбуждают моды тащимого металлического предмета и поверхности.
    Без шипящего шума поверх (с ним скрежет звучал как газ из клапана - отзыв слушателя)."""
    n = n_of(dur)
    v = _motion(dur, rng, lo=0.0)
    on = np.clip((v - 0.05) / 0.2, 0.0, 1.0)
    rate = pitch * (0.55 + 0.9 * v) * 2 ** (0.3 * env.drift(dur, 3.0, rng))
    slips = osc.impulses(dur, rate, rng, jitter=0.35 + 0.4 * pressure, amp_var=0.7)
    # шероховатость: бугорки поверхности, пачки по 20-60 в секунду
    bumps = osc.impulses(dur, float(rng.uniform(20, 60)) * (0.5 + v), rng, jitter=0.8, amp_var=0.9)
    bumps = fftconvolve(bumps, np.exp(-np.arange(n_of(0.02)) / (0.004 * SR)))[:n]
    rough = filt(osc.noise(dur, "white", rng), "lowpass", 2500, order=2) * (0.3 + bumps)
    src = (slips * (0.4 + 0.6 * pressure) + 0.0125 * rough / (np.std(rough) + 1e-12)) * on * (0.3 + 0.7 * v)
    # тащимый предмет (металл): моды гаснут за десятые доли секунды - отсюда визг и звон скрежета
    nm = 48
    freqs = np.exp(rng.uniform(np.log(450), np.log(10000), nm))
    taus = np.clip(0.3 * (freqs / 300) ** -0.4 * rng.uniform(0.5, 1.5, nm), 0.01, 0.5)
    amps = rng.uniform(0.2, 1.0, nm) * (freqs / 1000) ** 0.15
    x = _excite(src, _modal_ir(freqs, taus, amps, rng))
    # поверхность: металл - ещё один набор звонких мод, камень - глухие короткие
    if surface == "metal":
        f2 = np.exp(rng.uniform(np.log(250), np.log(7000), 40))
        t2 = np.clip(0.25 * (f2 / 300) ** -0.4 * rng.uniform(0.5, 1.5, 40), 0.01, 0.4)
    else:
        f2 = np.exp(rng.uniform(np.log(80), np.log(5000), 40))
        t2 = np.clip(0.03 * (f2 / 100) ** -0.6 * rng.uniform(0.6, 1.4, 40), 0.002, 0.05)
    y = _excite(src, _modal_ir(f2, t2, rng.uniform(0.2, 1.0, 40) * (f2 / 150) ** -0.3, rng))
    x = x / (np.std(x) + 1e-12) + 0.8 * y / (np.std(y) + 1e-12)
    x = sat(x / (np.max(np.abs(x)) + 1e-12) * (1 + pressure), 1.2 + pressure)
    x = filt(x, "highpass", 120)
    x = reverb(x, rt60=1.4, mix=0.2, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.02, 0.15, -4)


@register
def scrape(seed: Seed = 0, dur: float = 2.5, pitch: float = 420.0, pressure: float = 0.6, surface: str = "metal",
           style: str = "modal") -> Signal:
    """Скрежет: металлический предмет тащат по металлу или камню (волочение, цепь, ржавая петля, ящик).
    pitch - частота срывов трения (выше - визгливее), pressure 0..1 - нажим. surface: metal | stone.
    style: modal - на модели тела; classic - первая версия (резонансы + шум, слушателю напомнила газ из
    клапана; surface не учитывает)."""
    check_positive(dur)
    check_positive(pitch, "pitch")
    if surface not in ("metal", "stone"):
        raise ValueError("surface: metal | stone")
    if style not in ("modal", "classic"):
        raise ValueError("style: modal | classic")
    rng = rng_from(seed)
    if style == "modal":
        return _scrape_modal(rng, dur, pitch, pressure, surface)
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


def _bowed_metal(dur: float, rng, lo: float = 700.0, hi: float = 3800.0, voices: int = 3,
                 rough: float = 0.6) -> Signal:
    """Смычок по металлу (тарелка, пила, лист): трение срывается с частотой моды и раскачивает её.

    Каждая мода - свой голос: почти периодичные срывы на её частоте + узкий резонатор; давление
    смычка «дрожит», высота чуть плывёт вниз. Выходит живой, неровный визг, а не синтезаторный тон.
    """
    n = n_of(dur)
    out = np.zeros(n)
    ratios = np.array([1.0, 1.47, 2.09, 2.56, 3.21, 3.93])
    base = float(np.exp(rng.uniform(np.log(lo), np.log(hi / 2.2))))
    for _ in range(voices):
        f = base * ratios[int(rng.integers(len(ratios)))] * float(rng.uniform(0.97, 1.03))
        bend = 2 ** (env.points([(0, 0.0), (dur, float(rng.uniform(-0.08, -0.02)))], dur)
                     + 0.004 * env.drift(dur, 9.0, rng))
        exc = osc.impulses(dur, f * bend, rng, jitter=0.05 + 0.25 * rough, amp_var=0.6 * rough)
        exc += 0.03 * osc.noise(dur, "white", rng)
        # срывы на частоте моды f; их гармоники раскачивают соседние моды пластины -> шершавый визг
        plate = [f * r_ for r_ in ratios[:4] / ratios[0]] + [f * float(rng.uniform(2.6, 3.4))]
        v = _resonate(exc, plate, [40, 18, 14, 12, 10], [1.0, 0.5, 0.35, 0.25, 0.2], mod=bend)
        v += 0.15 * filt(exc, "lowpass", 6000)
        press = np.clip(0.55 + 0.45 * env.drift(dur, float(rng.uniform(3, 8)), rng), 0, 1) ** 1.5
        out += v * press * float(rng.uniform(0.5, 1.0))
    return normalize(out, 0.0)


@register
def stinger(seed: Seed = 0, dur: float = 4.0, pitch: float = 520.0, pre: float = 0.9) -> Signal:
    """Шок-звук (jump scare): обратная реверберация «всасывает» -> обрыв тишины -> удар -> визг смычка по металлу.

    Удар - физическая модель impact; визг - трение смычка о металл (как смычок по тарелке в хоррор-
    саундтреках), плюс низкий металлический стон. pitch задаёт регистр визга (Гц), pre - длину нарастания.
    """
    check_positive(dur)
    check_positive(pre, "pre")
    check_positive(pitch, "pitch")
    rng = rng_from(seed)
    gap = 0.07                                          # короткая тишина перед ударом усиливает испуг
    c = Canvas(pre + gap + dur, stereo=True)
    hit_at = pre + gap
    # нарастание: перевёрнутый хвост реверберации от визга
    swell_src = _bowed_metal(0.6, rng, pitch * 1.2, pitch * 6, voices=3)
    wet = reverb(fade(swell_src, 0.005, 0.2), rt60=3.0, damp=4000, mix=1.0, seed=int(rng.integers(1 << 30)))
    wet = to_stereo(wet)[: n_of(pre)][::-1]
    wet = normalize(wet * np.linspace(0, 1, len(wet))[:, None] ** 1.5, 0.0)
    c.add(wet, pre - len(wet) / SR, 0.45)
    # удар
    c.add(to_stereo(impact(int(rng.integers(1 << 30)), size=1.8, dur=2.5, metal=0.45, room=0.0)), hit_at, 1.0)
    # визг: смычок по металлу, вступает вместе с ударом
    scr = _bowed_metal(dur, rng, pitch * 1.3, pitch * 7, voices=4, rough=0.7)
    scr = scr * env.perc(dur, 0.004, dur * 0.35)
    c.add(pan(fade(scr, 0.0, min(0.6, dur / 3)), 0.25), hit_at, 0.5)
    scr2 = _bowed_metal(dur, rng, pitch * 1.1, pitch * 6, voices=3, rough=0.7)
    scr2 = scr2 * env.perc(dur, 0.02, dur * 0.3)
    c.add(pan(fade(scr2, 0.0, min(0.6, dur / 3)), -0.3), hit_at + 0.03, 0.4)
    # низкий стон металла (смычок по большому листу)
    groan = _bowed_metal(dur, rng, pitch * 0.25, pitch * 0.9, voices=2, rough=0.5)
    groan = groan * env.perc(dur, 0.05, dur * 0.5)
    c.add(fade(groan, 0.0, min(0.8, dur / 3)), hit_at, 0.35)
    x = reverb(c.result(), rt60=3.8, damp=3000, mix=0.3, seed=int(rng.integers(1 << 30)))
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


# форманты речевого тракта при дыхании (Гц) и ширины полос: вдох ртом - открытый тракт, выдох - нейтральный
_BREATH_IN = (650.0, 1150.0, 2500.0, 3500.0, 4600.0)
_BREATH_OUT = (520.0, 1450.0, 2450.0, 3400.0, 4500.0)
_BREATH_BW = (160.0, 200.0, 280.0, 350.0, 450.0)


def _airflow(L: float, formants, inhale: bool, panic: float, rng) -> Signal:
    """Один вдох или выдох: ровный шум воздуха через каскад формант тракта (как шёпот в voice.py: шум
    выше 400 Гц, форманты неподвижны). Плавающие форманты, дрожащая громкость и низкий шум звучали ветром."""
    n = n_of(L)
    t = np.linspace(0.0, 1.0, n)
    if inhale:      # вдох: нарастает, пик ближе к концу, обрывается быстрее
        e = np.sin(np.pi * t ** 1.3) ** 1.2
    else:           # выдох: быстрый подъём, плавный спад
        e = np.sin(0.5 * np.pi * np.clip(t / 0.12, 0, 1)) ** 2 * (1 - t) ** 1.6
    src = filt(osc.noise(L, "white", rng), "highpass", 450 if inhale else 400)
    y = src
    sh = float(rng.uniform(0.92, 1.08))
    for F, bw in zip(formants, _BREATH_BW):
        y = filt(y, "lowpass", min(F * sh, SR * 0.45), q=float(np.clip(F / (1.6 * bw), 0.7, 8)))
    y = y / (np.std(y) + 1e-12)
    if inhale:      # вдох ртом: немного сквозняка по зубам
        y = y + 0.15 * filt(src, "bandpass", float(rng.uniform(3500, 5000)), q=0.8) / (np.std(src) + 1e-12)
    return y * e * (1 + 0.3 * panic)


def _breath_natural(rng, dur: float, per_min: float, panic: float, close: float) -> Signal:
    period = 60.0 / (per_min * (1 + 1.4 * max(panic, 0.0)))
    c = Canvas(dur + 1)
    t = float(rng.uniform(0.0, 0.3))
    while t < dur:
        P = period * float(rng.uniform(0.88, 1.12))
        li, lo = 0.34 * P * float(rng.uniform(0.9, 1.1)), 0.36 * P * float(rng.uniform(0.9, 1.1))
        c.add(_airflow(li, _BREATH_IN, True, panic, rng), t, 0.75 * float(rng.uniform(0.8, 1.0)) * (1 + 0.4 * panic))
        c.add(_airflow(lo, _BREATH_OUT, False, panic, rng), t + li + 0.04 * P,
              0.7 * float(rng.uniform(0.8, 1.0)) * (1 + 0.4 * panic))
        t += P
    x = c.result()[: n_of(dur)]
    x = filt(x, "highpass", 90)
    x = filt(x, "lowshelf", 500, gain_db=2 * close)        # близко к микрофону - больше низа
    x = filt(x, "highshelf", 3000, gain_db=3)                # воздух: без верха дыхание глухое
    # комната маленькая и сухая: с большим хвостом дыхание звучало «в душной запертой комнате»
    x = reverb(x, rt60=0.4 + 1.0 * (1 - close), mix=0.05 + 0.3 * (1 - close), seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.1, 0.5, -6)


@register
def breath(seed: Seed = 0, dur: float = 5.0, per_min: float = 14.0, panic: float = 0.0, close: float = 0.6,
           style: str = "natural") -> Signal:
    """Дыхание (вдох-выдох). panic 0..1 учащает и делает рваным. close - насколько «над ухом».
    style: natural - шум воздуха через форманты речевого тракта; classic - первая версия (полосовой шум)."""
    check_positive(dur)
    check_positive(per_min, "per_min")
    if style not in ("natural", "classic"):
        raise ValueError("style: natural | classic")
    rng = rng_from(seed)
    if style == "natural":
        return _breath_natural(rng, dur, per_min, panic, close)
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
