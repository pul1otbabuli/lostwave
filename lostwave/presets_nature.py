"""Природные фоны-петли: дождь, ветер, огонь, вода. Для игр, видео, приложений для сна и фокуса.

Все - бесшовные стерео-петли (loop=True, как ``ambience``/``drone``). Капли, пузыри и треск собираются из банка
прототипов: каждый прототип свёрткой «рассыпается» по своему разреженному поезду импульсов. Так тысячи событий
в секунду стоят несколько FFT, а каждое событие - отдельный физичный звук (пузырь Миннарта, щелчок о стекло).
"""
from __future__ import annotations

from typing import Callable, List, Sequence

import numpy as np
from scipy.signal import fftconvolve

from . import env, osc
from .core import SR, Seed, Signal, check_positive, n_of, normalize, rng_from, t_axis
from .fx import filt, reverb, sat
from .presets import _finish, _render_loop, register


def _choice(name: str, value: str, allowed: Sequence[str]) -> str:
    if value not in allowed:
        raise ValueError(f"{name}: {' | '.join(allowed)}")
    return value


def _loop_or_once(render: Callable[[float], Signal], dur: float, loop: bool, peak: float) -> Signal:
    if loop:
        return normalize(_render_loop(render, dur, xfade=min(2.5, dur / 4)), peak)
    return _finish(render(dur), 1.0, 2.0, peak)


def _bubble(f0: float, tau: float, rise: float = 0.6) -> Signal:
    """Пузырь Миннарта: затухающий синус, высота которого чуть растёт (пузырь всплывает и сжимается)."""
    d = tau * 6
    t = t_axis(n_of(d))
    f = f0 * (1 + rise * t / d)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / tau)
    x[: n_of(0.0004)] *= np.linspace(0, 1, n_of(0.0004))
    return x


def _tick(f: float, q: float, tau: float, rng) -> Signal:
    """Короткий щелчок: шумовой импульс через резонанс (капля о лист, о стекло, о крышу)."""
    d = tau * 6
    x = filt(osc.noise(d, "white", rng), "bandpass", f, q=q) * np.exp(-t_axis(n_of(d)) / tau)
    return x / (np.max(np.abs(x)) + 1e-12)


def _scatter(n: int, rate: np.ndarray, rng, protos: List[Signal], amp_sigma: float = 0.6) -> Signal:
    """Рассыпать прототипы по пуассоновскому поезду с частотой rate (событий/с, массив длины n)."""
    out = np.zeros(n + max(len(p) for p in protos))
    lam = np.maximum(rate, 0.0) / SR
    hits = rng.random(n) < lam                       # пуассон по сэмплам (lam << 1)
    idx = np.flatnonzero(hits)
    if len(idx) == 0:
        return out[:n]
    which = rng.integers(0, len(protos), len(idx))
    amps = np.exp(rng.normal(0.0, amp_sigma, len(idx)))
    for k, p in enumerate(protos):
        sel = which == k
        if not np.any(sel):
            continue
        train = np.zeros(n)
        np.add.at(train, idx[sel], amps[sel])
        out[: n + len(p) - 1] += fftconvolve(train, p)
    return out[:n]


def _stereo(render_ch: Callable[[int], Signal]) -> Signal:
    return np.stack([render_ch(0), render_ch(1)], axis=1)


# ============================================================ дождь
_RAIN = ("leaves", "roof", "window", "water", "street")


@register
def rain(seed: Seed = 0, dur: float = 20.0, intensity: float = 0.5, surface: str = "street", thunder: bool = False,
         loop: bool = True) -> Signal:
    """Дождь (стерео-петля). intensity 0..1 - от редких капель до ливня; surface: street (асфальт и лужи) |
    leaves (листва) | roof (крыша над головой: глухо, с каплями по жести) | window (по стеклу изнутри комнаты) |
    water (над озером: пузыри). thunder - гроза: треск молнии, хлопок и раскаты раз в несколько секунд (каждый
    удар на своём расстоянии)."""
    check_positive(dur)
    _choice("surface", surface, _RAIN)
    intensity = float(np.clip(intensity, 0.0, 1.0))
    rng = rng_from(seed)
    rate = 30 + 1600 * intensity ** 1.6                      # капель в секунду на канал
    # банк прототипов капель
    if surface == "water":
        protos = [_bubble(float(rng.uniform(1200, 4500)), float(rng.uniform(0.004, 0.012))) for _ in range(20)]
        bed_f, bed_q = 2500.0, 0.6
    elif surface == "leaves":
        protos = [_tick(float(rng.uniform(1500, 6000)), 1.2, float(rng.uniform(0.002, 0.006)), rng)
                  for _ in range(16)]
        bed_f, bed_q = 4000.0, 0.5
    elif surface == "window":
        protos = [_tick(float(rng.uniform(2500, 7000)), 3.0, float(rng.uniform(0.001, 0.003)), rng)
                  for _ in range(16)]
        bed_f, bed_q = 1200.0, 0.5
    elif surface == "roof":
        protos = [_tick(float(rng.uniform(200, 900)), 2.0, float(rng.uniform(0.006, 0.02)), rng) for _ in range(10)]
        protos += [_tick(float(rng.uniform(2000, 5000)), 8.0, float(rng.uniform(0.01, 0.03)), rng)
                   for _ in range(6)]           # редкие звонкие капли по жести
        bed_f, bed_q = 600.0, 0.5
    else:                                        # street: щелчки по асфальту + пузыри в лужах
        protos = [_tick(float(rng.uniform(1500, 5000)), 1.0, float(rng.uniform(0.001, 0.003)), rng)
                  for _ in range(12)]
        protos += [0.6 * _bubble(float(rng.uniform(1500, 4000)), float(rng.uniform(0.004, 0.01))) for _ in range(8)]
        bed_f, bed_q = 2200.0, 0.5
    seeds = rng.integers(1 << 30, size=4)

    def render(total: float) -> Signal:
        n = n_of(total)

        def ch(c: int) -> Signal:
            r = np.random.default_rng(int(seeds[c]))
            sway = 1 + 0.35 * env.drift(total, 0.08, r)          # порывы интенсивности
            drops = _scatter(n, rate * sway, r, protos)
            bed = filt(osc.noise(total, "pink", r), "bandpass", bed_f, q=bed_q) * sway
            drops /= np.sqrt(np.mean(drops ** 2)) + 1e-12
            bed /= np.sqrt(np.mean(bed ** 2)) + 1e-12
            wet = 0.25 + 0.75 * intensity                         # ливень - больше сплошного шума
            x = (1 - 0.5 * wet) * drops + 0.9 * wet * bed
            if surface in ("roof", "window"):                     # слышно изнутри: глуше
                x = filt(x, "lowpass", 3500 if surface == "roof" else 6000, q=0.6)
            return x

        x = _stereo(ch)
        if thunder:
            r = np.random.default_rng(int(seeds[2]))
            t = float(r.uniform(1.0, 5.0))
            while t < total - 1.0:
                d = min(float(r.uniform(4.0, 7.0)), total - t)
                x = _add_thunder(x, t, d, r)
                t += d + float(r.uniform(4.0, 12.0))
        return reverb(x, rt60=0.8, damp=4000, mix=0.15, size=0.8, seed=int(seeds[3]))[:n]

    return _loop_or_once(render, dur, loop, -3)


def _add_thunder(x: Signal, t: float, d: float, r) -> Signal:
    """Удар грома в стерео x с момента t: треск разряда (близко - громкий и яркий), хлопок, затем раскаты."""
    n = len(x)
    near = float(r.uniform(0.0, 1.0))                     # 1 - молния совсем рядом
    m = n_of(d)
    ev = np.zeros((m, 2))
    # треск: рвущаяся серия щелчков ~0.1-0.4 с (только у близкого удара)
    cd = float(r.uniform(0.12, 0.4))
    if near > 0.3:
        k = n_of(cd)
        rate = 4000 * np.exp(-t_axis(k) / (cd * 0.4))
        clicks = [_tick(float(r.uniform(1500, 6000)), 0.8, float(r.uniform(0.0005, 0.002)), r) for _ in range(8)]
        for c in range(2):
            cr = _scatter(k, rate, r, clicks, 0.8)
            ev[:k, c] += 0.8 * (near - 0.3) / 0.7 * cr / (np.max(np.abs(cr)) + 1e-12)
    # хлопок: широкополосный удар, фильтр закрывается; вдали - позже и глуше
    lag = cd * 0.6 + (1 - near) * 1.5
    cl = 1.5
    clap = osc.noise(cl, "brown", r) + 0.3 * osc.noise(cl, "pink", r)
    clap = filt(clap, "lowpass", 250 + 4500 * near * np.exp(-t_axis(n_of(cl)) / 0.08), q=0.8, block=64)
    clap = sat(clap * env.perc(cl, 0.004, 0.2 + 0.3 * (1 - near)) / (np.max(np.abs(clap)) + 1e-12) * 2.5, 2.0)
    k0 = n_of(lag)
    seg = clap[: max(0, m - k0)]
    ev[k0: k0 + len(seg)] += (0.8 + 1.6 * near) * seg[:, None] * np.array([1.0, 0.92])
    # раскаты: катящийся низкий гул, по каналам разный
    for c in range(2):
        rumble = filt(osc.noise(d, "brown", r), "lowpass", 160, q=0.7)
        rumble *= env.points([(0, 0), (min(lag + 0.2, 0.3 * d), 1.0), (0.5 * d, 0.6), (d, 0)], d)
        rumble *= np.clip(1 + 0.7 * env.drift(d, 2.0, r), 0.1, None)
        ev[:, c] += 2.0 * rumble[:m] / (np.max(np.abs(rumble)) + 1e-12)
    k = n_of(t)
    w = min(m, n - k)
    x = x.copy()
    x[k: k + w] += ev[:w]
    return x


# ============================================================ ветер
@register
def wind(seed: Seed = 0, dur: float = 20.0, strength: float = 0.5, whistle: float = 0.3, howl: float = 0.6,
         loop: bool = True) -> Signal:
    """Ветер (стерео-петля): порывы, гул, свист в щелях и завывания. strength 0..1 - от лёгкого ветерка до бури;
    whistle 0..1 - свист (в щелях окна, проводах); howl 0..1 - завывания (стонущие гласные «у-у»), слышны
    только в сильный ветер: с strength выше 0.5 и тем громче, чем сильнее."""
    check_positive(dur)
    strength = float(np.clip(strength, 0.0, 1.0))
    whistle = float(np.clip(whistle, 0.0, 1.0))
    # громкость свиста растёт быстрее линейной: при 0.3 (по умолчанию) ровно как раньше, при 1 - в 11 раз громче
    w_gain = whistle * 10 ** (1.5 * (whistle - 0.3))
    howl_a = float(np.clip(howl, 0.0, 1.0)) * float(np.clip((strength - 0.5) / 0.5, 0.0, 1.0))
    rng = rng_from(seed)
    seeds = rng.integers(1 << 30, size=3)
    wf = [float(rng.uniform(420, 900)), float(rng.uniform(900, 1600))]

    def render(total: float) -> Signal:
        n = n_of(total)
        rg = np.random.default_rng(int(seeds[2]))
        gust = np.clip(0.55 + 0.45 * env.drift(total, 0.12 + 0.15 * strength, rg), 0.05, None) ** 1.5

        def ch(c: int) -> Signal:
            r = np.random.default_rng(int(seeds[c]))
            g = gust * (1 + 0.12 * env.drift(total, 0.5, r))     # каналы чуть расходятся
            fc = 250 + (600 + 1400 * strength) * g
            air = filt(osc.noise(total, "pink", r), "bandpass", fc, q=0.7, block=256)
            rumble = filt(osc.noise(total, "brown", r), "lowpass", 90 + 120 * strength, q=0.7) * (0.3 + g)
            x = air * g / (np.std(air) + 1e-12) + 0.5 * strength * rumble / (np.std(rumble) + 1e-12)
            if whistle > 0:
                for i, f in enumerate(wf):
                    fw = f * (1 + 0.12 * (g - 0.5)) * (1 + 0.01 * env.drift(total, 0.7, r))
                    w = filt(osc.noise(total, "white", r), "bandpass", fw, q=35, block=256)
                    w *= np.clip((g - 0.25) / 0.75, 0, None) ** 1.5 / (np.std(w) + 1e-12)
                    x += w_gain * (2.2 if i == 0 else 1.1) * w
            if howl_a > 0:          # завывание: узкие резонансы в области гласной «у», высота едет с порывом
                rh = np.random.default_rng([int(seeds[c]), 2])
                src = osc.noise(total, "pink", rh)
                for f0 in (rh.uniform(170, 260), rh.uniform(280, 420), rh.uniform(430, 600)):
                    fh = f0 * (0.75 + 0.6 * g) * (1 + 0.03 * env.drift(total, 0.25, rh))
                    h = filt(src, "bandpass", fh, q=float(rh.uniform(12, 20)), block=256)
                    h *= np.clip((g - 0.3) / 0.7, 0, None) ** 1.3 / (np.std(h) + 1e-12)
                    x += 2.2 * howl_a * h
            return x[:n]

        return _stereo(ch)

    return _loop_or_once(render, dur, loop, -3)


# ============================================================ огонь
@register
def fire(seed: Seed = 0, dur: float = 20.0, size: str = "campfire", roar: float = 1.0, crackle: float = 1.0,
         loop: bool = True) -> Signal:
    """Огонь (стерео-петля): пламя, шипение и треск поленьев. size: candle (тихо, почти без треска) | campfire
    (костёр, камин: трепет пламени и треск) | bonfire (большой огонь: глубокий рёв и частый треск - как костёр
    в метель). roar - множитель глубокого рёва (0 - без него; у костра 6-7 - рёв как у bonfire);
    crackle - множитель частоты треска."""
    check_positive(dur)
    _choice("size", size, ("candle", "campfire", "bonfire"))
    if roar < 0 or crackle < 0:
        raise ValueError("roar и crackle не могут быть отрицательными")
    rng = rng_from(seed)
    roar_a, crack_rate, pop_rate = {"candle": (0.04, 1.5, 0.0), "campfire": (0.15, 9.0, 0.25),
                                    "bonfire": (1.0, 22.0, 0.6)}[size]
    base_roar = roar_a                   # цвет рёва - от размера, громкость - от roar
    roar_a = roar_a * roar
    crack_rate = crack_rate * crackle
    pop_rate = pop_rate * crackle
    clicks = [_tick(float(rng.uniform(1500, 7000)), 1.5, float(rng.uniform(0.0004, 0.0015)), rng)
              for _ in range(16)]
    pops = [_tick(float(rng.uniform(300, 1200)), 1.0, float(rng.uniform(0.003, 0.008)), rng) for _ in range(6)]
    seeds = rng.integers(1 << 30, size=3)

    def render(total: float) -> Signal:
        n = n_of(total)

        def ch(c: int) -> Signal:
            if size != "bonfire":
                return _small_fire(total, int(seeds[c]), size, roar_a, crackle)
            r = np.random.default_rng(int(seeds[c]))
            flick = np.clip(1 + 0.5 * env.drift(total, 1.5, r), 0.2, None)
            rr = filt(osc.noise(total, "brown", r), "lowpass", 250 + 300 * base_roar, q=0.8) * flick
            hiss = filt(osc.noise(total, "white", r), "highpass", 3500, q=0.6) * flick
            # треск: короткие очереди щелчков (полено «стреляет» сериями)
            burst = np.clip(env.drift(total, 0.3, r), 0, None) * 2 + 0.2
            crack = _scatter(n, crack_rate * burst * (1 + 4 * (r.random(n) < 0.002)), r, clicks, 0.9)
            pop = _scatter(n, np.full(n, pop_rate), r, pops, 0.5) if pop_rate > 0 else np.zeros(n)
            x = (roar_a * rr / (np.std(rr) + 1e-12) + 0.08 * hiss / (np.std(hiss) + 1e-12)
                 + 0.9 * crack / (np.max(np.abs(crack)) + 1e-12) + 0.7 * pop / (np.max(np.abs(pop)) + 1e-12))
            return x

        return reverb(_stereo(ch), rt60=0.5, damp=5000, mix=0.12, size=0.5, seed=int(seeds[2]))[:n]

    return _loop_or_once(render, dur, loop, -3)


def _small_fire(total: float, seed: int, size: str, roar_a: float, crackle: float) -> Signal:
    """Один канал костра или свечи. Главное в звуке костра - сам треск, поэтому слои сводятся так, чтобы
    треск был впереди: мелкий треск (много тихих щелчков), щелчки поленьев (звонче, с деревянным телом),
    редкие хлопки, шипение смолы и тихое пламя под всем этим."""
    r = np.random.default_rng([seed, 4])
    n = n_of(total)
    big = size == "campfire"
    micro_rate, snap_rate, pop_rate = (45.0, 2.0, 0.2) if big else (4.0, 0.25, 0.0)
    micro_p = [_tick(float(r.uniform(2000, 9000)), 1.0, float(r.uniform(0.0002, 0.0008)), r) for _ in range(16)]
    snap_p = []
    for _ in range(10):         # щелчок полена: деревянное тело + острый щелчок волокон
        body = _tick(float(r.uniform(800, 3500)), 2.5, float(r.uniform(0.002, 0.006)), r)
        tip = _tick(float(r.uniform(4000, 8000)), 1.0, 0.0004, r)
        body[: len(tip)] += 0.6 * tip[: len(body)]
        snap_p.append(body)
    pop_p = [_tick(float(r.uniform(500, 1400)), 1.2, float(r.uniform(0.003, 0.007)), r) for _ in range(4)]
    # треск идёт волнами: то затихает, то разгорается
    wave = np.clip(1 + 0.8 * env.drift(total, 0.25, r), 0.15, None) ** 2
    micro = _scatter(n, micro_rate * crackle * wave, r, micro_p, 1.1)
    snaps = _scatter(n, np.full(n, snap_rate * crackle) * wave, r, snap_p, 0.7)
    pops = _scatter(n, np.full(n, pop_rate * crackle), r, pop_p, 0.5) if pop_rate * crackle > 0 else np.zeros(n)
    pk = np.max(np.abs(micro)) + 1e-12
    # костёр: опора - средний уровень треска; свеча: треск редкий, опора - пламя (пики треска ~ в 3 раза выше)
    # (уровень треска при crackle=1: шум из N щелчков растёт как sqrt(N), так что гуще - значит и громче)
    rms = (np.sqrt(np.mean(micro ** 2) / max(crackle, 1e-6)) + 1e-12) if big else pk / 3.0
    x = micro / rms
    x += 1.4 * (pk / rms) * snaps / (np.max(np.abs(snaps)) + 1e-12)
    if np.any(pops):
        x += 0.8 * (pk / rms) * pops / (np.max(np.abs(pops)) + 1e-12)
    # шипение смолы: короткие эпизоды узкого шипа
    gate = np.clip(env.drift(total, 0.8, r) - 0.3, 0, None) ** 2
    sizzle = filt(osc.noise(total, "white", r), "bandpass", float(r.uniform(3000, 4500)), q=1.5) * gate
    x += 0.25 * sizzle / (np.std(sizzle) + 1e-12) * (1.0 if big else 0.4)
    # пламя: тихий мягкий низ, без резкой модуляции
    flame = filt(osc.noise(total, "brown", r), "lowpass", 180, q=0.7) * (1 + 0.3 * env.drift(total, 2.0, r))
    x += (0.35 if big else 0.6) * flame / (np.std(flame) + 1e-12)
    if roar_a > 0:          # глубокий рёв (roar): как у bonfire
        flick = np.clip(1 + 0.5 * env.drift(total, 1.5, r), 0.2, None)
        rr = filt(osc.noise(total, "brown", r), "lowpass", 400, q=0.8) * flick
        x += roar_a * rr / (np.std(rr) + 1e-12)
    return x


# ============================================================ вода
@register
def water(seed: Seed = 0, dur: float = 20.0, kind: str = "stream", period: float = 11.0, loop: bool = True) -> Signal:
    """Вода (стерео-петля). kind: stream (ручей: плотное журчание и плеск по камням) | waves (прибой: накат,
    пауза, шипящий откат) | drip (капли в пещере/подвале, с эхом; капля - как у пресета drip) | bubbles (пузыри
    воздуха под водой всплывают пачками: аквариум, водолаз) | boil (бурление: колба, котёл, болото; до 0.5 это
    был bubbles). period - для waves: секунд от наката до наката."""
    check_positive(dur)
    check_positive(period, "period")
    _choice("kind", kind, ("stream", "waves", "drip", "bubbles", "boil"))
    rng = rng_from(seed)
    seeds = rng.integers(1 << 30, size=4)
    if kind == "stream":     # мелкие пузыри с очень коротким звоном: журчание, а не «буль-буль»
        fs = np.exp(rng.uniform(np.log(500), np.log(4000), 40))
        protos = [_bubble(float(f), float(rng.uniform(0.0015, 0.0045)), 0.25) for f in fs]
        protos += [0.8 * _bubble(float(rng.uniform(180, 450)), float(rng.uniform(0.006, 0.012)), 0.4)
                   for _ in range(6)]                       # редкие низкие «глотки»
    elif kind == "boil":
        protos = [_bubble(float(rng.uniform(400, 3500)), float(rng.uniform(0.006, 0.02)), 1.2) for _ in range(28)]
    elif kind == "bubbles":   # пачка пузырей одного размера, у каждого высота заметно растёт (пузырь всплывает)
        protos = []
        for _ in range(12):
            f0, k = float(rng.uniform(280, 1100)), int(rng.integers(3, 9))
            m = n_of(0.5)
            burst = np.zeros(m)
            tb = 0.0
            for _j in range(k):
                b = _bubble(f0 * float(rng.uniform(0.85, 1.2)), float(rng.uniform(0.01, 0.025)), 1.6)
                a = n_of(tb)
                if a + len(b) > m:
                    break
                burst[a: a + len(b)] += b * float(rng.uniform(0.5, 1.0))
                tb += float(rng.uniform(0.02, 0.06))
            protos.append(burst[: n_of(tb + 0.15)])
    elif kind == "drip":      # капля: как у пресета drip (одобрен) - синус с быстрым подъёмом высоты и щелчок
        protos = []
        for _ in range(6):
            f0 = float(rng.uniform(900, 1700))
            tt = t_axis(n_of(0.25))
            d = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 0.45 * (1 - np.exp(-tt / 0.012)))) / SR)
            d *= env.perc(0.25, 0.0008, 0.03)
            d[: n_of(0.01)] += filt(osc.noise(0.01, "white", rng), "highpass", 2000) * np.exp(
                -t_axis(n_of(0.01)) / 0.002) * 0.15
            protos.append(d)
    else:
        protos = []
    swell = period * float(rng.uniform(0.9, 1.1))

    def render(total: float) -> Signal:
        n = n_of(total)
        t = t_axis(n)

        def ch(c: int) -> Signal:
            r = np.random.default_rng(int(seeds[c]))
            if kind == "stream":
                g = np.clip(1 + 0.5 * env.drift(total, 0.6, r), 0.2, None)
                b = _scatter(n, 3500 * g, r, protos, 0.8)
                splash = filt(osc.noise(total, "pink", r), "bandpass", 1800 * (1 + 0.3 * env.drift(total, 1.2, r)),
                              q=0.5, block=256)
                splash *= np.clip(1 + 0.8 * env.drift(total, 2.5, r), 0, None)          # плеск о камни
                low = filt(osc.noise(total, "brown", r), "lowpass", 300, q=0.6)
                return (b / (np.std(b) + 1e-12) + 0.8 * splash / (np.std(splash) + 1e-12)
                        + 0.25 * low / (np.std(low) + 1e-12))
            if kind == "bubbles":
                b = _scatter(n, np.full(n, 1.8), r, protos, 0.4)
                bed = filt(osc.noise(total, "brown", r), "lowpass", 250, q=0.6)
                return b / (np.max(np.abs(b)) + 1e-12) + 0.04 * bed / (np.std(bed) + 1e-12)
            if kind == "boil":
                g = 1 + 0.3 * env.drift(total, 0.3, r)
                b = _scatter(n, 900 * g, r, protos, 0.7)
                bed = filt(osc.noise(total, "pink", r), "bandpass", 900, q=0.5)
                return b / (np.std(b) + 1e-12) + 0.35 * bed / (np.std(bed) + 1e-12)
            if kind == "drip":
                b = _scatter(n, np.full(n, 1.2), r, protos, 0.5)
                return b
            # waves: фаза наката чуть плавает, у каждого канала своя
            ph = 2 * np.pi * t / swell + 0.6 * env.drift(total, 0.05, r) + 0.3 * c
            e = (0.5 + 0.5 * np.sin(ph)) ** 3                  # резкий накат, долгий откат
            back = (0.5 + 0.5 * np.sin(ph - 2.0)) ** 2         # откат заметно позже наката
            surf = filt(osc.noise(total, "pink", r), "lowpass", 300 + 2500 * e, q=0.6, block=256) * e
            hiss = filt(osc.noise(total, "white", r), "bandpass", 4500, q=0.6) * back * (1 - e)
            low = filt(osc.noise(total, "brown", r), "lowpass", 120, q=0.7) * e
            return (surf / (np.std(surf) + 1e-12) + 0.25 * hiss / (np.std(hiss) + 1e-12)
                    + 0.4 * low / (np.std(low) + 1e-12))

        x = _stereo(ch)
        if kind == "drip":
            return reverb(x, rt60=3.0, damp=3000, mix=0.5, size=2.0, seed=int(seeds[3]))[:n]
        return x

    return _loop_or_once(render, dur, loop, -3)
