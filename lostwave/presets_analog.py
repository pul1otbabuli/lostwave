"""Пресеты «аналогового хоррора»: плёнка, кинескоп, винил, радио, счётчик Гейгера, реле, печатная машинка, сирена.

Регистрируются в общем ``presets.REGISTRY`` (``lw.make("vhs", seed=1)``). Голос в numbers_station и
radio_tuning - абстрактный синтетический: формантный «лепет» без слов и без записей.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from . import env, osc
from .core import SR, Canvas, Seed, Signal, check_positive, fade, n_of, pan, rng_from, t_axis, to_stereo
from .fx import bitcrush, filt, reverb, sat, tape
from .presets import _contact, _excite, _finish, _modal_ir, _resonate, register

# форманты гласных (Гц): условный «голос» без слов
_VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (570, 840, 2410), (440, 1020, 2240),
           (300, 870, 2240), (660, 1720, 2410)]


def _babble(dur: float, rng, f0: float = 120.0, rate: float = 4.5) -> Signal:
    """Абстрактный синтетический «голос»: импульсы связок + меняющиеся форманты гласных, шумные согласные.
    Слогов ~rate в секунду, интонация плавает. Слов нет и быть не может."""
    n = n_of(dur)
    t = 0.0
    out = np.zeros(n)
    while t < dur - 0.05:
        syl = float(rng.uniform(0.6, 1.4)) / rate
        a, ln = n_of(t), n_of(min(syl, dur - t))
        if ln < 64:
            break
        d = ln / SR
        pitch = f0 * 2 ** (env.points([(0, float(rng.uniform(-0.15, 0.15))), (d, float(rng.uniform(-0.25, 0.1)))],
                                      d) + 0.02 * env.drift(d, 8.0, rng))
        src = osc.impulses(d, pitch, rng, jitter=0.03, amp_var=0.1)
        vow = _VOWELS[int(rng.integers(len(_VOWELS)))]
        voiced = _resonate(src, vow, [8, 12, 14], [1.0, 0.6, 0.3])
        cons = filt(osc.noise(d, "white", rng), "bandpass", float(rng.uniform(2500, 6000)), q=1.5)
        cons *= env.perc(d, 0.002, 0.03) * float(rng.uniform(0.0, 0.5))
        seg = voiced * np.sin(np.pi * np.linspace(0, 1, ln)) ** 0.7 + cons
        out[a: a + ln] += seg * float(rng.uniform(0.6, 1.0))
        t += syl + (float(rng.uniform(0.1, 0.5)) if rng.random() < 0.18 else 0.0)  # паузы между «словами»
    return out


def _am_radio(x: Signal, rng, static: float = 0.3) -> Signal:
    """Средние волны: полоса 300-3000 Гц, лёгкое насыщение, медленные замирания (QSB) и треск."""
    dur = len(x) / SR
    y = filt(filt(x, "highpass", 300, order=2), "lowpass", 3000, order=2)
    y = sat(y / (np.max(np.abs(y)) + 1e-12), 1.8)
    qsb = 0.65 + 0.35 * env.drift(dur, 0.6, rng)
    crackle = osc.impulses(dur, 25 * static + 1, rng, jitter=0.9, amp_var=0.9) * 0.6
    hiss = filt(osc.noise(dur, "white", rng), "bandpass", 1500, q=0.4) * 0.15 * static
    return y * qsb + filt(crackle, "highpass", 800) + hiss


@register
def vhs(seed: Seed = 0, dur: float = 6.0, wobble: float = 0.7, noise: float = 0.5) -> Signal:
    """Плёнка VHS: тихий тёмный аккорд из «саундтрека» на растянутой плёнке, гул и тиканье переключения
    головок (59.94 Гц), шипение, выпадения. wobble 0..1 - плавание скорости, noise 0..1 - шум и выпадения."""
    check_positive(dur)
    rng = rng_from(seed)
    root = float(rng.uniform(98, 147))
    chord = [root, root * 2 ** (3 / 12), root * 2 ** (7 / 12), root * 2 ** (10 / 12), root * 2]
    pad = sum(osc.saw(f * (1 + 0.002 * env.drift(dur, 0.5, rng)), dur, rng) * float(rng.uniform(0.5, 1.0))
              for f in chord)
    pad = filt(pad, "lowpass", 1400 + 600 * env.drift(dur, 0.3, rng), q=0.8) * env.points(
        [(0, 0.0), (min(1.0, dur / 3), 1.0), (dur, 0.9)], dur)
    head = osc.impulses(dur, 59.94, rng, jitter=0.0, amp_var=0.2)
    head = filt(head, "bandpass", 4000, q=2) * 0.5 + filt(head, "lowpass", 300) * 2.0
    hum = osc.sine(59.94, dur, rng) * 0.05 + osc.sine(119.88, dur, rng) * 0.03
    x = to_stereo(pad * 0.5 + head * 0.5 * noise + hum)
    # wobble до ±1.8 % скорости (~30 центов: «плывущая» плёнка), noise - шипение до -14 дБ от пика
    x = tape(x, wow=3.0 * wobble, flutter=0.5 + 1.5 * wobble, hiss=0.2 + 1.8 * noise, dropouts=0.2 + 1.3 * noise,
             age=0.7, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.05, 0.3, -3)


@register
def crt_whine(seed: Seed = 0, dur: float = 5.0, standard: str = "pal", hum: float = 0.5) -> Signal:
    """Свист строчной развёртки старого телевизора (PAL 15625 Гц / NTSC 15734 Гц) плюс гул трансформатора
    и электрическое жужжание. Высокий свист слышат не все (особенно после 30 лет) - это нормально."""
    check_positive(dur)
    if standard not in ("pal", "ntsc"):
        raise ValueError("standard: pal | ntsc")
    rng = rng_from(seed)
    f_line = 15625.0 if standard == "pal" else 15734.0
    mains = 50.0 if standard == "pal" else 60.0
    whine = osc.sine(f_line * (1 + 0.0004 * env.drift(dur, 1.0, rng)), dur, rng)
    whine *= 0.7 + 0.3 * env.drift(dur, 0.8, rng)
    buzz = sum(osc.sine(mains * k, dur, rng) / k for k in (1, 2, 3, 4, 6)) * 0.5
    buzz += filt(osc.square(mains * 2, dur, rng=rng), "bandpass", 900, q=1.2) * 0.15
    on = env.points([(0, 0.0), (0.15, 1.0)], dur)
    x = whine * 0.25 + buzz * hum * on
    pop = filt(osc.noise(0.03, "white", rng) * env.perc(0.03, 0.0005, 0.006), "lowpass", 3000)
    x[: len(pop)] += pop * 0.8                                   # щелчок включения
    return _finish(x, 0.002, 0.2, -6)


def _vinyl_record(rng, dur: float, wear: float, rpm: float) -> Signal:
    """Треск винила: густой мелкий «шорох-треск» (сотни крошечных щелчков в секунду, в каналах разный),
    редкие громкие щелчки пыли, шипение, рокот; царапина раз в оборот - короткая пачка щелчков."""
    n = n_of(dur)
    rev = 60.0 / rpm
    t0 = float(rng.uniform(0, rev))
    chans = []
    pops = osc.impulses(dur, 0.6 + 4.0 * wear, rng, jitter=1.0, amp_var=0.9) * np.minimum(rng.pareto(2.5, n) + 1, 3)
    pop = filt(pops, "lowpass", 4000, order=2)
    scratch = np.zeros(n)
    t = t0
    while t < dur:
        for _ in range(int(rng.integers(2, 5))):
            k = n_of(t + float(rng.uniform(0, 0.004)))
            if k < n:
                scratch[k] += float(rng.uniform(0.3, 1.0)) * (0.3 + wear)
        t += rev
    scratch = filt(scratch, "highpass", 1500)
    for _c in range(2):
        micro = (rng.random(n) < (150 + 700 * wear) / SR) * np.minimum(rng.pareto(3.0, n) + 0.3, 2.5)
        micro = filt(filt(micro, "highpass", 2000), "lowpass", 8000, order=2)   # головка звукоснимателя не берёт верх
        hiss = filt(filt(osc.noise(dur, "pink", rng), "highpass", 2000), "lowpass", 10000) * (0.004 + 0.008 * wear)
        chans.append(0.5 * micro + hiss)
    rumble = filt(osc.noise(dur, "brown", rng), "lowpass", 45) * 0.03
    x = np.stack(chans, axis=1) + (0.25 * pop + 0.35 * scratch + rumble)[:, None]
    return _finish(x, 0.05, 0.1, -3)


@register
def vinyl_crackle(seed: Seed = 0, dur: float = 8.0, wear: float = 0.5, rpm: float = 33.33,
                  style: str = "record") -> Signal:
    """Пластинка без музыки: треск и щелчки пыли, шорох поверхности, рокот, щелчок царапины каждый оборот.
    wear 0..1 - насколько заезжена, rpm - скорость (33.33 / 45 / 78). style: record - вторая версия (густой
    мелкий треск, разный в каналах); classic - первая (слушателю показалась непохожей на пластинку)."""
    check_positive(dur)
    check_positive(rpm, "rpm")
    if style not in ("record", "classic"):
        raise ValueError("style: record | classic")
    rng = rng_from(seed)
    if style == "record":
        return _vinyl_record(rng, dur, wear, rpm)
    n = n_of(dur)
    dust = osc.impulses(dur, 8 + 60 * wear, rng, jitter=1.0, amp_var=0.95) ** 1
    dust *= rng.pareto(3.0, n) * 0.3 + 0.2
    crackle = filt(dust, "highpass", 1200) + 0.4 * filt(dust, "bandpass", 600, q=1)
    surface = filt(osc.noise(dur, "pink", rng), "bandpass", 3000, q=0.5) * (0.02 + 0.05 * wear)
    rumble = filt(osc.noise(dur, "brown", rng), "lowpass", 60) * 0.05
    rev = 60.0 / rpm
    scratch = np.zeros(n)
    t0 = float(rng.uniform(0, rev))
    while t0 < dur:
        k = n_of(t0)
        scratch[k: k + 1] = 1.0 * (0.5 + wear)
        t0 += rev
    scratch = filt(scratch, "bandpass", 1800, q=0.8) * 3.0
    x = np.stack([crackle * float(rng.uniform(0.8, 1.0)) + scratch, crackle[::-1] * 0.9 + scratch], axis=1) * 0.4
    x += (surface + rumble)[:, None]
    return _finish(x, 0.05, 0.1, -3)


@register
def numbers_station(seed: Seed = 0, dur: float = 10.0, voice: float = 0.7, static: float = 0.5,
                    pitch: float = 1.0) -> Signal:
    """«Номерная станция» на коротких волнах: позывной из нескольких нот, затем монотонный синтетический
    голос (формантный лепет без слов), всё через АМ-полосу с треском, замираниями и свистом гетеродина.
    pitch - множитель высоты позывного и свиста (0.25..3; 1 - как раньше, 2 - на октаву выше)."""
    check_positive(dur)
    if not 0.25 <= pitch <= 3.0:
        raise ValueError(f"pitch должен быть в диапазоне 0.25..3, получено {pitch}")
    rng = rng_from(seed)
    c = Canvas(dur)
    scale = [0, 2, 3, 5, 7, 8, 10, 12]
    motif = [int(rng.choice(scale)) for _ in range(5)]
    base = float(rng.uniform(440, 620)) * pitch
    t, note = 0.2, 0.32
    for _rep in range(2):
        for m in motif:
            if t + note > dur - 0.05:      # короткий dur: позывной обрывается на ноте, а не за концом звука
                break
            f = base * 2 ** (m / 12)
            tone = (osc.sine(f, note, rng) + 0.3 * osc.sine(2 * f, note, rng)) * env.perc(note, 0.005, 0.25)
            c.add(tone, t, 0.6)
            t += note + 0.05
        t += 0.4
    if voice > 0 and t < dur - 0.5:
        v = _babble(dur - t - 0.2, rng, f0=float(rng.uniform(95, 130)), rate=3.2)
        c.add(v / (np.max(np.abs(v)) + 1e-12) * voice, t, 0.9)
    x = _am_radio(c.result(), rng, static)
    f_het = float(rng.uniform(900, 1600)) * pitch
    het = osc.sine(f_het * (1 + 0.01 * env.drift(dur, 0.4, rng)), dur, rng) * 0.03 * static
    return _finish(bitcrush(x + het, 12), 0.02, 0.3, -3)


@register
def geiger(seed: Seed = 0, dur: float = 6.0, intensity: float = 0.4) -> Signal:
    """Счётчик Гейгера: случайные (пуассоновские) щелчки через маленький динамик. intensity 0..1:
    от редкого фона (~1 щелчок/с) до опасной зоны (~300/с, щелчки сливаются в треск). Мёртвое время ~1 мс."""
    check_positive(dur)
    rng = rng_from(seed)
    n = n_of(dur)
    rate = 1.0 * 300.0 ** float(np.clip(intensity, 0.0, 1.0))
    rate = rate * (1 + 0.4 * env.drift(dur, 0.7, rng))          # интенсивность «гуляет»
    p = np.clip(rate / SR, 0, 1)
    hits = rng.random(n) < p
    idx = np.nonzero(hits)[0]
    if len(idx):
        keep = np.concatenate([[True], np.diff(idx) > n_of(0.001)])
        idx = idx[keep]
    imp = np.zeros(n)
    imp[idx] = rng.uniform(0.7, 1.0, len(idx))
    tick = _contact(0.00015)
    clicks = np.convolve(imp, tick)[:n]
    speaker = _resonate(clicks, [2300, 4100, 900], [5, 6, 3], [1.0, 0.5, 0.4])
    x = filt(speaker, "highpass", 400) + 0.002 * filt(osc.noise(dur, "white", rng), "highpass", 2000)
    return _finish(x, 0.001, 0.05, -2)


def _relay_small(rng, clicks: int, interval: float, size: float) -> Signal:
    dur = 0.15 + clicks * interval
    n = n_of(dur)
    exc, hous = np.zeros(n), np.zeros(n)
    t = 0.01
    for _ in range(clicks):
        k = n_of(t)
        h = _contact(0.00012 * size)
        exc[k: k + len(h)] += h
        hous[k] += 1.0
        for b in range(int(rng.integers(2, 5))):                # дребезг контактов: всё мельче
            kb = k + n_of(float(rng.uniform(0.0008, 0.003)) * (b + 1))
            if kb < n:
                exc[kb] += float(rng.uniform(0.15, 0.4)) / (b + 1)
        t += interval * float(rng.uniform(0.5, 1.5))
    fr = np.exp(rng.uniform(np.log(2500 / size), np.log(13000), 14))
    steel = _excite(exc, _modal_ir(fr, rng.uniform(0.0015, 0.006, 14) * size, rng.uniform(0.3, 1.0, 14), rng))
    fh = np.exp(rng.uniform(np.log(500 / size), np.log(2500), 10))
    case = _excite(np.convolve(hous, _contact(0.0006 * size))[:n],
                   _modal_ir(fh, rng.uniform(0.002, 0.006, 10), rng.uniform(0.3, 1.0, 10), rng))
    x = steel / (np.max(np.abs(steel)) + 1e-12) + 0.35 * case / (np.max(np.abs(case)) + 1e-12)
    return _finish(filt(x, "highpass", 300), 0.001, 0.03, -2)


@register
def relay(seed: Seed = 0, clicks: int = 1, interval: float = 0.35, size: float = 1.0, style: str = "small") -> Signal:
    """Электромеханическое реле / коммутатор: удар якоря, дребезг контактов, звон пружины.
    clicks > 1 - серия переключений (как старый телефонный коммутатор), interval - средняя пауза (с).
    style: small - вторая версия (маленькая стальная деталь: короткий яркий щелчок и глухой стук корпуса);
    classic - первая (низкие моды; слушателю напомнила стук глиняной кружкой по канистре)."""
    if int(clicks) < 1:
        raise ValueError("clicks >= 1")
    check_positive(interval, "interval")
    check_positive(size, "size")
    if style not in ("small", "classic"):
        raise ValueError("style: small | classic")
    rng = rng_from(seed)
    if style == "small":
        return _relay_small(rng, int(clicks), interval, size)
    dur = 0.25 + int(clicks) * interval
    n = n_of(dur)
    exc = np.zeros(n)
    t = 0.02
    for _ in range(int(clicks)):
        k = n_of(t)
        hit = _contact(0.0004 * size)
        exc[k: k + len(hit)] += hit
        for b in range(int(rng.integers(2, 5))):                # дребезг контактов
            kb = k + n_of(float(rng.uniform(0.0015, 0.006)) * (b + 1))
            h = _contact(0.0002) * float(rng.uniform(0.1, 0.35)) / (b + 1)
            if kb + len(h) < n:
                exc[kb: kb + len(h)] += h
        t += interval * float(rng.uniform(0.5, 1.5))
    freqs = np.exp(rng.uniform(np.log(900 / size), np.log(9000), 14))
    taus = rng.uniform(0.004, 0.02, 14) * (1 + 3 * (freqs > 3000))
    x = _excite(exc, _modal_ir(freqs, taus, rng.uniform(0.3, 1.0, 14), rng))
    x = filt(x, "highpass", 300)
    return _finish(x, 0.001, 0.05, -2)


def _typewriter_mech(rng, dur: float, wpm: float, room: float) -> Signal:
    """Каждая буква - три события: клавиша идёт вниз (мягкий щелчок рычага), литера бьёт по валику через
    бумагу (самый громкий, жёсткий удар: рама звенит, бумага шлёпает), спуск каретки сдвигает её на шаг
    (тихий металлический тик). Слова пачками, пробел - без удара литеры. За 5 знаков до конца строки -
    звонок; в конце - перевод строки (два щелчка), каретка едет с трещоткой и бьёт в упор."""
    n = n_of(dur)
    keys, ticks, slaps, thuds = (np.zeros(n) for _ in range(4))
    bars = [np.zeros(n) for _ in range(5)]                  # у каждой литеры свой рычаг - свой звон
    cps = wpm * 5 / 60

    def put(arr: np.ndarray, t: float, a: float) -> None:
        k = n_of(t)
        if 0 <= k < n:
            arr[k] += a

    line = int(rng.integers(26, 40))
    col, t, events = line - int(rng.integers(8, 14)), 0.12, []       # начинаем с середины строки
    while t < dur - 0.25:
        word = int(rng.integers(2, 9))
        for _ in range(word):
            if t >= dur - 0.25:
                break
            put(keys, t, float(rng.uniform(0.2, 0.3)))
            tb = t + float(rng.uniform(0.012, 0.02))
            a = float(rng.uniform(0.75, 1.0))
            put(bars[int(rng.integers(0, 5))], tb, a)
            put(slaps, tb, a)
            put(thuds, tb, a)
            put(ticks, tb + float(rng.uniform(0.018, 0.03)), float(rng.uniform(0.15, 0.25)))
            put(keys, t + float(rng.uniform(0.07, 0.1)), 0.08)            # клавиша возвращается
            col += 1
            if col == line - 5:
                events.append(("bell", tb + 0.01))
            t += float(rng.gamma(5.0, 1 / (5.0 * cps * 1.15)))
        put(keys, t, 0.4)                                                   # пробел: широкая клавиша
        put(ticks, t + 0.025, 0.2)
        col += 1
        t += float(rng.gamma(4.0, 1 / (4.0 * cps * 0.8)))
        if col >= line and t < dur - 1.0:
            events.append(("return", t))
            t += 1.0
            col = 0
            line = int(rng.integers(26, 40))

    def body(lo, hi, nm, tau, tilt):
        fr = np.exp(rng.uniform(np.log(lo), np.log(hi), nm))
        return _modal_ir(fr, rng.uniform(*tau, nm), rng.uniform(0.3, 1.0, nm) * (fr / 1000) ** tilt, rng)

    key_ir = body(500, 4500, 16, (0.004, 0.015), -0.2)
    frame_ir = body(250, 7500, 34, (0.01, 0.045), -0.1)
    bar_irs = []
    for _ in range(5):
        own = body(900, 6000, 8, (0.005, 0.02), 0.0)[: len(frame_ir)]
        bar_irs.append(frame_ir + 0.6 * np.pad(own, (0, len(frame_ir) - len(own))))
    platen_ir = body(120, 900, 10, (0.006, 0.02), -0.3)      # резиновый валик: глухой «чанк»
    tick_ir = body(2000, 9500, 10, (0.002, 0.009), 0.0)
    slap = filt(osc.noise(0.02, "white", rng), "highpass", 1200) * np.exp(-t_axis(n_of(0.02)) / 0.0025)
    strike = _contact(0.00015)
    x = (0.6 * _excite(np.convolve(keys, _contact(0.0008))[:n], key_ir)
         + sum(_excite(np.convolve(b, strike)[:n], ir) for b, ir in zip(bars, bar_irs))
         + 0.5 * _excite(np.convolve(thuds, _contact(0.0012))[:n], platen_ir)
         + 0.08 * fftconvolve(slaps, slap)[:n]
         + 0.5 * _excite(np.convolve(ticks, _contact(0.0002))[:n], tick_ir))
    pk = np.max(np.abs(x)) + 1e-12
    c = Canvas(dur)
    for kind, te in events:
        if kind == "bell":
            ding = osc.modal([2600 * r for r in (1, 2.32, 4.25)], [0.7, 0.35, 0.15], [1, 0.35, 0.15], 1.4, rng)
            c.add(fade(ding, 0.0005, 0.3) * 0.35 * pk, te)
        else:
            lf = np.zeros(n_of(1.0))
            for tt in (0.0, float(rng.uniform(0.04, 0.07))):                # перевод строки: щелчки храповика
                lf[n_of(tt)] = 0.5
            ride = float(rng.uniform(0.35, 0.55))
            r_imp = osc.impulses(ride, float(rng.uniform(90, 160)), rng, jitter=0.3, amp_var=0.4) * 0.06
            lf[n_of(0.1): n_of(0.1) + len(r_imp)] += r_imp
            lf[n_of(0.1 + ride)] += 1.0                                     # каретка в упоре
            y = _excite(np.convolve(lf, _contact(0.0004))[: len(lf)], frame_ir)
            swish = filt(osc.noise(ride, "pink", rng), "bandpass", 1200, q=0.5) * np.sin(
                np.pi * np.linspace(0, 1, n_of(ride))) * 0.02
            y[n_of(0.1): n_of(0.1) + len(swish)] += swish
            c.add(y / (np.max(np.abs(y)) + 1e-12) * 0.8 * pk, te)
    x = x + c.result()[:n]
    x = filt(x, "highpass", 150)
    if room > 0:
        x = reverb(x, rt60=0.6, mix=room, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.001, 0.1, -2)


@register
def typewriter(seed: Seed = 0, dur: float = 4.0, wpm: float = 50.0, room: float = 0.2,
               style: str = "mechanical") -> Signal:
    """Механическая печатная машинка: удары литер по валику, стук клавиш, глухой пробел,
    в конце строки - звонок и перевод каретки с трещоткой. wpm - скорость печати (слов в минуту).
    style: mechanical - вторая версия (клавиша, удар литеры, спуск каретки - отдельные события; строки
    с переводом каретки); classic - первая (одному слушателю показалась непохожей)."""
    check_positive(dur)
    check_positive(wpm, "wpm")
    if style not in ("mechanical", "classic"):
        raise ValueError("style: mechanical | classic")
    rng = rng_from(seed)
    if style == "mechanical":
        return _typewriter_mech(rng, dur, wpm, room)
    n = n_of(dur)
    exc_key = np.zeros(n)
    exc_bar = np.zeros(n)
    cps = wpm * 5 / 60
    t, col = 0.1, 0
    line = int(rng.integers(18, 30))
    ret_at = None
    while t < dur - 0.3:
        k = n_of(t)
        space = rng.random() < 0.18
        kk = _contact(0.0015)
        exc_key[k: k + len(kk)] += kk * (0.5 if space else 0.3)
        if not space:
            kb = n_of(t + float(rng.uniform(0.012, 0.02)))
            hb = _contact(0.0003) * float(rng.uniform(0.7, 1.0))
            if kb + len(hb) < n:
                exc_bar[kb: kb + len(hb)] += hb
        col += 1
        if col >= line and ret_at is None:
            ret_at = t + 0.15
            break
        t += float(rng.gamma(4.0, 1 / (4.0 * cps)))
    body = _modal_ir(np.exp(rng.uniform(np.log(150), np.log(3000), 20)), rng.uniform(0.01, 0.05, 20),
                     rng.uniform(0.3, 1.0, 20), rng)
    bar = _modal_ir(np.exp(rng.uniform(np.log(1500), np.log(9000), 12)), rng.uniform(0.003, 0.012, 12),
                    rng.uniform(0.3, 1.0, 12), rng)
    x = _excite(exc_key, body) * 0.7 + _excite(exc_bar, bar)
    if ret_at is not None and ret_at < dur - 0.4:
        bell = osc.modal([2300 * r for r in (1, 2.76, 5.4)], [0.5, 0.25, 0.1], [1, 0.4, 0.2], 1.2, rng)
        c = Canvas(dur)
        c.add(fade(bell, 0, 0.2) * 0.3, ret_at)
        ratchet = osc.impulses(0.45, 38, rng, jitter=0.1, amp_var=0.3)
        c.add(_excite(ratchet, bar) * 0.5, ret_at + 0.05)
        thunk = _contact(0.004)
        tk = np.zeros(n_of(0.3))
        tk[: len(thunk)] = thunk
        c.add(_excite(tk, body), ret_at + 0.5, 0.8)
        x = x + c.result()[: len(x)]
    x = filt(x, "highpass", 120)
    if room > 0:
        x = reverb(x, rt60=0.7, mix=room, seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.001, 0.1, -2)


@register
def distant_siren(seed: Seed = 0, dur: float = 14.0, kind: str = "wail", distance: float = 0.7) -> Signal:
    """Сирена воздушной тревоги вдали. kind: wail (медленный подъём-спад механической сирены) | yelp
    (быстрые качели). distance 0..1: дальше - глуше, больше эха от зданий и «дыхания» ветра в громкости."""
    check_positive(dur)
    if kind not in ("wail", "yelp"):
        raise ValueError("kind: wail | yelp")
    rng = rng_from(seed)
    t = t_axis(n_of(dur))
    lo, hi = float(rng.uniform(250, 330)), float(rng.uniform(560, 720))
    if kind == "wail":
        period = float(rng.uniform(5.0, 8.0))
        ph = (t / period) % 1.0
        shape = np.where(ph < 0.45, np.sin(np.pi / 2 * ph / 0.45), np.cos(np.pi / 2 * (ph - 0.45) / 0.55)) ** 1.5
    else:
        shape = 0.5 + 0.5 * np.sin(2 * np.pi * float(rng.uniform(2.5, 4.0)) * t)
    f = lo + (hi - lo) * shape
    f *= 1 + 0.003 * env.drift(dur, 0.5, rng)
    rotor = osc.square(f, dur, rng=rng) * 0.4 + osc.saw(f, dur, rng) * 0.6       # прерыватель воздуха - нечётные
    rotor = filt(rotor, "lowpass", 4000 - 2800 * distance, q=0.7)
    wind = 0.6 + 0.4 * env.drift(dur, 0.25, rng) * distance                     # ветер «носит» звук
    x = rotor * wind * env.points([(0, 0.0), (1.5, 1.0), (dur - 1.5, 1.0), (dur, 0.0)], dur)
    x = pan(x, 0.3 * env.drift(dur, 0.1, rng))
    x = reverb(x, rt60=2.5 + 3.0 * distance, damp=2500, predelay=0.05 + 0.15 * distance, mix=0.3 + 0.5 * distance,
               seed=int(rng.integers(1 << 30)))
    return _finish(x, 0.5, 1.0, -3)


@register
def radio_tuning(seed: Seed = 0, dur: float = 8.0, stations: int = 3) -> Signal:
    """Кручение ручки настройки радиоприёмника: шум эфира, свисты гетеродина, обрывки «станций»
    (абстрактный голос без слов и обрывки музыки), АРУ подкачивает шум между станциями."""
    check_positive(dur)
    rng = rng_from(seed)
    n = n_of(dur)
    # положение ручки: медленные проходы с остановками; станции - точки на шкале
    knob = np.cumsum(0.4 + 1.2 * np.abs(env.drift(dur, 1.2, rng))) / SR
    knob = knob / (knob[-1] + 1e-12)
    centers = np.sort(rng.uniform(0.1, 0.9, max(int(stations), 0)))
    width = 0.035
    static = filt(osc.noise(dur, "white", rng), "bandpass", 1800, q=0.35)
    out = np.zeros(n)
    near_any = np.zeros(n)
    for i, cpos in enumerate(centers):
        d = (knob - cpos) / width
        near = np.exp(-d ** 2)
        near_any = np.maximum(near_any, near)
        if i % 2 == 0:
            prog = _babble(dur, rng, f0=float(rng.uniform(100, 200)), rate=5.0)
        else:
            root = float(rng.uniform(180, 300))
            prog = sum(osc.tri(root * r * (1 + 0.003 * env.drift(dur, 0.3, rng)), dur, rng)
                       for r in (1, 1.26, 1.5, 2.0)) * 0.3
        whistle = osc.sine(np.abs(d) * 2400 + 80, dur, rng) * np.exp(-np.abs(d) / 1.5) * 0.25
        out += prog / (np.max(np.abs(prog)) + 1e-12) * near + whistle
    agc = 1.0 - 0.8 * near_any                                     # на станции шум уходит, между - растёт
    x = _am_radio(out, rng, 0.6) * 0.8 + static * 0.5 * agc
    return _finish(x, 0.02, 0.2, -3)
