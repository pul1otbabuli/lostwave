"""Эффекты: фильтры (в т.ч. со свипом), насыщение, реверб, дилей, bitcrush, кольцевая модуляция."""
from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import fftconvolve, lfilter

from .core import SR, CurveLike, Signal, curve, n_of, rng_from, t_axis

FILTER_KINDS = ("lowpass", "highpass", "bandpass", "notch", "peak", "lowshelf", "highshelf")


# ---------------------------------------------------------------- фильтры
def _coef_vec(kind: str, f, q, gain_db: float = 0.0):
    """Коэффициенты биквада (RBJ Audio EQ Cookbook) для массивов частот/добротностей сразу.

    Возвращает (b, a) формы (m, 3), нормированные на a0.
    """
    f = np.clip(np.asarray(f, dtype=np.float64), 10.0, SR * 0.45)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.05, 200.0)
    f, q = np.broadcast_arrays(np.atleast_1d(f), np.atleast_1d(q))
    w0 = 2 * np.pi * f / SR
    cw, sw = np.cos(w0), np.sin(w0)
    al = sw / (2 * q)
    A = 10 ** (gain_db / 40.0)
    one = np.ones_like(cw)
    if kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + al, -2 * cw, 1 - al]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + al, -2 * cw, 1 - al]
    elif kind == "bandpass":  # постоянный пик 0 дБ: громкость в полосе не зависит от q
        b = [al, 0 * cw, -al]
        a = [1 + al, -2 * cw, 1 - al]
    elif kind == "notch":
        b = [one, -2 * cw, one]
        a = [1 + al, -2 * cw, 1 - al]
    elif kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind in ("lowshelf", "highshelf"):
        s = 2 * np.sqrt(A) * al
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - s)]
            a = [(A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s)]
            a = [(A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s]
    else:
        raise ValueError(f"неизвестный фильтр: {kind} ({' | '.join(FILTER_KINDS)})")
    b = np.stack(b, axis=1)
    a = np.stack(a, axis=1)
    return b / a[:, :1], a / a[:, :1]


def _coef(kind: str, f: float, q: float = 0.707, gain_db: float = 0.0):
    """Коэффициенты одного биквада: (b, a) по 3 числа."""
    b, a = _coef_vec(kind, f, q, gain_db)
    return b[0], a[0]


def _sweep_schedule(fc: Signal, qc: Signal, block: int, max_step_oct: float = 1 / 24, min_block: int = 8):
    """Расписание свипа: список блоков (начало, конец) и частота/Q для каждого.

    Коэффициенты обновляются не реже чем раз в `block` сэмплов и меняются не больше чем на
    max_step_oct октавы (частота и Q в log2) за блок. Мгновенный скачок кривой превращается
    в быстрое скольжение (1/24 октавы за min_block сэмплов, ~250 окт/с): так биквад не
    раскачивается на быстрых свипах.
    """
    n = len(fc)
    lf = np.log2(np.clip(fc, 10.0, SR * 0.45))
    lq = np.log2(np.clip(qc, 0.05, 200.0))
    step = np.abs(np.diff(lf, prepend=lf[0])) + np.abs(np.diff(lq, prepend=lq[0]))
    marks = np.nonzero(np.diff(np.floor(np.cumsum(step) / max_step_oct), prepend=0.0) > 0)[0]
    cand = np.union1d(np.arange(0, n, block), marks)
    grid = [0]
    for b in cand[1:]:
        if b - grid[-1] >= min_block:
            grid.append(int(b))
    grid.append(n)
    starts, ends, fs, qs = [], [], [], []
    cur_f, cur_q = lf[0], lq[0]
    pos, gi = 0, 1
    while pos < n:
        while grid[gi] <= pos:
            gi += 1
        nxt = grid[gi]
        m = (pos + nxt) // 2
        df, dq = lf[m] - cur_f, lq[m] - cur_q
        big = max(abs(df), abs(dq))
        if big > max_step_oct * 1.0001:
            k = max_step_oct / big
            cur_f, cur_q = cur_f + df * k, cur_q + dq * k
            end = min(pos + min_block, nxt)
        else:
            cur_f, cur_q = lf[m], lq[m]
            end = nxt
        starts.append(pos)
        ends.append(end)
        fs.append(cur_f)
        qs.append(cur_q)
        pos = end
    return starts, ends, 2.0 ** np.array(fs), 2.0 ** np.array(qs)


def _merge_blocks(starts, ends, fs, qs, tol_oct: float = 1 / 200):
    """Склеить соседние блоки свипа, пока частота и Q отходят от начала участка меньше чем на tol_oct
    октавы (1/200 окт = 0.35 %, на слух неразличимо). Медленный свип (огибающая пэда, дрейф) даёт
    в десятки раз меньше вызовов lfilter; быстрый свип не меняется."""
    if len(starts) < 2:
        return starts, ends, fs, qs
    lf, lq = np.log2(fs), np.log2(qs)
    keep = [0]
    for i in range(1, len(starts)):
        j = keep[-1]
        if abs(lf[i] - lf[j]) >= tol_oct or abs(lq[i] - lq[j]) >= tol_oct:
            keep.append(i)
    keep_a = np.array(keep)
    new_ends = [starts[k] for k in keep[1:]] + [ends[-1]]
    return [starts[k] for k in keep], new_ends, fs[keep_a], qs[keep_a]


def filt(x: ArrayLike, kind: str, f: CurveLike, q: CurveLike = 0.707, gain_db: float = 0.0,
         order: int = 1, block: int = 128) -> Signal:
    """Биквад-фильтр. f и q - число ИЛИ кривая (тогда это свип).

    kind: lowpass | highpass | bandpass | notch | peak | lowshelf | highshelf
    order: сколько раз применить (каждый раз +12 дБ/окт для lowpass/highpass; для peak/shelf
    усиление тоже умножается). Свип пересчитывает коэффициенты не реже чем раз в `block`
    сэмплов и дробит блоки на быстрых участках (не больше 1/24 октавы за блок); мгновенные
    скачки кривой сглаживаются до ~250 октав/с, иначе биквад даёт выброс.
    Частота ограничивается диапазоном 10 Гц .. 0.45*SR, Q - диапазоном 0.05..200.
    """
    x = np.asarray(x, dtype=np.float64)
    if kind not in FILTER_KINDS:
        raise ValueError(f"неизвестный фильтр: {kind} ({' | '.join(FILTER_KINDS)})")
    if len(x) == 0:
        return x.copy()
    static = np.ndim(f) == 0 and np.ndim(q) == 0
    if not static:
        n = len(x)
        fc, qc = curve(f, n), curve(q, n)
        starts, ends, fb, qb = _merge_blocks(*_sweep_schedule(fc, qc, max(int(block), 8)))
        bs, as_ = _coef_vec(kind, fb, qb, gain_db)
    for _ in range(max(int(order), 1)):
        if static:
            b, a = _coef(kind, f, q, gain_db)
            x = lfilter(b, a, x, axis=0)
        else:
            zi = np.zeros((2,) + x.shape[1:])
            out = np.empty_like(x)
            for i, (s, e) in enumerate(zip(starts, ends)):
                out[s:e], zi = lfilter(bs[i], as_[i], x[s:e], axis=0, zi=zi)
            x = out
    return x


def dc_block(x: ArrayLike, cutoff: float = 10.0) -> Signal:
    """Убрать постоянную составляющую (однополюсный ФВЧ с частотой среза cutoff, Гц)."""
    x = np.asarray(x, dtype=np.float64)
    R = float(np.exp(-2 * np.pi * cutoff / SR))
    return lfilter([(1 + R) / 2, -(1 + R) / 2], [1.0, -R], x, axis=0)


# ---------------------------------------------------------------- искажение
def sat(x: ArrayLike, drive: float = 2.0, asym: float = 0.0) -> Signal:
    """Мягкое насыщение tanh. Вход 1.0 даёт выход 1.0.

    asym > 0 добавляет чётные гармоники (теплее/грязнее), но и постоянную составляющую:
    после него делайте ``dc_block``. С asym отрицательная полуволна может превышать 1.
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.tanh(drive * x + asym) - np.tanh(asym)
    norm = max(np.tanh(drive + asym) - np.tanh(asym), 1e-6)
    return d / norm


def bitcrush(x: ArrayLike, bits: int = 8, down: int = 1) -> Signal:
    """Редукция разрядности (bits) и частоты (каждый down-й сэмпл повторяется) - рация, старая техника."""
    x = np.asarray(x, dtype=np.float64)
    down = int(down)
    if down > 1:
        n = len(x)
        x = np.repeat(x[::down], down, axis=0)[:n]
    if bits < 24:
        q = 2.0 ** (int(bits) - 1)
        x = np.round(x * q) / q
    return x


def _mod_shape(x: Signal, m: Signal) -> Signal:
    return m[:, None] if x.ndim == 2 else m


def ringmod(x: ArrayLike, freq: CurveLike, mix: float = 1.0) -> Signal:
    """Кольцевая модуляция синусом частоты freq (число/кривая). mix 0..1."""
    x = np.asarray(x, dtype=np.float64)
    f = curve(freq, len(x))
    m = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return x * (1 - mix) + x * _mod_shape(x, m) * mix


def tremolo(x: ArrayLike, rate: CurveLike, depth: float = 0.5) -> Signal:
    """Тремоло: громкость качается от 1 до 1-depth с частотой rate (Гц, число/кривая)."""
    x = np.asarray(x, dtype=np.float64)
    r = curve(rate, len(x))
    m = 1 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(r) / SR))
    return x * _mod_shape(x, m)


def limit(x: ArrayLike, ceil_db: float = -1.0) -> Signal:
    """Мягкий клиппер tanh: пик никогда не превышает ceil_db. Это не прозрачный лимитер:
    tanh чуть сжимает и тихие участки, поэтому подавайте сигнал с запасом."""
    c = 10 ** (ceil_db / 20)
    return c * np.tanh(np.asarray(x, dtype=np.float64) / c)


def speed(x: ArrayLike, ratio: float) -> Signal:
    """Смена скорости/высоты проигрывания (ratio=2 -> октава вверх, вдвое короче).

    Линейная интерполяция: при ratio > 1 возможен лёгкий алиасинг верхов.
    """
    if ratio <= 0:
        raise ValueError("ratio должен быть > 0")
    x = np.asarray(x, dtype=np.float64)
    n_out = max(2, int(len(x) / ratio))
    src = np.linspace(0, len(x) - 1, n_out)
    grid = np.arange(len(x))
    if x.ndim == 1:
        return np.interp(src, grid, x)
    return np.stack([np.interp(src, grid, x[:, c]) for c in range(x.shape[1])], axis=1)


# ---------------------------------------------------------------- пространство
def delay(x: ArrayLike, time: float = 0.3, feedback: float = 0.4, mix: float = 0.3,
          damp: Optional[float] = 4000.0) -> Signal:
    """Эхо: повторы каждые time с, каждый тише в feedback раз и темнее (lowpass damp, None - без).

    feedback 0..0.95. Выход длиннее входа на хвост повторов (до ~-60 дБ).
    """
    if not 0 <= feedback < 1:
        raise ValueError("feedback должен быть в диапазоне 0..1 (не включая 1)")
    x = np.asarray(x, dtype=np.float64)
    d = n_of(time)
    taps = int(min(24, max(1, np.ceil(np.log(1e-3) / np.log(max(feedback, 1e-3))))))
    shape = (len(x) + d * taps,) + x.shape[1:]
    wet = np.zeros(shape)
    cur = x
    for k in range(1, taps + 1):
        cur = filt(cur, "lowpass", damp) if damp else cur
        wet[k * d: k * d + len(x)] += cur * (feedback ** k)
    dry = np.zeros(shape)
    dry[: len(x)] = x
    return dry * (1 - mix * 0.5) + wet * mix


def make_ir(rt60: float = 2.0, damp: float = 5000.0, predelay: float = 0.02, size: float = 1.0,
            seed: int = 0, channels: int = 2) -> List[Signal]:
    """Синтетическая импульсная характеристика комнаты: экспоненциально затухающий шум,
    темнеющий со временем, + ранние отражения. Возвращает список IR по каналам
    (каждая нормирована по энергии = 1; хвост мягко сведён в ноль)."""
    if rt60 <= 0:
        raise ValueError("rt60 должен быть > 0")
    rng = rng_from(seed)
    predelay = max(predelay, 0.0)
    length = min(rt60 * 1.15, 10.0) + predelay
    n_ir = n_of(length)
    t = t_axis(n_ir)
    pre = n_of(predelay) if predelay > 0 else 0
    tail_fade = np.ones(n_ir)
    k = max(2, n_ir // 10)
    tail_fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    irs = []
    for _ in range(channels):
        tt = np.maximum(t - predelay, 0)
        nz = rng.standard_normal(n_ir)
        env = 10 ** (-3.0 * tt / rt60)
        ramp = 1 - np.exp(-tt / (0.015 * max(size, 0.1)))
        ir = nz * env * ramp
        ir[:pre] = 0
        fc = damp + (14000.0 - damp) * np.exp(-tt / max(rt60 * 0.25, 0.05))
        ir = filt(ir, "lowpass", fc, q=0.6, block=512)
        for _ in range(10):
            tap = pre + n_of(rng.uniform(0.004, 0.09 * size))
            if tap < n_ir:
                ir[tap] += rng.choice([-1, 1]) * rng.uniform(2.0, 5.0)
        ir = ir * tail_fade
        irs.append(ir / np.sqrt(np.sum(ir ** 2) + 1e-12))
    return irs


IRLike = Union[ArrayLike, Sequence[ArrayLike]]


def _ir_channels(ir: IRLike, ch: int) -> List[Signal]:
    """IR (моно (n,), стерео (n, 2) или список каналов) -> список из ch IR, нормированных по энергии."""
    if isinstance(ir, (list, tuple)):
        chans = [np.asarray(c, dtype=np.float64) for c in ir]
    else:
        a = np.asarray(ir, dtype=np.float64)
        chans = [a] if a.ndim == 1 else [a[:, c] for c in range(a.shape[1])]
    chans = [c / np.sqrt(np.sum(c ** 2) + 1e-12) for c in chans]
    return [chans[c % len(chans)] for c in range(ch)]


def reverb(x: ArrayLike, rt60: float = 2.0, damp: float = 5000.0, predelay: float = 0.02,
           mix: float = 0.3, size: float = 1.0, seed: int = 0, stereo: bool = True,
           ir: Optional[IRLike] = None) -> Signal:
    """Реверб свёрткой. Выход длиннее входа на длину IR.

    По умолчанию IR синтетическая (rt60 - время затухания на 60 дБ, damp - во что «темнеет»
    хвост, size - размер помещения). ir - своя/реальная IR (см. ``lostwave.sample.load_ir``),
    тогда rt60/damp/predelay/size/seed игнорируются. mix 0..1 - доля «мокрого» сигнала.
    Стерео-вход или stereo=True -> стерео-выход.
    """
    x = np.asarray(x, dtype=np.float64)
    ch = 2 if (stereo or x.ndim == 2) else 1
    irs = _ir_channels(ir, ch) if ir is not None else make_ir(rt60, damp, predelay, size, seed, ch)
    xin = [x] * ch if x.ndim == 1 else [x[:, c % x.shape[1]] for c in range(ch)]
    wet = np.stack([fftconvolve(xin[c], irs[c]) for c in range(ch)], axis=1)
    dry = np.zeros_like(wet)
    for c in range(ch):
        dry[: len(xin[c]), c] = xin[c]
    out = dry * (1 - mix) + wet * mix
    return out if ch == 2 else out[:, 0]


def autopan(x: ArrayLike, rate: float = 0.2, depth: float = 0.6) -> Signal:
    """Автопанорама синусом (rate Гц, depth 0..1). Результат стерео; в центре каждый канал = вход."""
    x = np.asarray(x, dtype=np.float64)
    t = t_axis(len(x))
    p = depth * np.sin(2 * np.pi * rate * t)
    m = x if x.ndim == 1 else x.mean(axis=1)
    ang = (p + 1) * np.pi / 4
    return np.stack([m * np.cos(ang), m * np.sin(ang)], axis=1) * np.sqrt(2)


def tape(x: ArrayLike, wow: float = 0.5, flutter: float = 0.5, hiss: float = 0.3, dropouts: float = 0.3,
         age: float = 0.5, seed=None) -> Signal:
    """Старая плёнка (кассета/VHS) для любого звука.

    wow - медленное плавание скорости (0.3-1.5 Гц, до ±0.6 % при 1), flutter - быстрое дрожание (6-14 Гц,
    до ±0.15 %), hiss - шипение плёнки, dropouts - частота выпадений (короткие провалы громкости и верхов),
    age - потеря верхов и лёгкое насыщение. Все параметры 0..1. Длина сигнала сохраняется.
    """
    from . import osc
    from .env import drift
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return x.copy()
    r = rng_from(seed)
    dur = n / SR
    t = t_axis(n)
    # скорость ленты: 1 + плавание + дрожание; читаем вход по «искривлённому» времени
    w_rate = float(r.uniform(0.3, 1.5))
    dev = 0.006 * wow * (0.6 * np.sin(2 * np.pi * w_rate * t + r.uniform(0, 6.3)) + 0.4 * drift(dur, 1.5, r))
    f_rate = float(r.uniform(6, 14))
    dev += 0.0015 * flutter * (np.sin(2 * np.pi * f_rate * t) * (0.7 + 0.3 * drift(dur, 3.0, r)))
    pos = np.cumsum(1.0 + dev) - 1.0
    pos = np.clip(pos - pos[0], 0, n - 1)
    idx = np.arange(n)
    chans = [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]
    y = np.stack([np.interp(pos, idx, c) for c in chans], axis=1)
    # возраст: срез верхов и мягкое насыщение
    if age > 0:
        y = filt(y, "lowpass", 16000 - 10000 * age, q=0.6)
        y = sat(y, 1.0 + 1.5 * age)
    # выпадения: короткие провалы уровня, во время провала верха тонут сильнее
    if dropouts > 0:
        gate = np.ones(n)
        for _ in range(int(r.poisson(dropouts * dur * 1.5))):
            a0 = int(r.integers(0, n))
            ln = int(r.uniform(0.02, 0.15) * SR)
            gate[a0: a0 + ln] = min(gate[a0], float(r.uniform(0.05, 0.5)))
        gate = filt(gate, "lowpass", 40.0)
        dull = filt(y, "lowpass", 2500)
        k = gate[:, None]
        y = y * k + dull * (1 - k) * k
    if hiss > 0:
        h = filt(osc.noise(dur, "pink", r), "highpass", 1500)
        level = 10 ** ((-46 + 16 * hiss) / 20) * max(float(np.max(np.abs(y))), 1e-3)
        y = y + level * h[:, None]
    return y[:, 0] if x.ndim == 1 else y
