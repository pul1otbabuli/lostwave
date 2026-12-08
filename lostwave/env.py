"""Огибающие и модуляторы. Именно «живое» движение параметров отличает звук от статичного писка."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .core import SR, CurveLike, Seed, Signal, curve, n_of, rng_from, t_axis


def decay(dur: float, tau: float) -> Signal:
    """Экспоненциальное затухание exp(-t/tau), tau > 0 (с)."""
    return np.exp(-t_axis(n_of(dur)) / max(tau, 1e-6))


def perc(dur: float, attack: float = 0.002, tau: float = 0.1) -> Signal:
    """Перкуссионная огибающая: линейная атака attack (с) -> экспоненциальный спад с tau (с)."""
    t = t_axis(n_of(dur))
    a = max(attack, 1.0 / SR)
    return np.minimum(t / a, 1.0) * np.exp(-t / max(tau, 1e-6))


def adsr(dur: float, a: float = 0.01, d: float = 0.1, s: float = 0.7, r: float = 0.2,
         power: float = 2.0) -> Signal:
    """ADSR с изогнутыми сегментами. dur - полная длина, включая release r.

    Начинается с нуля и заканчивается нулём. Если a + d + r > dur, все три фазы
    пропорционально сжимаются, чтобы release всегда успел отыграть.
    """
    n = n_of(dur)
    t = t_axis(n)
    t_end = (n - 1) / SR  # момент последнего сэмпла: release заканчивается ровно на нём
    total = a + d + r
    if total > t_end > 0:
        k = t_end / total
        a, d, r = a * k, d * k, r * k
    rel_start = t_end - r
    att = np.clip(t / max(a, 1e-4), 0, 1) ** (1 / power)
    dec = 1 - (1 - s) * (1 - np.exp(-np.maximum(t - a, 0.0) / max(d / 3, 1e-4)))
    env = np.where(t < a, att, dec)
    rel = np.clip(1 - (t - rel_start) / max(r, 1e-4), 0, 1) ** power
    return env * np.where(t > rel_start, rel, 1.0)


def points(pts: Sequence[Tuple[float, float]], dur: float, ease: bool = True) -> Signal:
    """Кривая по точкам [(t, value), ...] (t в секундах). ease=True - плавные переходы (smoothstep).

    До первой точки держится её значение, после последней - значение последней.
    """
    if len(pts) == 0:
        raise ValueError("points: нужна хотя бы одна точка")
    n = n_of(dur)
    t = t_axis(n)
    ts = np.array([p[0] for p in pts], dtype=float)
    vs = np.array([p[1] for p in pts], dtype=float)
    if len(ts) == 1:
        return np.full(n, vs[0])
    order = np.argsort(ts, kind="stable")
    ts, vs = ts[order], vs[order]
    if not ease:
        return np.interp(t, ts, vs)
    idx = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    t0, t1 = ts[idx], ts[idx + 1]
    f = np.clip((t - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
    f = f * f * (3 - 2 * f)
    out = vs[idx] * (1 - f) + vs[idx + 1] * f
    out = np.where(t < ts[0], vs[0], out)
    return np.where(t > ts[-1], vs[-1], out)


def drift(dur: float, rate: float = 0.5, rng: Seed = None) -> Signal:
    """Плавный случайный дрейф в диапазоне [-1, 1]. rate - примерно сколько «новых целей» в секунду.

    Умножайте на глубину и подмешивайте в частоту/срез фильтра/громкость, чтобы звук «дышал».
    """
    r = rng_from(0 if rng is None else rng)
    n = n_of(dur)
    k = max(3, int(dur * max(rate, 0.0)) + 3)
    pts = r.uniform(-1, 1, k)
    # кривая медленная (сегмент >= ~0.1 с): считаем её каждые 32 сэмпла и интерполируем линейно,
    # ошибка < 1e-4 - в разы быстрее, чем косинус на каждом сэмпле
    step = 32
    idx = np.arange(0, n, step, dtype=float)
    if n and idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    x = idx * ((k - 1) / max(n - 1, 1))
    i = np.minimum(np.floor(x).astype(int), k - 2)
    f = x - i
    f = (1 - np.cos(np.pi * f)) / 2
    ctl = pts[i] * (1 - f) + pts[i + 1] * f
    return np.interp(np.arange(n, dtype=float), idx, ctl) if n else ctl


def lfo(dur: float, rate: CurveLike, shape: str = "sine", phase: float = 0.0) -> Signal:
    """Периодический модулятор -1..1: sine / tri / saw / square. rate - число или кривая (Гц);
    phase - начальная фаза в периодах 0..1."""
    n = n_of(dur)
    r = curve(rate, n)
    ph = np.concatenate(([0.0], np.cumsum(r[:-1]))) / SR + phase
    ph -= np.floor(ph)  # = ph % 1.0 побитово, но быстрее
    if shape == "sine":
        return np.sin(2 * np.pi * ph)
    if shape == "tri":
        return 4 * np.abs(ph - 0.5) - 1
    if shape == "saw":
        return 2 * ph - 1
    if shape == "square":
        return np.where(ph < 0.5, 1.0, -1.0)
    raise ValueError(f"неизвестная форма LFO: {shape} (sine | tri | saw | square)")


def window_bursts(dur: float, centers: Sequence[float], lengths: Sequence[float],
                  amps: Optional[Sequence[float]] = None) -> Signal:
    """Огибающая из «колоколообразных» (Hann) всплесков: слоги шёпота, вдохи и т.п.

    centers - центры всплесков (с), lengths - их длины (с), amps - громкости (по умолчанию 1).
    Перекрывающиеся всплески не складываются: берётся максимум, поэтому результат <= max(amps).
    """
    n = n_of(dur)
    out = np.zeros(n)
    for i, (c, L) in enumerate(zip(centers, lengths)):
        s = int(round((c - L / 2) * SR))
        m = int(round(L * SR))
        if m < 2:
            continue
        w = np.hanning(m)
        a = 1.0 if amps is None else amps[i]
        lo, hi = max(s, 0), min(s + m, n)
        if hi > lo:
            out[lo:hi] = np.maximum(out[lo:hi], a * w[lo - s: hi - s])
    return out
