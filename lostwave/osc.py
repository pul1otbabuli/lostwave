"""Источники звука: осцилляторы (band-limited saw/square), шум, FM, модальный синтез, импульсы.

Везде ``freq`` может быть числом ИЛИ массивом (кривая частоты во времени): так делаются
питч-огибающие, глиссандо, вибрато. Случайная начальная фаза берётся из rng, поэтому
два вызова с разными seed не складываются в одинаковый звук. ``rng=None`` означает seed 0
(детерминированно), а не случайность.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.signal import lfilter

from .core import SR, CurveLike, Seed, Signal, curve, n_of, rng_from


def _phase(freq: CurveLike, n: int, rng: np.random.Generator, start: Optional[float] = None) -> Signal:
    """Накопленная фаза в периодах (1.0 = один период). start - начальная фаза 0..1 (None = случайная)."""
    f = curve(freq, n)
    ph = np.concatenate(([0.0], np.cumsum(f[:-1]))) / SR
    return ph + (rng.random() if start is None else float(start))


def _rng(rng: Seed) -> np.random.Generator:
    return rng_from(0 if rng is None else rng)


def sine(freq: CurveLike, dur: float, rng: Seed = None, phase: Optional[float] = None) -> Signal:
    """Синус. phase - начальная фаза в периодах 0..1 (None = случайная из rng)."""
    n = n_of(dur)
    return np.sin(2 * np.pi * _phase(freq, n, _rng(rng), phase))


def _blep(t: Signal, dt: Signal) -> Signal:
    """Полиномиальная поправка PolyBLEP для разрыва в фазе t (0..1) при шаге dt."""
    out = np.zeros_like(t)
    m1 = t < dt
    x = t[m1] / dt[m1]
    out[m1] = x + x - x * x - 1.0
    m2 = t > 1.0 - dt
    x = (t[m2] - 1.0) / dt[m2]
    out[m2] = x * x + x + x + 1.0
    return out


def saw(freq: CurveLike, dur: float, rng: Seed = None, phase: Optional[float] = None) -> Signal:
    """Пила -1..1 с PolyBLEP (алиасинг сильно подавлен)."""
    n = n_of(dur)
    f = curve(freq, n)
    t = _phase(f, n, _rng(rng), phase) % 1.0
    dt = np.clip(np.abs(f) / SR, 1e-6, 0.49)
    return 2.0 * t - 1.0 - _blep(t, dt)


def square(freq: CurveLike, dur: float, pw: CurveLike = 0.5, rng: Seed = None,
           phase: Optional[float] = None) -> Signal:
    """Прямоугольник -1..1 с PolyBLEP. pw - скважность 0..1 (число или кривая, ШИМ)."""
    n = n_of(dur)
    f = curve(freq, n)
    pwc = np.clip(curve(pw, n), 0.01, 0.99)
    t = _phase(f, n, _rng(rng), phase) % 1.0
    dt = np.clip(np.abs(f) / SR, 1e-6, 0.49)
    sq = np.where(t < pwc, 1.0, -1.0)
    return sq + _blep(t, dt) - _blep((t + 1.0 - pwc) % 1.0, dt)


def tri(freq: CurveLike, dur: float, rng: Seed = None, phase: Optional[float] = None) -> Signal:
    """Треугольник -1..1 (наивный: гармоники спадают как 1/k², алиасинг на высоких нотах мал)."""
    n = n_of(dur)
    t = _phase(freq, n, _rng(rng), phase) % 1.0
    return 4.0 * np.abs(t - 0.5) - 1.0


def noise(dur: float, color: str = "white", rng: Seed = None) -> Signal:
    """Шум: white / pink (-3 дБ/окт) / brown (-6 дБ/окт). Нормирован по пику = 1.

    Наклон pink/brown действует от 20 Гц вверх; ниже спектр плоский, а постоянная
    составляющая (DC) убрана, чтобы инфразвук не съедал запас по пику.
    """
    n = n_of(dur)
    w = _rng(rng).standard_normal(n)
    if color != "white":
        if color not in ("pink", "brown"):
            raise ValueError(f"неизвестный цвет шума: {color} (white | pink | brown)")
        spec = np.fft.rfft(w)
        f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.0)
        spec /= np.sqrt(f) if color == "pink" else f
        spec[0] = 0.0
        w = np.fft.irfft(spec, n)
    p = np.max(np.abs(w))
    return w / p if p > 0 else w


def fm(carrier: CurveLike, ratio: float, index: CurveLike, dur: float, rng: Seed = None) -> Signal:
    """Двухоператорный FM. carrier - частота несущей (число/кривая), ratio - модулятор/несущая,
    index - индекс модуляции (число/кривая)."""
    r = _rng(rng)
    n = n_of(dur)
    fc = curve(carrier, n)
    pc = _phase(fc, n, r)
    pm = _phase(fc * ratio, n, r)
    return np.sin(2 * np.pi * pc + curve(index, n) * np.sin(2 * np.pi * pm))


def additive(freqs: Sequence[CurveLike], amps: Sequence[float], dur: float, rng: Seed = None) -> Signal:
    """Сумма синусов с заданными амплитудами (частоты - числа или кривые)."""
    r = _rng(rng)
    out = np.zeros(n_of(dur))
    for f, a in zip(freqs, amps):
        out += a * sine(f, dur, r)
    return out


def modal(freqs: Sequence[float], taus: Sequence[float], amps: Sequence[float], dur: float,
          rng: Seed = None) -> Signal:
    """Модальный синтез: набор затухающих синусов (колокола, металл, дерево, стекло, гребёнка).

    freqs - частоты мод (Гц); taus - постоянные затухания (с, > 0); amps - громкости.
    Моды выше 0.45*SR пропускаются (нет алиасинга). Звук НЕ затухает до нуля сам:
    если dur короче ~7*max(tau), сделайте ``fade`` в конце. Каждая мода считается только
    на первых 12*tau секундах (дальше она тише -100 дБ) - это сильно ускоряет длинные ноты.
    """
    r = _rng(rng)
    n = n_of(dur)
    out = np.zeros(n)
    imp = np.zeros(n)
    imp[0] = 1.0
    for f, tau, a in zip(freqs, taus, amps):
        if tau <= 0:
            raise ValueError("taus должны быть > 0")
        ph = r.random() * 2 * np.pi  # фаза берётся всегда: поток rng не зависит от пропусков мод
        if not 0 < f < SR * 0.45:
            continue
        m = min(n, int(12 * tau * SR) + 1)
        # затухающий синус r^k*sin(wk+ph) = импульсная характеристика двухполюсного резонатора
        # (в ~2 раза быстрее, чем exp*sin; совпадает с ним до ~1e-12)
        rr, w = np.exp(-1.0 / (tau * SR)), 2 * np.pi * f / SR
        out[:m] += a * lfilter([np.sin(ph), rr * np.sin(w - ph)], [1.0, -2 * rr * np.cos(w), rr * rr], imp[:m])
    return out


def impulses(dur: float, rate: CurveLike, rng: Seed = None, jitter: float = 0.0,
             amp_var: float = 0.0) -> Signal:
    """Поезд единичных импульсов с переменной частотой (rate - число/кривая в Гц).

    Основа для трения (stick-slip: верёвка, трос): импульсы потом пропускаются через резонансные фильтры.
    jitter - дрожание позиций в долях периода (0..1), amp_var - разброс громкости (0..1).
    Совпавшие после дрожания импульсы складываются.
    """
    r = _rng(rng)
    n = n_of(dur)
    rc = np.maximum(curve(rate, n), 0.0)
    ph = np.cumsum(rc) / SR + r.random()
    k = np.floor(ph).astype(np.int64)
    hits = np.nonzero(np.diff(k, prepend=k[0]) > 0)[0]
    out = np.zeros(n)
    if len(hits) == 0:
        return out
    if jitter > 0:
        period = SR / np.maximum(rc[hits], 1.0)
        hits = hits + (r.uniform(-1, 1, len(hits)) * jitter * period * 0.5).astype(np.int64)
        hits = np.clip(hits, 0, n - 1)
    amps = 1.0 - amp_var * r.random(len(hits))
    np.add.at(out, hits, amps)  # add.at корректно суммирует повторяющиеся индексы
    return out
