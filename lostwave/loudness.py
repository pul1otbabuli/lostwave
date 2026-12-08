"""Громкость по ITU-R BS.1770-4 (LUFS), true peak и лимитер - на numpy/scipy, без зависимостей.

    lw.loudness.lufs(x)                       # интегральная громкость, LUFS
    lw.loudness.true_peak_db(x)               # истинный пик (4x передискретизация), dBTP
    y = lw.loudness.normalize(x, -16)         # к цели -16 LUFS + лимитер true peak -1 dBTP

Цели по умолчанию: SFX_LUFS = -16 (одиночные звуки), MUSIC_LUFS = -18 (музыка).
Потолок true peak важнее цели: щелчки и короткие транзиенты лимитер не сплющивает ради LUFS. Большинство
пресетов попадает в -16 точно, а редкие щелчки остаются тише: footstep ~-17, vinyl_crackle ~-20,
relay ~-23, geiger ~-25 LUFS (иначе пришлось бы раздавить сами щелчки).
Лимитер возвращает огибающую усиления; её можно применить к стемам (``gain_env``), тогда сумма
стемов по-прежнему ровно равна миксу.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import lfilter, resample_poly

from .core import SR, Signal

SFX_LUFS = -16.0
MUSIC_LUFS = -18.0
TP_CEIL = -1.0

# K-взвешивание для 48 кГц (BS.1770-4, табл. 1 и 2): полка «голова» + RLB-фильтр высоких частот
_K1_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
_K1_A = np.array([1.0, -1.69065929318241, 0.73248077421585])
_K2_B = np.array([1.0, -2.0, 1.0])
_K2_A = np.array([1.0, -1.99004745483398, 0.99007225036621])


def _channels(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("сигнал: (n,) или (n, каналы)")
    return a


def k_weight(x: ArrayLike) -> np.ndarray:
    """K-взвешенный сигнал (n, каналы) для частоты 48 кГц."""
    a = _channels(x)
    return lfilter(_K2_B, _K2_A, lfilter(_K1_B, _K1_A, a, axis=0), axis=0)


def _block_power(y: np.ndarray, block: float = 0.4, overlap: float = 0.75) -> np.ndarray:
    """Средний квадрат по блокам 400 мс с перекрытием 75 %, сумма по каналам (веса L/R = 1)."""
    n = len(y)
    m = int(round(block * SR))
    if n < m:  # короче одного блока: один блок по всей длине
        return np.array([np.mean(y ** 2, axis=0).sum()]) if n else np.array([0.0])
    hop = int(round(m * (1 - overlap)))
    c = np.cumsum(np.concatenate([np.zeros((1, y.shape[1])), y ** 2]), axis=0)
    starts = np.arange(0, n - m + 1, hop)
    return ((c[starts + m] - c[starts]) / m).sum(axis=1)


def lufs(x: ArrayLike) -> float:
    """Интегральная громкость по BS.1770-4 (LUFS): K-взвешивание, блоки 400 мс, гейты -70 LUFS и -10 LU.
    Для тишины возвращает -inf. Звук короче 400 мс меряется одним блоком по всей длине."""
    z = _block_power(k_weight(x))
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(z)
    g = z[lj > -70.0]
    if len(g) == 0:
        return float("-inf")
    rel = -0.691 + 10 * np.log10(np.mean(g)) - 10.0
    g2 = z[(lj > -70.0) & (lj > rel)]
    return float(-0.691 + 10 * np.log10(np.mean(g2)))


def _tp_envelope(x: ArrayLike, os: int = 4) -> np.ndarray:
    """Истинный пик на каждый сэмпл: максимум |x| после 4x передискретизации, по всем каналам."""
    a = _channels(x)
    up = np.abs(resample_poly(a, os, 1, axis=0))
    n = len(a)
    up = up[: n * os].reshape(n, os, -1)
    return up.max(axis=(1, 2))


def true_peak_db(x: ArrayLike) -> float:
    """Истинный пик (dBTP) с 4x передискретизацией."""
    p = float(np.max(_tp_envelope(x))) if np.size(x) else 0.0
    return 20 * np.log10(p) if p > 0 else float("-inf")


def limiter_gain(x: ArrayLike, ceil_db: float = TP_CEIL, lookahead: float = 0.005, release: float = 0.05,
                 loop: bool = False) -> np.ndarray:
    """Огибающая усиления (n,) лимитера true peak: после умножения пик не выше ceil_db.

    Опережение lookahead: усиление начинает падать заранее; отпускание за ~release секунд.
    loop=True - огибающая циклическая (для бесшовных петель). Огибающую можно применить к стемам.
    """
    env = _tp_envelope(x)
    ceil = 10 ** (ceil_db / 20)
    req = np.minimum(1.0, ceil / np.maximum(env, 1e-12))
    if np.all(req >= 1.0):
        return np.ones(len(req))
    mode = "wrap" if loop else "nearest"
    w = max(int(lookahead * SR), 1)
    r = max(int(release * SR), w)
    # минимум по окну (удержание) и сглаживание скользящим средним той же длины: g <= req везде
    g = minimum_filter1d(req, size=2 * w + 1, mode=mode)
    g = minimum_filter1d(g, size=r, mode=mode)
    g = uniform_filter1d(g, size=r, mode=mode)
    g = np.minimum(g, minimum_filter1d(req, size=2 * w + 1, mode=mode))
    return g


def normalize(x: ArrayLike, target: float = SFX_LUFS, ceil_db: float = TP_CEIL,
              loop: bool = False) -> Signal:
    """Привести к целевой громкости target (LUFS) и ограничить true peak уровнем ceil_db (dBTP)."""
    y, _ = normalize_gain(x, target, ceil_db, loop)
    return y


def normalize_gain(x: ArrayLike, target: float = SFX_LUFS, ceil_db: float = TP_CEIL,
                   loop: bool = False) -> Tuple[Signal, np.ndarray]:
    """Как normalize, но возвращает и огибающую усиления (n,) - чтобы применить её же к стемам."""
    a = np.asarray(x, dtype=np.float64)
    cur = lufs(a)
    if not np.isfinite(cur):
        return a.copy(), np.ones(len(a))
    g0 = 10 ** ((target - cur) / 20)
    g = g0 * limiter_gain(a * g0, ceil_db, loop=loop)
    y = a * (g if a.ndim == 1 else g[:, None])
    return y, g
