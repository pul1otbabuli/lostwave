"""Базовые утилиты: частота дискретизации, кривые, микс, холст для раскладки звуков во времени.

Соглашения:
  * моно-сигнал  -> np.ndarray формы (n,)
  * стерео       -> np.ndarray формы (n, 2)
  * все времена в секундах, все частоты в Гц
  * внутренняя частота дискретизации всегда ``SR = 48000`` Гц (синтез ведётся только на ней;
    другую частоту можно получить при записи: ``write_wav(..., sr=44100)`` сделает ресемплинг)
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

SR: int = 48000
"""Частота дискретизации синтеза, Гц. Зафиксирована: 48 кГц - стандарт для игр (UE5 нативно)."""

Signal = NDArray[np.float64]
"""Сигнал: моно (n,) или стерео (n, 2), float64, рабочий диапазон -1..1."""

CurveLike = Union[float, ArrayLike]
"""Число (постоянное значение) или массив (кривая во времени, будет растянута на длину сигнала)."""

Seed = Union[int, np.integer, None, np.random.Generator]
"""seed: целое (воспроизводимо), Generator (продолжить общий поток) или None (каждый раз новый звук)."""


def rng_from(seed: Seed) -> np.random.Generator:
    """Получить генератор случайных чисел.

    Целое число -> всегда одна и та же последовательность (один seed = один и тот же звук).
    Generator -> возвращается как есть. None -> случайная энтропия ОС (результат не воспроизводим).
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def n_of(dur: float) -> int:
    """Длительность (с) -> число сэмплов при SR. Никогда не меньше 1."""
    return max(1, int(round(dur * SR)))


def t_axis(n: int) -> Signal:
    """Ось времени в секундах: [0, 1/SR, 2/SR, ...] длиной n."""
    return np.arange(n) / SR


def check_positive(value: float, name: str = "dur") -> float:
    """Проверить, что параметр - конечное число > 0, иначе ValueError с понятным текстом."""
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name} должен быть > 0, получено {value!r}")
    return v


def db_to_lin(db: float) -> float:
    """Децибелы -> линейный множитель (амплитуда)."""
    return float(10.0 ** (db / 20.0))


def peak_db(x: ArrayLike) -> float:
    """Пиковый уровень, dBFS (1.0 = 0 dBFS). Для пустого сигнала -240."""
    a = np.asarray(x, dtype=np.float64)
    p = float(np.max(np.abs(a))) if a.size else 0.0
    return float(20 * np.log10(max(p, 1e-12)))


def rms_db(x: ArrayLike) -> float:
    """Среднеквадратичный уровень, dBFS (по всем каналам). Для пустого сигнала -240."""
    a = np.asarray(x, dtype=np.float64)
    r = float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0
    return float(20 * np.log10(max(r, 1e-12)))


def curve(v: CurveLike, n: int) -> Signal:
    """Число или массив -> массив длины n (линейная передискретизация, если длина другая)."""
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("кривая должна быть числом или непустым одномерным массивом")
    if len(a) == n:
        return a
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)


def to_stereo(x: ArrayLike) -> Signal:
    """Моно (n,) -> стерео (n, 2) копированием; стерео возвращается как есть."""
    a = np.asarray(x, dtype=np.float64)
    return a if a.ndim == 2 else np.stack([a, a], axis=1)


def to_mono(x: ArrayLike) -> Signal:
    """Стерео (n, 2) -> моно (n,) средним каналов; моно возвращается как есть."""
    a = np.asarray(x, dtype=np.float64)
    return a if a.ndim == 1 else a.mean(axis=1)


def pan(x: ArrayLike, p: CurveLike) -> Signal:
    """Панорама с постоянной мощностью. p: -1 (лево) .. +1 (право), число или кривая.

    Стерео-вход сначала сводится в моно. Результат всегда стерео (n, 2).
    """
    m = to_mono(x)
    if np.ndim(p) == 0:  # постоянная панорама: два множителя вместо cos/sin по всему буферу
        ang = (min(max(float(p), -1.0), 1.0) + 1.0) * np.pi / 4.0
        out = np.empty((len(m), 2))
        np.multiply(m, np.cos(ang), out=out[:, 0])
        np.multiply(m, np.sin(ang), out=out[:, 1])
        return out
    ang = (np.clip(curve(p, len(m)), -1.0, 1.0) + 1.0) * np.pi / 4.0
    return np.stack([m * np.cos(ang), m * np.sin(ang)], axis=1)


def mix(*layers: ArrayLike, gains: Optional[Sequence[float]] = None) -> Signal:
    """Сложить слои разной длины (моно и стерео вперемешку) с выравниванием по началу.

    Короткие слои дополняются тишиной до самого длинного. Если хоть один слой стерео,
    результат стерео. Скаляры (например, ``0.0`` от пустого цикла) считаются тишиной.
    gains - громкость каждого слоя (по умолчанию 1.0).
    """
    if gains is not None and len(gains) != len(layers):
        raise ValueError(f"gains: ожидалось {len(layers)} значений, получено {len(gains)}")
    arrs, gs = [], []
    for i, layer in enumerate(layers):
        a = np.asarray(layer, dtype=np.float64)
        if a.ndim == 0:
            continue
        if a.ndim > 2:
            raise ValueError("слой должен быть моно (n,) или стерео (n, 2)")
        arrs.append(a)
        gs.append(1.0 if gains is None else float(gains[i]))
    if not arrs:
        raise ValueError("mix: нет ни одного слоя-массива")
    n = max(len(a) for a in arrs)
    st = any(a.ndim == 2 for a in arrs)
    out = np.zeros((n, 2) if st else n)
    for a, g in zip(arrs, gs):
        if st:
            a = to_stereo(a)
        out[: len(a)] += a * g
    return out


class Canvas:
    """Холст: раскладывает короткие звуки по времени (удары сердца, шаги, капли...).

    Буфер растёт сам, если звук выходит за конец. Если добавить стерео-звук на моно-холст,
    холст станет стерео.
    """

    def __init__(self, dur: float = 0.0, stereo: bool = False) -> None:
        if not np.isfinite(dur) or dur < 0:
            raise ValueError(f"dur холста должен быть >= 0, получено {dur!r}")
        self.stereo = stereo
        n = n_of(dur) if dur > 0 else 1
        self.buf: Signal = np.zeros((n, 2)) if stereo else np.zeros(n)

    def add(self, src: ArrayLike, at: float = 0.0, gain: float = 1.0) -> Canvas:
        """Прибавить звук src начиная с момента at (с). Отрицательное at обрезает начало src."""
        a = np.asarray(src, dtype=np.float64)
        if a.ndim not in (1, 2):
            raise ValueError("src должен быть моно (n,) или стерео (n, 2)")
        if a.ndim == 2 and not self.stereo:
            self.buf = to_stereo(self.buf)
            self.stereo = True
        if self.stereo and a.ndim == 1:
            a = to_stereo(a)
        off = int(round(at * SR))
        if off < 0:
            a = a[-off:]
            off = 0
        if len(a) == 0:
            return self
        end = off + len(a)
        if end > len(self.buf):
            new = np.zeros((end,) + self.buf.shape[1:])
            new[: len(self.buf)] = self.buf
            self.buf = new
        self.buf[off:end] += a * gain
        return self

    def result(self) -> Signal:
        """Готовый буфер (без копирования)."""
        return self.buf


def normalize(x: ArrayLike, peak_db_target: float = -1.0) -> Signal:
    """Привести пик к peak_db_target dBFS. Тишина возвращается без изменений (копией)."""
    a = np.array(x, dtype=np.float64)
    p = float(np.max(np.abs(a))) if a.size else 0.0
    if p < 1e-9:
        return a
    return a * (db_to_lin(peak_db_target) / p)


def fade(x: ArrayLike, fin: float = 0.003, fout: float = 0.01) -> Signal:
    """Фейды sin²/cos² на входе и выходе (fin, fout в секундах), чтобы не было щелчков.

    Начинается и заканчивается ровно нулём. fin=0 или fout=0 - без соответствующего фейда.
    """
    a = np.array(x, dtype=np.float64)
    n = len(a)
    k_in = min(n_of(fin), n) if fin > 0 else 0
    k_out = min(n_of(fout), n) if fout > 0 else 0
    if k_in > 1:
        w = np.sin(np.linspace(0, np.pi / 2, k_in)) ** 2
        a[:k_in] *= w if a.ndim == 1 else w[:, None]
    if k_out > 1:
        w = np.cos(np.linspace(0, np.pi / 2, k_out)) ** 2
        a[-k_out:] *= w if a.ndim == 1 else w[:, None]
    return a


def trim_tail(x: ArrayLike, threshold_db: float = -70.0, keep: float = 0.05) -> Signal:
    """Обрезать тихий хвост: всё после последнего сэмпла громче threshold_db (от пика) + keep секунд.

    После обрезки обязательно делайте ``fade``: срез приходится на тихий, но не нулевой участок.
    """
    a = np.asarray(x, dtype=np.float64)
    if len(a) == 0:
        return a
    m = np.max(np.abs(a), axis=1) if a.ndim == 2 else np.abs(a)
    thr = db_to_lin(threshold_db) * max(float(m.max()), 1e-9)
    idx = np.nonzero(m > thr)[0]
    if len(idx) == 0:
        return a
    end = min(len(a), idx[-1] + n_of(keep))
    return a[:end]


def periodic(fn, x: ArrayLike, *args, **kwargs) -> Signal:
    """Применить обработку с памятью (IIR-фильтр и т.п.) к ПЕТЛЕ без переходного процесса на шве.

    Сигнал прогоняется дважды подряд, возвращается второй проход: к его началу состояние
    фильтра уже такое, каким оно было бы при бесконечном повторе петли.
    fn(сигнал, *args, **kwargs) должна возвращать массив не короче входа.
    """
    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    y = fn(np.concatenate([a, a], axis=0), *args, **kwargs)
    return np.asarray(y[n: 2 * n], dtype=np.float64)


def _best_loop_shift(x: Signal, base_len: int, k: int, max_shift: int) -> int:
    """Подобрать сдвиг конца петли (0..max_shift сэмплов), при котором хвост и начало максимально
    похожи по фазе (максимум нормированной корреляции окон кроссфейда)."""
    if max_shift <= 0:
        return 0
    m = to_mono(x)
    head = m[:k] * np.hanning(k)
    best, best_s = -np.inf, 0
    # грубый шаг ~0.5 мс, затем уточнение по сэмплам
    coarse = max(1, SR // 2000)
    for lo, hi, step in ((0, max_shift, coarse), (None, None, 1)):
        if lo is None:
            lo, hi = max(0, best_s - coarse), min(max_shift, best_s + coarse)
        for s in range(lo, hi + 1, step):
            seg = m[base_len + s: base_len + s + k]
            if len(seg) < k:
                break
            seg = seg * np.hanning(k)
            c = float(np.dot(head, seg)) / (np.linalg.norm(head) * np.linalg.norm(seg) + 1e-12)
            if c > best:
                best, best_s = c, s
    return best_s


def loopable(x: ArrayLike, xfade: float = 1.5, search: float = 0.0) -> Signal:
    """Бесшовная петля: хвост длиной xfade подмешивается в начало кроссфейдом.

    Шов (переход с последнего сэмпла на первый) математически непрерывен. Кроссфейд
    компенсирует корреляцию хвоста и начала: для шумовых звуков это равномощный кроссфейд,
    а для тональных - без провала громкости в середине.

    search > 0 (с) - разрешить укоротить исходник ещё на 0..search секунд, подбирая точку,
    где низкие тона хвоста и начала совпадают по фазе (иначе в кроссфейде они гасят друг
    друга). Для дронов достаточно ~1 периода самого низкого тона (0.03-0.05 с).

    Длина результата = len(x) - xfade - (0..search).
    """
    a = np.asarray(x, dtype=np.float64)
    k = n_of(xfade)
    max_shift = int(round(max(search, 0.0) * SR))
    base_len = len(a) - k - max_shift
    if base_len <= k:
        raise ValueError("слишком короткий звук для такого кроссфейда")
    shift = _best_loop_shift(a, base_len, k, max_shift)
    L = base_len + shift
    head, tail = a[:k], a[L: L + k]
    # нормированная корреляция окон -> компенсация мощности кроссфейда
    hm, tm = to_mono(head), to_mono(tail)
    rho = float(np.dot(hm, tm)) / (np.linalg.norm(hm) * np.linalg.norm(tm) + 1e-12)
    rho = float(np.clip(rho, -0.5, 1.0))
    th = np.linspace(0, np.pi / 2, k)
    w_in, w_out = np.sin(th), np.cos(th)
    g = 1.0 / np.sqrt(1.0 + rho * np.sin(2 * th))
    w_in, w_out = w_in * g, w_out * g
    if a.ndim == 2:
        w_in, w_out = w_in[:, None], w_out[:, None]
    out = a[:L].copy()
    out[:k] = head * w_in + tail * w_out
    return out
