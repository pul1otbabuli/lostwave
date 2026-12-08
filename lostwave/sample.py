"""Работа с реальными записями: загрузка WAV, подмешивание под синтез, гранулярные варианты, реальные IR.

Синтез хорош для движения и вариативности, запись - для «правды» материала. Типичный рецепт:
синтетическое тело + тихий слой CC0-записи + реверб реальной IR помещения.

    import lostwave as lw
    rec = lw.sample.load("my_door.wav")
    x = lw.sample.underlay(lw.make("creak", seed=3, room=0), rec, gain_db=-9)
    vs = lw.sample.variants(rec, n=8, dur=1.5)          # 8 гранулярных пересборок записи
    wet = lw.sample.convolve(x, lw.sample.load_ir("church_ir.wav"), mix=0.3)

Модуль ничего не скачивает: пути к файлам даёте вы.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from numpy.typing import ArrayLike

from . import fx
from .core import SR, Canvas, Seed, Signal, check_positive, fade, n_of, normalize, pan, rng_from, to_mono, to_stereo
from .io import PathLike, read_wav


def load(path: PathLike, mono: bool = False) -> Signal:
    """Загрузить WAV (любая частота -> 48 кГц, float64 -1..1). mono=True сводит каналы в один."""
    x, _ = read_wav(path)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    return to_mono(x) if mono else x


def load_ir(path: PathLike, trim_db: float = -60.0) -> Signal:
    """Загрузить импульсную характеристику: убрать DC, тишину в начале (до первого сэмпла громче
    trim_db от пика) и тихий хвост; нормировать по энергии. Для ``convolve`` и ``fx.reverb(ir=...)``."""
    ir = fx.dc_block(load(path), 5.0)
    if len(ir) == 0:
        raise ValueError(f"пустая IR: {path}")
    m = np.abs(ir) if ir.ndim == 1 else np.abs(ir).max(axis=1)
    thr = float(m.max()) * 10 ** (trim_db / 20)
    idx = np.nonzero(m > thr)[0]
    if len(idx):
        ir = ir[idx[0]: idx[-1] + 1]
    ir = fade(ir, 0.0, min(0.05, len(ir) / SR / 4))
    return ir / np.sqrt(np.sum(ir ** 2) + 1e-12)


def convolve(x: ArrayLike, ir: ArrayLike, mix: float = 0.3) -> Signal:
    """Реверб свёрткой с реальной IR (моно или стерео). mix 0..1 - доля «мокрого». Результат стерео."""
    return fx.reverb(x, mix=mix, ir=ir, stereo=True)


def _fit(rec: Signal, n: int, mode: str) -> Signal:
    """Подогнать запись под длину n: trim - обрезать (с фейдом), loop - повторять с кроссфейдом."""
    if mode == "none" or len(rec) == n:
        return rec
    if mode == "trim" or len(rec) > n:
        return fade(rec[:n], 0.0, min(0.05, n / SR / 4)) if len(rec) > n else rec
    if mode == "loop":
        xf = min(n_of(0.05), len(rec) // 4)
        c = Canvas(n / SR, stereo=rec.ndim == 2)
        piece = fade(rec, xf / SR, xf / SR)
        step = len(rec) - xf
        for s in range(0, n, max(step, 1)):
            c.add(piece, s / SR)
        return c.result()[:n]
    raise ValueError("fit: trim | loop | none")


def underlay(synth: ArrayLike, rec: ArrayLike, gain_db: float = -6.0, at: float = 0.0, fit: str = "trim",
             match_rms: bool = True, highpass: Optional[float] = None, lowpass: Optional[float] = None) -> Signal:
    """Подмешать запись rec слоем под синтез synth.

    gain_db - громкость записи: относительно RMS синтеза (match_rms=True) или абсолютная.
    at - сдвиг записи (с). fit: trim (обрезать по длине синтеза) | loop (зациклить) | none (как есть).
    highpass/lowpass (Гц) - вырезать из записи то, что спорит с синтезом. Нормализация не делается.
    """
    s = np.asarray(synth, dtype=np.float64)
    r = np.asarray(rec, dtype=np.float64)
    if highpass:
        r = fx.filt(r, "highpass", highpass)
    if lowpass:
        r = fx.filt(r, "lowpass", lowpass)
    r = _fit(r, max(len(s) - int(round(at * SR)), 1), fit)
    g = 10 ** (gain_db / 20)
    if match_rms:
        rs = float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0
        ss = float(np.sqrt(np.mean(s ** 2))) if s.size else 0.0
        g *= ss / rs if rs > 1e-9 else 0.0
    c = Canvas(len(s) / SR, stereo=s.ndim == 2 or r.ndim == 2)
    c.add(s, 0.0)
    c.add(r, at, g)
    return c.result()


def granular(rec: ArrayLike, dur: float = 2.0, seed: Seed = 0, grain: float = 0.08, grain_var: float = 0.5,
             density: float = 40.0, pos: float = 0.5, pos_spread: float = 0.3, pitch_spread: float = 2.0,
             width: float = 0.6) -> Signal:
    """Гранулярная пересборка записи: облако коротких «зёрен» из случайных мест записи.

    grain - средняя длина зерна (с), grain_var 0..1 - разброс длины (в октавах);
    density - зёрен в секунду; pos 0..1 - откуда брать (доля длины записи), pos_spread 0..1 - разброс;
    pitch_spread - разброс высоты зерна, полутоны (±); width 0..1 - стерео-разброс.
    Результат стерео длиной dur, нормирован к -3 dBFS.
    """
    check_positive(dur)
    check_positive(grain, "grain")
    src = to_mono(rec)
    if len(src) < 16:
        raise ValueError("запись слишком короткая для гранулярного синтеза")
    rng = rng_from(seed)
    c = Canvas(dur, stereo=True)
    count = max(1, int(round(density * dur)))
    for _ in range(count):
        g = grain * 2 ** (rng.uniform(-1, 1) * grain_var)
        ratio = 2 ** (rng.uniform(-1, 1) * pitch_spread / 12)
        n_out = max(8, n_of(g))
        n_src = min(len(src), max(8, int(n_out * ratio)))
        center = (pos + rng.uniform(-1, 1) * pos_spread) * len(src)
        start = int(np.clip(center - n_src / 2, 0, len(src) - n_src))
        seg = src[start: start + n_src]
        # ровно n_out сэмплов (fx.speed округляет длину и может дать на 1 меньше окна)
        piece = np.interp(np.linspace(0, len(seg) - 1, n_out), np.arange(len(seg)), seg) * np.hanning(n_out)
        at = rng.uniform(0, max(dur - n_out / SR, 0.0))
        c.add(pan(piece, rng.uniform(-1, 1) * width), at, rng.uniform(0.5, 1.0))
    x = fade(c.result()[: n_of(dur)], 0.01, 0.05)
    return normalize(to_stereo(x), -3)


def variants(rec: ArrayLike, n: int = 6, seed0: int = 1, **kw) -> List[Signal]:
    """n гранулярных вариантов одной записи (seed0, seed0+1, ...). kw - параметры ``granular``."""
    return [granular(rec, seed=seed0 + i, **kw) for i in range(int(n))]
