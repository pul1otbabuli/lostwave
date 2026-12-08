"""Чтение и запись WAV (16 / 24 бит PCM, 32 бит float) без лишних зависимостей."""
from __future__ import annotations

import struct
from fractions import Fraction
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy.io import wavfile
from scipy.signal import resample_poly

from .core import SR, Signal

PathLike = Union[str, Path]


def resample(x: ArrayLike, sr_from: int, sr_to: int) -> Signal:
    """Ресемплинг полифазным фильтром (scipy.signal.resample_poly) по оси времени."""
    x = np.asarray(x, dtype=np.float64)
    if sr_from == sr_to or len(x) == 0:
        return x
    fr = Fraction(int(sr_to), int(sr_from)).limit_denominator(10000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=0)


def _riff(path: Path, fmt_tag: int, ch: int, sr: int, bits: int, data: bytes, frames: int) -> None:
    block = ch * bits // 8
    if fmt_tag == 3:  # IEEE float: fmt 18 байт (cbSize=0) + чанк fact
        fmt = struct.pack("<HHIIHHH", fmt_tag, ch, sr, sr * block, block, bits, 0)
        extra = b"fact" + struct.pack("<II", 4, frames)
    else:
        fmt = struct.pack("<HHIIHH", fmt_tag, ch, sr, sr * block, block, bits)
        extra = b""
    pad = b"\x00" if len(data) % 2 else b""  # RIFF: чанки выравниваются до чётной длины
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra
    body += b"data" + struct.pack("<I", len(data)) + data + pad
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)


def write_wav(path: PathLike, x: ArrayLike, bits: int = 24, sr: int = SR, dither: bool = True) -> Path:
    """Записать сигнал в WAV. Возвращает путь (папки создаются).

    x - моно (n,) или многоканальный (n, ch) сигнал с частотой SR (48 кГц); значения за
    пределами -1..1 обрезаются. bits: 16 (с TPDF-дизерингом, если dither=True), 24 или 32 (float).
    sr - частота файла: если она отличается от 48000, сигнал ресемплируется (высота и длительность
    сохраняются).
    """
    path = Path(path)
    if bits not in (16, 24, 32):
        raise ValueError("bits: 16, 24 или 32")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError("сигнал должен быть моно (n,) или (n, каналы)")
    if not np.all(np.isfinite(x)):
        raise ValueError("в сигнале NaN/Inf")
    sr = int(sr)
    if sr != SR:
        x = resample(x, SR, sr)
    x = np.clip(x, -1.0, 1.0)
    ch = 1 if x.ndim == 1 else x.shape[1]
    frames = len(x)
    path.parent.mkdir(parents=True, exist_ok=True)
    if bits == 32:
        _riff(path, 3, ch, sr, 32, np.ascontiguousarray(x, dtype="<f4").tobytes(), frames)
        return path
    if bits == 16:
        if dither:
            rng = np.random.default_rng(1)
            x = x + (rng.random(x.shape) - rng.random(x.shape)) / 32768.0
        raw = np.round(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    else:
        ints = np.ascontiguousarray(np.round(x * 8388607).astype("<i4"))
        raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    _riff(path, 1, ch, sr, bits, raw, frames)
    return path


def read_wav(path: PathLike, to_sr: int = SR) -> Tuple[Signal, int]:
    """Прочитать WAV (8/16/24/32 бит PCM или float) -> (сигнал float64 -1..1, исходная частота).

    Сигнал ресемплируется к to_sr (по умолчанию 48 кГц; None - без ресемплинга).
    Моно -> (n,), многоканальный -> (n, ch).
    """
    sr, data = wavfile.read(str(path))
    if data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif data.dtype == np.int16:
        x = data / 32768.0
    elif data.dtype == np.int32:
        x = data / 2147483648.0  # scipy отдаёт 24 бит выровненными в int32
    else:
        x = data.astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    if to_sr is not None and sr != to_sr:
        x = resample(x, sr, to_sr)
    return x, int(sr)
