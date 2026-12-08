"""Sound - звук как numpy-массив с удобствами: сохранить, проиграть, послушать в Jupyter, смешать.

    x = lw.make("rope", seed=3)          # Sound - это numpy.ndarray, всё, что работало с массивом, работает
    x.save("rope.wav")                   # WAV 24 бит
    x.play()                             # нужен sounddevice: pip install "lostwave[play]"
    x                                    # в Jupyter - встроенный плеер
    y = x + lw.make("drip", seed=1)      # звуки разной длины складываются (короткий дополняется тишиной)
    z = x * 0.5                          # громкость
    x.duration, x.sr, x.channels, x.samples
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .core import SR, Signal, peak_db, to_stereo


class Sound(np.ndarray):
    """Звук: numpy-массив (n,) моно или (n, 2) стерео с частотой ``sr`` (всегда 48000 внутри lostwave).

    Подкласс ``numpy.ndarray``: срезы, арифметика и функции numpy работают как с обычным массивом.
    Отличие одно: ``a + b`` для звуков разной длины или числа каналов не падает, а смешивает их
    (короткий дополняется тишиной, моно поднимается до стерео).
    """

    sr: int = SR

    def __new__(cls, data: Any, sr: int = SR) -> Sound:
        obj = np.asarray(data, dtype=np.float64).view(cls)
        obj.sr = int(sr)
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        self.sr = getattr(obj, "sr", SR)

    def __array_wrap__(self, arr, context=None, return_scalar=False):  # noqa: D105
        if arr.ndim == 0:
            return arr[()]
        return super().__array_wrap__(arr, context, return_scalar) if return_scalar else \
            super().__array_wrap__(arr, context)

    # ---------------------------------------------------------------- свойства
    @property
    def samples(self) -> np.ndarray:
        """Сэмплы как обычный numpy-массив (без копирования)."""
        return self.view(np.ndarray)

    @property
    def duration(self) -> float:
        """Длительность в секундах."""
        return self.shape[0] / self.sr if self.ndim else 0.0

    @property
    def channels(self) -> int:
        """Число каналов: 1 или 2."""
        return 1 if self.ndim == 1 else int(self.shape[1])

    # ---------------------------------------------------------------- смешивание
    def mix(self, *others: Signal, at: float = 0.0) -> Sound:
        """Смешать с другими звуками (каждый кладётся с отступом at секунд от начала)."""
        out = self.samples
        for o in others:
            out = _mix2(out, np.asarray(o), int(round(at * self.sr)))
        return Sound(out, self.sr)

    def __add__(self, other: Any) -> Any:
        if _is_signal(other) and np.shape(other) != self.shape:
            return Sound(_mix2(self.samples, np.asarray(other), 0), self.sr)
        return super().__add__(other)

    def __radd__(self, other: Any) -> Any:
        if _is_signal(other) and np.shape(other) != self.shape:
            return Sound(_mix2(np.asarray(other), self.samples, 0), self.sr)
        return super().__radd__(other)

    # ---------------------------------------------------------------- вывод
    def save(self, path: Any, bits: int = 24, sr: Optional[int] = None) -> Path:
        """Записать WAV (16/24/32 бит). sr - частота файла (ресемплинг из 48000), по умолчанию 48000."""
        from .io import write_wav
        return write_wav(path, self.samples, bits=bits, sr=sr or self.sr)

    def play(self, blocking: bool = True) -> None:
        """Проиграть через звуковую карту (нужен пакет sounddevice: pip install "lostwave[play]")."""
        try:
            import sounddevice as sd
        except ImportError as e:  # pragma: no cover - зависит от окружения
            raise RuntimeError('для play() нужен sounddevice: pip install "lostwave[play]" '
                               '(или сохраните звук: x.save("out.wav"))') from e
        sd.play(np.clip(self.samples, -1, 1).astype(np.float32), self.sr, blocking=blocking)

    def wav_bytes(self) -> bytes:
        """WAV-файл (16 бит PCM) целиком в памяти: для плеера в Jupyter и передачи по сети."""
        import io
        import wave
        x = np.clip(self.samples, -1.0, 1.0)
        pcm = np.round(x * 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(self.channels)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()

    def _repr_html_(self) -> str:
        """Плеер в Jupyter / IPython."""
        b64 = base64.b64encode(self.wav_bytes()).decode("ascii")
        return (f'<div><audio controls preload="metadata" src="data:audio/wav;base64,{b64}"></audio>'
                f'<div style="font:12px sans-serif;opacity:.7">{self._summary()}</div></div>')

    def _summary(self) -> str:
        pk = peak_db(self.samples) if self.size else float("-inf")
        return f"{self.duration:.2f} s, {'mono' if self.channels == 1 else 'stereo'}, {self.sr} Hz, peak {pk:.1f} dBFS"

    def __repr__(self) -> str:
        if self.ndim == 0:
            return repr(float(self))
        return f"Sound({self._summary()})"


def _is_signal(x: Any) -> bool:
    return isinstance(x, np.ndarray) and x.ndim in (1, 2) and x.shape[0] > 1


def _mix2(a: np.ndarray, b: np.ndarray, offset: int) -> np.ndarray:
    """a + b со сдвигом b на offset сэмплов; длина и каналы - по максимуму."""
    if a.ndim != b.ndim or (a.ndim == 2 and a.shape[1] != b.shape[1]):
        a, b = to_stereo(a), to_stereo(b)
    n = max(len(a), offset + len(b))
    out = np.zeros((n,) + a.shape[1:])
    out[: len(a)] += a
    out[offset: offset + len(b)] += b
    return out


def as_sound(x: Any) -> Sound:
    """Обернуть массив в Sound (если это уже Sound - вернуть как есть)."""
    return x if isinstance(x, Sound) else Sound(x)


