import numpy as np
import pytest
from scipy.io import wavfile

import lostwave as lw
from lostwave.core import SR
from lostwave.io import read_wav, write_wav


def _sig(n=4801, ch=1):
    t = np.arange(n) / SR
    x = 0.8 * np.sin(2 * np.pi * 1000 * t)
    return x if ch == 1 else np.stack([x, -0.5 * x], axis=1)


@pytest.mark.parametrize("bits,dtype,tol", [(16, np.int16, 2e-4), (24, np.int32, 1e-6), (32, np.float32, 1e-7)])
@pytest.mark.parametrize("ch", [1, 2])
def test_write_read_roundtrip(tmp_path, bits, dtype, tol, ch):
    x = _sig(ch=ch)
    p = write_wav(tmp_path / f"a_{bits}_{ch}.wav", x, bits=bits)
    sr, raw = wavfile.read(p)
    assert sr == SR and raw.dtype == dtype
    assert (raw.ndim == 1 and ch == 1) or raw.shape[1] == ch
    assert raw.shape[0] == len(x)
    y, sr2 = read_wav(p)
    assert sr2 == SR and y.shape == x.shape
    assert np.abs(y - x).max() < tol
    assert p.stat().st_size % 2 == 0  # RIFF: чётная длина (pad-байт для 24 бит моно)


def test_resample_on_write(tmp_path):
    x = _sig(SR)  # 1 с, 1 кГц
    p = write_wav(tmp_path / "r.wav", x, bits=24, sr=44100)
    sr, raw = wavfile.read(p)
    assert sr == 44100 and abs(len(raw) - 44100) <= 1
    spec = np.abs(np.fft.rfft(raw[1000:-1000].astype(float)))
    f = np.fft.rfftfreq(len(raw) - 2000, 1 / 44100)[np.argmax(spec)]
    assert abs(f - 1000) < 5  # высота сохранилась
    y, orig = read_wav(p)
    assert orig == 44100 and abs(len(y) - SR) <= 2


def test_write_errors(tmp_path):
    with pytest.raises(ValueError):
        write_wav(tmp_path / "x.wav", np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        write_wav(tmp_path / "x.wav", np.zeros(10), bits=8)
    with pytest.raises(ValueError):
        write_wav(tmp_path / "x.wav", np.zeros((2, 2, 2)))


def test_clipping_and_dither_deterministic(tmp_path):
    x = np.linspace(-2, 2, 1000)
    a = write_wav(tmp_path / "a.wav", x, bits=16).read_bytes()
    b = write_wav(tmp_path / "b.wav", x, bits=16).read_bytes()
    assert a == b
    _, raw = wavfile.read(tmp_path / "a.wav")
    assert raw.max() <= 32767 and raw.min() >= -32768


def test_multichannel(tmp_path):
    x = np.zeros((100, 4))
    _, raw = wavfile.read(lw.write_wav(tmp_path / "q.wav", x))
    assert raw.shape == (100, 4)
