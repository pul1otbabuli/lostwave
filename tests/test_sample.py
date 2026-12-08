import numpy as np
import pytest

import lostwave as lw
from lostwave import sample
from lostwave.core import SR


@pytest.fixture
def rec_path(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(int(1.5 * 44100)) / 44100
    x = 0.5 * np.sin(2 * np.pi * 300 * t) * np.exp(-t) + 0.05 * rng.standard_normal(len(t))
    return lw.write_wav(tmp_path / "rec.wav", x, bits=16, sr=SR)  # тест с другой частотой - ниже


def test_load_resamples(tmp_path):
    from scipy.io import wavfile
    wavfile.write(tmp_path / "r22.wav", 22050, (np.sin(np.arange(22050) / 10) * 10000).astype(np.int16))
    x = sample.load(tmp_path / "r22.wav")
    assert x.ndim == 1 and abs(len(x) - SR) <= 2


def test_underlay(rec_path):
    synth = lw.make("creak", seed=1, room=0)
    rec = sample.load(rec_path)
    out = sample.underlay(synth, rec, gain_db=-6)
    assert len(out) == len(synth) and np.all(np.isfinite(out))
    looped = sample.underlay(np.zeros(SR * 4) + 1e-3, rec, fit="loop", match_rms=False, gain_db=0)
    assert np.abs(looped[-SR // 2:]).max() > 0.01  # запись продолжается и в конце
    with pytest.raises(ValueError):
        sample.underlay(synth, rec, fit="stretch")


def test_granular_variants(rec_path):
    rec = sample.load(rec_path)
    a = sample.granular(rec, dur=1.0, seed=1)
    b = sample.granular(rec, dur=1.0, seed=1)
    c = sample.granular(rec, dur=1.0, seed=2)
    assert a.shape == (SR, 2) and a.tobytes() == b.tobytes()
    assert not np.allclose(a, c)
    assert lw.peak_db(a) <= -2.9
    vs = sample.variants(rec, n=3, dur=0.5)
    assert len(vs) == 3
    with pytest.raises(ValueError):
        sample.granular(np.zeros(4), 1.0)


def test_real_ir(tmp_path):
    rng = np.random.default_rng(1)
    n = SR // 2
    ir = np.concatenate([np.zeros(500), rng.standard_normal(n) * np.exp(-np.arange(n) / 4000)])
    p = lw.write_wav(tmp_path / "ir.wav", np.stack([ir, ir * 0.9], axis=1) * 0.5, bits=24)
    loaded = sample.load_ir(p)
    assert loaded.shape[1] == 2 and np.isclose(np.sum(loaded ** 2), 1.0)
    assert np.abs(loaded[0]).max() > 0  # тишина в начале срезана
    x = lw.make("footstep", seed=1)
    wet = sample.convolve(x, loaded, mix=0.4)
    assert wet.ndim == 2 and len(wet) == len(x) + len(loaded) - 1 and np.all(np.isfinite(wet))
