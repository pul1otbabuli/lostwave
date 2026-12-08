import numpy as np
import pytest

import lostwave as lw
from lostwave import Sound
from lostwave.io import read_wav


def test_make_returns_sound_and_stays_array():
    x = lw.make("drip", seed=1, room=0)
    assert isinstance(x, Sound) and isinstance(x, np.ndarray)
    assert x.sr == lw.SR and x.channels == 1 and x.duration == pytest.approx(len(x) / lw.SR)
    assert type(x.samples) is np.ndarray and np.shares_memory(x.samples, x)
    assert isinstance(float(np.max(np.abs(x))), float) and np.isscalar(x.sum())
    assert lw.make("drip", seed=1, room=0).tobytes() == x.tobytes()      # воспроизводимость не изменилась


def test_add_mixes_different_lengths_and_channels():
    a = Sound(np.ones(100) * 0.1)
    b = Sound(np.ones((50, 2)) * 0.2)
    c = a + b
    assert isinstance(c, Sound) and c.shape == (100, 2)
    assert np.allclose(c[:50], 0.3) and np.allclose(c[50:], 0.1)
    assert np.allclose((b + a)[:50], c[:50])
    d = a + a                                                  # одинаковая форма - обычная арифметика
    assert np.allclose(d, 0.2) and d.shape == (100,)
    assert np.allclose(a * 0.5, 0.05) and isinstance(a * 0.5, Sound)
    m = a.mix(b, at=0.001)
    assert m.shape[0] == max(100, int(round(0.001 * lw.SR)) + 50)


def test_save_and_repr(tmp_path):
    x = lw.make("rope", seed=2, room=0)
    p = x.save(tmp_path / "r.wav", bits=16)
    y, sr = read_wav(p)
    assert sr == lw.SR and np.max(np.abs(y - x)) < 1e-3
    assert "Sound(" in repr(x) and "mono" in repr(x)
    html = x._repr_html_()
    assert html.startswith("<div><audio") and "base64," in html
    wav = x.wav_bytes()
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"


def test_song_render_returns_sounds():
    mix, stems = lw.compose("dark_ambient", seed=1, bars=1).render()
    assert isinstance(mix, Sound) and all(isinstance(s, Sound) for s in stems.values())
    assert np.abs(sum(stems.values()) - mix).max() < 1e-9


def test_play_without_sounddevice_is_clear(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "sounddevice":
            raise ImportError("no sounddevice")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="sounddevice"):
        Sound(np.zeros(10)).play()
