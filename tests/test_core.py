import numpy as np
import pytest

import lostwave as lw
from lostwave import core
from lostwave.core import SR, Canvas, curve, fade, loopable, mix, n_of, normalize, periodic, trim_tail

from .conftest import seam_jump, typical_jump


def test_sample_rate_is_fixed_48k():
    assert SR == 48000 == lw.SR


def test_mix_different_lengths_and_channels():
    a = np.ones(10)
    b = np.ones((4, 2)) * 2
    out = mix(a, b)
    assert out.shape == (10, 2)
    assert np.allclose(out[:4], 3) and np.allclose(out[4:], 1)


def test_mix_ignores_scalars_and_checks_gains():
    out = mix(0.0, np.ones(5), gains=[1.0, 0.5])
    assert np.allclose(out, 0.5)
    with pytest.raises(ValueError):
        mix(np.ones(3), gains=[1, 2])
    with pytest.raises(ValueError):
        mix()
    with pytest.raises(ValueError):
        mix(0.0)


def test_canvas_bounds():
    c = Canvas(0.01)
    c.add(np.ones(100), at=-1.0)  # целиком до начала -> ничего
    assert np.all(c.result() == 0)
    c.add(np.ones(100), at=-50 / SR)  # отрицательное at обрезает начало
    assert c.result()[:50].sum() == 50
    n0 = len(c.result())
    c.add(np.ones(10), at=1.0)  # за концом -> буфер растёт
    assert len(c.result()) == n_of(1.0) + 10 > n0
    c.add(np.ones((5, 2)), at=0)  # стерео-звук превращает холст в стерео
    assert c.result().ndim == 2 and c.stereo
    c.add(np.array([]), at=0.5)
    with pytest.raises(ValueError):
        c.add(np.ones((2, 2, 2)))
    with pytest.raises(ValueError):
        Canvas(-1)


def test_fade_edges_are_zero():
    x = fade(np.ones(4800), 0.01, 0.01)
    assert x[0] == 0 and abs(x[-1]) < 1e-12
    st = fade(np.ones((4800, 2)), 0.01, 0.02)
    assert np.all(st[0] == 0)
    assert np.allclose(fade(np.ones(100), 0, 0), 1)
    assert len(fade(np.array([]))) == 0


def test_normalize_and_silence():
    assert np.isclose(np.abs(normalize(np.array([0.1, -0.5]), -6)).max(), 10 ** (-6 / 20))
    z = np.zeros(10)
    out = normalize(z)
    assert np.all(out == 0) and out is not z


def test_trim_tail_edge_cases():
    assert len(trim_tail(np.array([]))) == 0
    assert len(trim_tail(np.zeros(100))) == 100
    x = np.concatenate([np.ones(1000), np.zeros(SR)])
    assert len(trim_tail(x, keep=0.01)) == 1000 - 1 + n_of(0.01)


def test_curve_and_check_positive():
    assert np.allclose(curve(2.0, 5), 2.0)
    assert len(curve([0, 1], 7)) == 7
    with pytest.raises(ValueError):
        curve([], 5)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            core.check_positive(bad)


def test_peak_rms_empty_and_types():
    assert core.peak_db(np.array([])) < -200
    assert isinstance(core.rms_db(np.ones(4)), float)


def test_rng_from():
    g = np.random.default_rng(1)
    assert core.rng_from(g) is g
    assert core.rng_from(5).random() == core.rng_from(5).random()
    assert core.rng_from(None).random() != core.rng_from(None).random()


@pytest.mark.parametrize("stereo", [False, True])
def test_loopable_seam_and_length(stereo):
    rng = np.random.default_rng(0)
    t = np.arange(SR * 6) / SR
    x = np.sin(2 * np.pi * 41.3 * t) + 0.1 * rng.standard_normal(len(t))
    if stereo:
        x = np.stack([x, x * 0.5], axis=1)
    y = loopable(x, 1.0, search=0.05)
    assert n_of(4.95) <= len(y) <= n_of(5.0) + 1
    assert seam_jump(y) <= 3 * typical_jump(y)
    # нет провала громкости в зоне кроссфейда (когерентный низкий тон)
    m = y if y.ndim == 1 else y[:, 0]
    k = SR // 10
    rms = [np.sqrt(np.mean(m[i:i + k] ** 2)) for i in range(0, len(m) - k, k)]
    assert 20 * np.log10(min(rms) / np.median(rms)) > -2.0


def test_loopable_too_short():
    with pytest.raises(ValueError):
        loopable(np.ones(100), 1.0)


def test_periodic_has_no_seam_transient():
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 50 * t)  # ровно 50 периодов
    y = periodic(lw.fx.filt, x, "highpass", 200)
    assert seam_jump(y) <= 2 * typical_jump(y)
