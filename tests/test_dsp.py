"""osc / env / fx: формы, граничные случаи, отсутствие NaN, устойчивость фильтров."""
import warnings

import numpy as np
import pytest
from scipy.io import wavfile  # noqa: F401  (проверка, что scipy.io доступен)

from lostwave import env, fx, osc
from lostwave.core import SR, n_of


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.parametrize("fn", [osc.sine, osc.saw, osc.tri])
def test_oscillators_bounded(fn):
    x = fn(np.linspace(30, 15000, n_of(0.5)), 0.5, rng=1)
    assert np.all(np.isfinite(x)) and np.abs(x).max() <= 1.2


def test_square_pwm_and_fm_additive():
    assert np.abs(osc.square(220, 0.2, pw=np.linspace(0.1, 0.9, 10), rng=1)).max() <= 1.3
    assert np.all(np.isfinite(osc.fm(220, 1.5, np.linspace(0, 5, 100), 0.3, rng=1)))
    assert np.all(osc.additive([], [], 0.1) == 0)


@pytest.mark.parametrize("color", ["white", "pink", "brown"])
def test_noise_colors_no_dc(color):
    x = osc.noise(2.0, color, rng=3)
    assert np.isclose(np.abs(x).max(), 1.0)
    assert abs(x.mean()) < 0.02 * np.sqrt(np.mean(x ** 2)) + 1e-3


def test_noise_bad_color():
    with pytest.raises(ValueError):
        osc.noise(0.1, "blue")


def test_modal_matches_reference_and_validates():
    t = np.arange(n_of(0.5)) / SR
    x = osc.modal([440.0], [0.1], [1.0], 0.5, rng=np.random.default_rng(0))
    ph = np.random.default_rng(0).random() * 2 * np.pi
    ref = np.exp(-t / 0.1) * np.sin(2 * np.pi * 440 * t + ph)
    assert np.abs(x - ref).max() < 1e-8
    assert np.all(osc.modal([30000.0], [0.1], [1.0], 0.1) == 0)  # выше Найквиста - пропуск
    with pytest.raises(ValueError):
        osc.modal([100.0], [0.0], [1.0], 0.1)


def test_impulses_sum_duplicates():
    x = osc.impulses(1.0, 200, rng=1, jitter=1.0, amp_var=0.5)
    assert np.all(np.isfinite(x)) and x.sum() > 100
    assert np.all(osc.impulses(0.5, 0.0, rng=1) == 0)


def test_adsr_short_note_ends_at_zero():
    for dur in (0.01, 0.05, 1.0):
        e = env.adsr(dur, a=0.2, d=0.3, r=0.5)
        assert e[0] == 0 and e[-1] < 1e-6 and e.max() <= 1.0 + 1e-9


def test_points_edge_cases():
    assert np.allclose(env.points([(0.3, 5.0)], 0.5), 5.0)
    p = env.points([(0, 0), (0.1, 1)], 0.2)
    assert p[0] == 0 and p[-1] == 1
    with pytest.raises(ValueError):
        env.points([], 0.1)


@pytest.mark.parametrize("shape", ["sine", "tri", "saw", "square"])
def test_lfo_shapes(shape):
    x = env.lfo(0.5, np.linspace(1, 10, 50), shape)
    assert len(x) == n_of(0.5) and np.abs(x).max() <= 1.0 + 1e-9
    with pytest.raises(ValueError):
        env.lfo(0.1, 1, "noise")


def test_drift_and_bursts():
    d = env.drift(3.0, 2.0, rng=4)
    assert np.abs(d).max() <= 1.0
    w = env.window_bursts(1.0, [0.2, 0.25, 2.0], [0.2, 0.2, 0.1], [1.0, 0.5, 1.0])
    assert w.max() <= 1.0 and w[-1] == 0


@pytest.mark.parametrize("kind", fx.FILTER_KINDS)
@pytest.mark.parametrize("stereo", [False, True])
def test_filters_static_and_swept_finite(kind, stereo):
    x = osc.noise(0.5, "white", rng=1)
    if stereo:
        x = np.stack([x, -x], axis=1)
    for f in (1000.0, np.linspace(50, 20000, 100)):
        y = fx.filt(x, kind, f, q=np.linspace(0.3, 8, 10) if np.ndim(f) else 2.0, gain_db=6, order=2)
        assert y.shape == x.shape and np.all(np.isfinite(y))


def test_filter_unknown_and_empty():
    with pytest.raises(ValueError):
        fx.filt(np.ones(10), "comb", 100)
    assert len(fx.filt(np.array([]), "lowpass", np.array([100, 200]))) == 0


@pytest.mark.parametrize("kind,limit", [("lowpass", 15.0), ("bandpass", 1.0)])
def test_fast_sweep_is_stable(kind, limit):
    """Быстрые свипы и мгновенные скачки частоты с высоким Q не раскачивают биквад."""
    x = np.random.default_rng(0).standard_normal(SR) * 0.3
    t = np.arange(SR) / SR
    lfo_f = 100 * 120 ** (0.5 + 0.5 * np.sin(2 * np.pi * 40 * t))
    steps = np.where((t * 20).astype(int) % 2, 9000.0, 200.0)
    for f in (lfo_f, steps):
        y = fx.filt(x, kind, f, q=40)
        assert np.all(np.isfinite(y)) and np.abs(y).max() < limit


def test_dc_block_removes_offset():
    x = np.ones(SR) * 0.5 + osc.sine(440, 1.0, rng=1) * 0.1
    y = fx.dc_block(x)
    assert abs(y[SR // 2:].mean()) < 1e-3


def test_effects_finite_and_shapes():
    x = osc.saw(110, 0.3, rng=1) * 0.5
    st = np.stack([x, x], axis=1)
    for y in (fx.sat(x, 3, asym=0.3), fx.bitcrush(x, 6, 3), fx.ringmod(st, np.linspace(50, 500, 10)),
              fx.tremolo(x, 5), fx.limit(x * 10, -1), fx.speed(st, 1.5), fx.autopan(x)):
        assert np.all(np.isfinite(y))
    assert np.abs(fx.limit(x * 10, -1)).max() <= 10 ** (-1 / 20) + 1e-12
    with pytest.raises(ValueError):
        fx.speed(x, 0)


def test_delay_validation_and_length():
    x = osc.noise(0.2, rng=1)
    y = fx.delay(x, 0.1, 0.5)
    assert len(y) > len(x) and np.all(np.isfinite(y))
    with pytest.raises(ValueError):
        fx.delay(x, 0.1, 1.0)


def test_reverb_synthetic_and_custom_ir():
    x = np.zeros(SR // 4)
    x[0] = 1.0
    y = fx.reverb(x, rt60=1.0, mix=1.0, seed=3)
    assert y.shape[1] == 2 and np.all(np.isfinite(y))
    ir = np.exp(-np.arange(4800) / 800.0) * np.random.default_rng(0).standard_normal(4800)
    z = fx.reverb(x, mix=0.5, ir=ir, stereo=False)
    assert z.ndim == 1 and len(z) == len(x) + len(ir) - 1
    with pytest.raises(ValueError):
        fx.make_ir(rt60=0)
    ir2 = fx.make_ir(1.0, seed=1)
    assert abs(ir2[0][-1]) < 1e-6  # хвост IR сведён в ноль
