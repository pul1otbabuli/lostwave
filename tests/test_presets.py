
"""Пресеты SFX: уровни, отсутствие щелчков, петли, воспроизводимость, вариативность, ошибки параметров."""
import inspect

import numpy as np
import pytest

import lostwave as lw
from lostwave.core import SR, peak_db, rms_db

from .conftest import edge_level, seam_jump, typical_jump

LOOPS = {"drone", "ambience", "rain", "wind", "fire", "water"}
NAMES = sorted(lw.REGISTRY)
_cache = {}


def render(name, seed=1, **kw):
    key = (name, seed, tuple(sorted(kw.items())))
    if key not in _cache:
        _cache[key] = lw.make(name, seed=seed, **kw)
    return _cache[key]


@pytest.mark.parametrize("name", NAMES)
def test_levels(name):
    x = render(name)
    assert len(x) > 0 and x.ndim in (1, 2)
    assert np.all(np.isfinite(x))
    assert peak_db(x) <= 0.0
    assert rms_db(x) > -50


@pytest.mark.parametrize("name", NAMES)
def test_no_dc_offset(name):
    x = render(name)
    m = x if x.ndim == 1 else x.mean(axis=1)
    if len(m) > SR // 2:
        assert abs(m.mean()) < 0.02 * np.sqrt(np.mean(m ** 2))


@pytest.mark.parametrize("name", sorted(set(NAMES) - LOOPS))
def test_one_shots_start_and_end_silent(name):
    head, tail = edge_level(render(name), ms=0.05)
    assert head < 1e-3 and tail < 1e-3
    _, tail5 = edge_level(render(name), ms=1.0)
    assert tail5 < 0.02  # хвост сведён, а не оборван


@pytest.mark.parametrize("name", sorted(LOOPS))
@pytest.mark.parametrize("seed", [1, 3])
def test_loops_are_seamless(name, seed):
    x = render(name, seed)
    assert seam_jump(x) <= 3 * typical_jump(x)
    assert render(name, seed, dur=6.0).shape[0] >= int(6.0 * SR)


@pytest.mark.parametrize("name", NAMES)
def test_reproducible_bitwise(name):
    a = lw.make(name, seed=7)
    b = lw.make(name, seed=7)
    assert a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("name", NAMES)
def test_variants_differ(name):
    a, b = render(name, 1), render(name, 2)
    if a.shape != b.shape:
        return
    ma = a if a.ndim == 1 else a.mean(axis=1)
    mb = b if b.ndim == 1 else b.mean(axis=1)
    assert np.corrcoef(ma, mb)[0, 1] < 0.9


def test_seed_none_gives_random_variants():
    a, b = lw.make("footstep", seed=None), lw.make("footstep", seed=None)
    assert a.shape != b.shape or not np.array_equal(a, b)


@pytest.mark.parametrize("name", [n for n in NAMES if "dur" in inspect.signature(lw.REGISTRY[n]).parameters])
@pytest.mark.parametrize("dur", [0, -1.0])
def test_bad_duration_raises(name, dur):
    with pytest.raises(ValueError):
        lw.make(name, seed=1, dur=dur)


@pytest.mark.parametrize("name,kw", [("heartbeat", {"bpm": 0}), ("heartbeat", {"bpm": -60}),
                                     ("breath", {"per_min": -5}), ("rope", {"material": "glass"}),
                                     ("footstep", {"surface": "snow"}), ("whisper", {"voices": 0}),
                                     ("impact", {"size": 0})])
def test_bad_params_raise(name, kw):
    with pytest.raises(ValueError):
        lw.make(name, seed=1, **kw)


@pytest.mark.parametrize("name,kw", [("whisper", {"dur": 0.15}), ("bell", {"dur": 0.02}),
                                     ("heartbeat", {"dur": 0.3}), ("ambience", {"dur": 3.0, "loop": False}),
                                     ("drone", {"dur": 2.0}), ("fluorescent", {"dur": 0.3})])
def test_short_durations_work(name, kw):
    x = lw.make(name, seed=2, **kw)
    assert np.all(np.isfinite(x)) and len(x) > 0


def test_dry_presets_are_mono():
    assert lw.make("drip", seed=1, room=0).ndim == 1
    assert lw.make("rope", seed=1, room=0).ndim == 1
    assert lw.make("impact", seed=1, room=0).ndim == 1


def test_impact_duration_is_respected():
    short = lw.make("impact", seed=1, room=0, dur=0.8, metal=1.0)
    long = lw.make("impact", seed=1, room=0, dur=3.0, metal=1.0)
    assert len(short) < len(long) <= int(3.05 * SR)


def test_unknown_preset():
    with pytest.raises(KeyError):
        lw.make("nope")


def test_render_variants(tmp_path):
    paths = lw.render_variants("footstep", tmp_path, n=3, surface="wood")
    assert [p.name for p in paths] == ["footstep_01.wav", "footstep_02.wav", "footstep_03.wav"]


# ---------------------------------------------------------------- аналоговый хоррор и fx.tape
def test_tape_keeps_length_and_is_seeded():
    x = lw.make("drone", seed=1, dur=2.0, loop=False)
    a, b = lw.fx.tape(x, seed=3), lw.fx.tape(x, seed=3)
    assert a.shape == x.shape and np.array_equal(a, b) and np.isfinite(a).all()
    assert not np.array_equal(a, lw.fx.tape(x, seed=4))
    m = lw.fx.tape(lw.osc.sine(440, 1.0), wow=1, flutter=1, hiss=0, dropouts=0, age=0, seed=1)
    assert m.ndim == 1 and len(m) == lw.SR
    # плавание скорости меняет высоту: пик спектра остаётся около 440 Гц, но не идеально узкий
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    f = np.fft.rfftfreq(len(m), 1 / lw.SR)
    assert abs(f[np.argmax(spec)] - 440) < 6


def test_crt_whine_has_line_frequency():
    x = lw.make("crt_whine", seed=1, hum=0.0)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / lw.SR)
    hi = f > 10000
    assert abs(f[hi][np.argmax(spec[hi])] - 15625) < 30
    with pytest.raises(ValueError):
        lw.make("crt_whine", standard="secam")


def test_geiger_rate_follows_intensity():
    def clicks(i):
        x = lw.make("geiger", seed=2, dur=4.0, intensity=i)
        env = np.abs(x) > 0.3 * np.max(np.abs(x))
        return int(np.sum(np.diff(env.astype(int)) == 1))
    assert clicks(0.1) < clicks(0.5) < clicks(0.9)


def test_relay_and_siren_params():
    one, five = lw.make("relay", seed=1), lw.make("relay", seed=1, clicks=5)
    assert len(five) > len(one)
    with pytest.raises(ValueError):
        lw.make("relay", clicks=0)
    with pytest.raises(ValueError):
        lw.make("distant_siren", kind="police")
