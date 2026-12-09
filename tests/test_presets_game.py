"""Общие пресеты (интерфейс, игровые действия, джинглы, природа): все варианты рендерятся, параметры делают то,
что обещают."""
import numpy as np
import pytest

import lostwave as lw
from lostwave.core import SR

from .conftest import edge_level

VARIANTS = [("ui_click", "kind", ["tap", "tick", "toggle_on", "toggle_off", "key"]),
            ("notify", "kind", ["message", "success", "error", "warning", "reminder"]),
            ("notify", "tone", ["glass", "marimba", "soft", "retro"]),
            ("jump", "style", ["retro", "cartoon", "soft"]),
            ("coin", "style", ["retro", "chime"]),
            ("powerup", "style", ["retro", "magic", "sparkle"]),
            ("ui_click", "material", ["plastic", "wood", "glass", "metal", "soft", "pop", "synthetic"]),
            ("explosion", "kind", ["blast", "firecracker"]),
            ("hit", "kind", ["punch", "sword", "blunt", "retro"]),
            ("laser", "style", ["retro", "blaster", "zap"]),
            ("gunshot", "kind", ["pistol", "rifle", "shotgun"]),
            ("jingle", "kind", ["win", "levelup", "lose", "gameover", "start", "secret", "doom"]),
            ("jingle", "style", ["retro", "bright", "dark"])]
CASES = [(p, {k: v}) for p, k, vs in VARIANTS for v in vs]


def _mono(x):
    x = np.asarray(x)
    return x if x.ndim == 1 else x.mean(axis=1)


def _centroid(x):
    m = _mono(x)
    s = np.abs(np.fft.rfft(m))
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return float((f * s).sum() / (s.sum() + 1e-12))


@pytest.mark.parametrize("name,kw", CASES, ids=[f"{p}-{list(k.values())[0]}" for p, k in CASES])
def test_every_variant_is_a_clean_one_shot(name, kw):
    x = lw.make(name, seed=5, **kw)
    assert np.all(np.isfinite(x)) and 20 * np.log10(np.max(np.abs(x))) <= -0.99
    head, tail = edge_level(x, ms=0.05)
    assert head < 1e-3 and tail < 1e-3
    m = _mono(x)
    assert abs(m.mean()) < 0.02 * np.sqrt(np.mean(m ** 2))


@pytest.mark.parametrize("name,param", [(p, k) for p, k, _ in VARIANTS] + [("rain", "surface"), ("fire", "size"),
                                                                          ("water", "kind")])
def test_unknown_choice_raises(name, param):
    with pytest.raises(ValueError, match=param):
        lw.make(name, seed=0, **{param: "nope"})


def test_toggle_on_rises_and_off_falls():
    def peak_f(x):
        s = np.abs(np.fft.rfft(x, 1 << 15))
        f = np.fft.rfftfreq(1 << 15, 1 / SR)
        s[f < 700] = 0                                        # без низкого «корпуса»
        return f[np.argmax(s)]

    def second_click(kind):
        x = _mono(lw.make("ui_click", seed=1, kind=kind))
        return peak_f(x[int(0.05 * SR): int(0.09 * SR)]) / peak_f(x[: int(0.035 * SR)])
    assert second_click("toggle_on") > 1.1 and second_click("toggle_off") < 0.9


def test_ui_sounds_are_short():
    assert len(lw.make("ui_click", seed=1, kind="tick")) < 0.1 * SR
    assert len(lw.make("ui_click", seed=1)) < 0.25 * SR


def test_distance_muffles_explosion_and_gunshot():
    for name in ("explosion", "gunshot"):
        near, far = lw.make(name, seed=2), lw.make(name, seed=2, distance=0.9)
        assert _centroid(far) < 0.7 * _centroid(near)


def test_gunshot_indoor_is_shorter_than_outdoor_echoes():
    assert len(lw.make("gunshot", seed=3, indoor=True)) < len(lw.make("gunshot", seed=3))


def test_no_sine_pitch_drop_boom_in_explosion():
    """Взрыв - шумовые слои, а не «игровой» синус с падением высоты: спектр низа широкий, без одного пика."""
    x = _mono(lw.make("explosion", seed=4))[: SR]
    s = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    low = s[(f > 20) & (f < 400)]
    assert low.max() < 0.1 * low.sum()


def test_jingles_resolve_up_or_down():
    """Победа заканчивается выше, чем начинается; поражение - ниже (по центроиду начала и конца)."""
    def drift(kind):
        x = _mono(lw.make("jingle", seed=1, kind=kind, style="retro"))
        k = len(x) // 6
        return _centroid(x[-2 * k: -k]) / _centroid(x[:k])
    assert drift("win") > 1.0 > drift("lose")


# ------------------------------------------------------------ природа
def _crest(x):
    m = _mono(x)
    return float(np.max(np.abs(m)) / np.sqrt(np.mean(m ** 2)))


def test_light_rain_is_sparser_than_downpour():
    light = lw.make("rain", seed=1, dur=4.0, intensity=0.05)
    heavy = lw.make("rain", seed=1, dur=4.0, intensity=1.0)
    assert _crest(light) > 1.5 * _crest(heavy)


@pytest.mark.parametrize("surface", ["street", "leaves", "roof", "window", "water"])
def test_rain_surfaces_are_stereo_loops(surface):
    x = lw.make("rain", seed=1, dur=4.0, surface=surface)
    assert x.ndim == 2 and x.shape[1] == 2
    assert np.corrcoef(x[:, 0], x[:, 1])[0, 1] < 0.9          # каналы не копия друг друга


def test_rain_indoor_surfaces_are_darker():
    street = _centroid(lw.make("rain", seed=1, dur=4.0))
    assert _centroid(lw.make("rain", seed=1, dur=4.0, surface="roof")) < 0.7 * street


def test_wind_whistle_adds_a_narrow_peak():
    def peakiness(w):
        x = _mono(lw.make("wind", seed=3, dur=6.0, strength=0.8, whistle=w))
        s = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        band = s[(f > 300) & (f < 2000)]
        return band.max() / band.mean()
    assert peakiness(1.0) > 3 * peakiness(0.0)


def test_fire_crackle_density_grows_with_size():
    """Треск - это верх спектра: его доля растёт с crackle, у свечи её меньше, чем у костра."""
    def hf(f=2000, **kw):
        return 1 - _low_share(lw.make("fire", seed=2, dur=6.0, **kw), f)
    assert hf(4000, crackle=0.3) < hf(4000, crackle=2.0)
    assert hf(size="candle") < 0.5 * hf()


def test_waves_swell_slowly():
    x = _mono(lw.make("water", seed=1, dur=20.0, kind="waves"))
    hop = SR // 10
    rms = np.sqrt([np.mean(x[i: i + hop] ** 2) for i in range(0, len(x) - hop, hop)])
    assert rms.max() > 4 * np.percentile(rms, 10)               # накат и затишье, а не ровный шум


# ------------------------------------------------------------ вторая итерация (после прослушивания)
def _low_share(x, f_hi=200.0, seconds=None):
    m = _mono(x)
    if seconds:
        m = m[: int(seconds * SR)]
    s = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return float(s[(f > 20) & (f < f_hi)].sum() / s[f > 20].sum())


def test_gunshot_has_low_end_weight():
    for kind in ("pistol", "rifle", "shotgun"):
        assert _low_share(lw.make("gunshot", seed=1, kind=kind, indoor=True), 250, 0.2) > 0.15


def test_gun_types_differ():
    """Пистолет - больше середины (сухой хлопок), дробовик - больше низа и дольше."""
    pistol, shotgun = lw.make("gunshot", seed=1, indoor=True), lw.make("gunshot", seed=1, kind="shotgun", indoor=True)
    assert _low_share(shotgun, 150, 0.25) > _low_share(pistol, 150, 0.25) + 0.03
    mid = [1 - _low_share(x, 600, 0.25) for x in (pistol, shotgun)]
    assert mid[0] > 1.3 * mid[1]
    assert len(shotgun) > len(pistol)


def test_blast_is_heavier_than_firecracker():
    blast, pop = lw.make("explosion", seed=1), lw.make("explosion", seed=1, kind="firecracker")
    assert _low_share(blast, 150) > _low_share(pop, 150) and len(blast) > len(pop)


def test_caliber_lowers_the_shot():
    small = lw.make("gunshot", seed=2, caliber=0.5, indoor=True)
    big = lw.make("gunshot", seed=2, caliber=2.5, indoor=True)
    assert _centroid(big[: SR // 5]) < _centroid(small[: SR // 5])


def test_wind_howl_only_in_strong_wind():
    calm = dict(seed=3, dur=6.0, strength=0.5)
    assert np.array_equal(lw.make("wind", howl=0.0, **calm), lw.make("wind", howl=1.0, **calm))

    def peakiness(h):
        x = _mono(lw.make("wind", seed=3, dur=6.0, strength=1.0, whistle=0.0, howl=h))
        s = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        band = s[(f > 120) & (f < 900)]
        return band.max() / band.mean()
    assert peakiness(1.0) > 2 * peakiness(0.0)


def test_campfire_roars_less_than_bonfire_and_roar_param_works():
    camp = lw.make("fire", seed=2, dur=4.0)
    assert _low_share(camp) < _low_share(lw.make("fire", seed=2, dur=4.0, size="bonfire"))
    assert _low_share(lw.make("fire", seed=2, dur=4.0, roar=7.0)) > _low_share(camp)


def _flatness(x):
    m = _mono(x)
    s = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1 / SR)
    b = s[(f > 300) & (f < 6000)]
    b = np.convolve(b, np.ones(64) / 64, "valid")
    return float(np.exp(np.mean(np.log(b + 1e-20))) / np.mean(b))


def test_stream_is_babbling_not_bloops():
    """Ручей - плотное журчание (ровный спектр), бурление (bubbles) - отдельные звонкие пузыри."""
    stream = lw.make("water", seed=1, dur=4.0)
    bubbles = lw.make("water", seed=1, dur=4.0, kind="bubbles")
    assert _flatness(stream) > _flatness(bubbles)


def test_wave_period():
    def swells(period):
        x = _mono(lw.make("water", seed=1, dur=40.0, kind="waves", period=period))
        hop = SR // 5
        e = np.sqrt([np.mean(x[i: i + hop] ** 2) for i in range(0, len(x) - hop, hop)])
        e = np.convolve(e, np.ones(5) / 5, "same")
        up = e > np.median(e)
        return int(np.sum(up[1:] & ~up[:-1]))
    assert swells(6.0) > swells(16.0)


def test_thunder_adds_weight_to_rain():
    dry = lw.make("rain", seed=4, dur=12.0)
    storm = lw.make("rain", seed=4, dur=12.0, thunder=True)
    assert _low_share(storm) > 2 * _low_share(dry)


def test_campfire_is_mostly_crackle():
    """У костра треск впереди: заметная доля энергии выше 1.5 кГц и резкие всплески (высокий пик-фактор)."""
    x = lw.make("fire", seed=2, dur=6.0)
    assert 1 - _low_share(x, 1500) > 0.3
    assert _crest(x) > 6


def test_shockwave_option():
    plain = lw.make("explosion", seed=3)
    shock = lw.make("explosion", seed=3, shockwave=1.0)
    head = int(0.15 * SR)
    assert not np.array_equal(plain[:head], shock[:head])                                     # волна и порыв - в начале
    assert 1 - _low_share(shock[:head], 600) > 1 - _low_share(plain[:head], 600)
