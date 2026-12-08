"""Музыка: теория, инструменты, секвенсор (петли/стемы) и стили."""
import json

import numpy as np
import pytest

import lostwave as lw
from lostwave.core import SR, peak_db, rms_db
from lostwave.music import Song, compose, instruments, theory
from lostwave.music.compose import STYLES, develop, fragment, invert, make_motif, transpose, vary_rhythm
from lostwave.music.theory import Scale, euclid, hz, midi, progression, voice_lead

from .conftest import edge_level, seam_jump, typical_jump

STYLE_NAMES = list(STYLES)
_cache = {}


def song_and_render(style, seed=1, bars=4, **kw):
    key = (style, seed, bars, tuple(sorted(kw.items())))
    if key not in _cache:
        s = compose(style, seed=seed, bars=bars, **kw)
        _cache[key] = (s, *s.render())
    return _cache[key]


# ------------------------------------------------------------------ теория
def test_midi_and_hz():
    assert midi("A4") == 69 and midi("A2") == 45 and midi("C#3") == 49 and midi("Bb1") == 34
    assert hz("A4") == 440.0 and np.isclose(hz(57), 220.0)
    assert theory.note_name(45) == "A2"
    with pytest.raises(ValueError):
        midi("H2")


@pytest.mark.parametrize("mode", list(theory.SCALES))
@pytest.mark.parametrize("kind", list(theory.CHORD_KINDS))
def test_chords_stay_in_scale(mode, kind):
    sc = Scale("D", mode)
    for d in range(sc.size):
        ch = sc.chord(d, kind, 3)
        assert ch == sorted(ch) and all(sc.contains(p) for p in ch)
    assert sc.chord(0, kind, 3, inversion=1)[-1] >= sc.chord(0, kind, 3)[0] + 12


def test_scale_note_and_degree():
    sc = Scale("A", "phrygian")
    assert sc.note(0, 2) == midi("A2") and sc.note(1, 2) == midi("Bb2") and sc.note(7, 2) == midi("A3")
    assert sc.note(-1, 3) == midi("G3")  # ступень ниже тоники A3
    assert sc.contains("C4") and not sc.contains("C#4")
    assert sc.degree_of(sc.note(10, 3)) is not None and sc.degree_of(midi("B3")) is None
    with pytest.raises(ValueError):
        Scale("A", "lydian_dominant_x")


def test_euclid_patterns():
    assert euclid(3, 8) == [True, False, False, True, False, False, True, False]
    assert sum(euclid(5, 16)) == 5 and len(euclid(5, 16)) == 16
    assert euclid(3, 8, 1) == euclid(3, 8)[1:] + euclid(3, 8)[:1]
    assert euclid(0, 4) == [False] * 4 and euclid(9, 4) == [True] * 4 and euclid(1, 0) == []


@pytest.mark.parametrize("mode", ["minor", "phrygian", "harmonic_minor", "dorian", "whole_tone", "chromatic"])
def test_progression(mode):
    sc = Scale("E", mode)
    for seed in range(5):
        p = progression(sc, 8, seed)
        assert len(p) == 8 and p[0] == 0 and p[-1] == 0
        assert all(0 <= d < sc.size for d in p)
    assert progression(sc, 1, 0) == [0]


def test_voice_leading_range_and_smoothness():
    sc = Scale("A", "minor")
    prev = None
    for d in progression(sc, 16, 3):
        v = voice_lead(prev, sc.chord(d, "seventh", 3), 48, 72)
        assert all(48 <= p <= 72 for p in v) and all(sc.contains(p) for p in v)
        if prev is not None:
            assert sum(abs(a - b) for a, b in zip(sorted(v), sorted(prev))) <= 12
        prev = v
    with pytest.raises(ValueError):
        voice_lead(None, [60, 64], 60, 65)


def test_motif_development_keeps_length():
    m = make_motif(1, 8, 4)
    total = sum(n.dur for n in m)
    assert np.isclose(total, 8)
    for op in (lambda x: transpose(x, 2), invert, fragment, lambda x: vary_rhythm(x, 3), lambda x: develop(x, 5)):
        y = op(m)
        assert np.isclose(sum(n.dur for n in y), total) or np.isclose(max(n.t + n.dur for n in y), total)
    assert [n.deg for n in transpose(m, 2)] == [n.deg + 2 for n in m]
    assert make_motif(1, 6, 3)  # 3/4


# ------------------------------------------------------------------ инструменты
@pytest.mark.parametrize("name", [n for n in instruments.INSTRUMENTS if n != "drums"])
@pytest.mark.parametrize("pitch", ["A1", "A3", "A5"])
def test_tonal_instruments(name, pitch):
    x = instruments.play(name, pitch, 0.5, 0.8, np.random.default_rng(1))
    assert x.ndim == 1 and np.all(np.isfinite(x)) and len(x) >= int(0.5 * SR)
    assert x[0] == 0 and abs(x[-1]) < 1e-9 and np.abs(x).max() < 2.0


@pytest.mark.parametrize("name", list(instruments.DRUMS))
def test_drums(name):
    x = instruments.play("drums", name, 0.5, 0.9, np.random.default_rng(2))
    assert np.all(np.isfinite(x)) and x[0] == 0 and abs(x[-1]) < 1e-9 and np.abs(x).max() > 0.05
    with pytest.raises(ValueError):
        instruments.drums("cowbell")


def test_instrument_reproducible_and_variable():
    a = instruments.play("music_box", "E5", 0.5, 0.7, np.random.default_rng(1))
    b = instruments.play("music_box", "E5", 0.5, 0.7, np.random.default_rng(1))
    c = instruments.play("music_box", "E5", 0.5, 0.7, np.random.default_rng(2))
    assert a.tobytes() == b.tobytes() and not np.allclose(a[:1000], c[:1000])
    with pytest.raises(ValueError):
        instruments.get("theremin")


def test_felt_piano_inharmonic_and_damped():
    """Частичные растянуты (инегармоничность), ноты гаснут после снятия."""
    x = instruments.felt_piano(hz("A2"), 1.0, 0.9, np.random.default_rng(0), release=0.3)
    assert len(x) == int(round(1.3 * SR))
    assert np.abs(x[-int(0.05 * SR):]).max() < 0.05 * np.abs(x).max()


# ------------------------------------------------------------------ секвенсор
def test_song_basic_loop_and_stems_sum():
    s = Song(bpm=120, bars=2, beats_per_bar=4, seed=3, key="C", scale="minor")
    tr = s.track("lead", "pluck", pan=0.3, reverb_send=0.4, hp=100, lp=6000, humanize=0.5)
    for i in range(8):
        tr.add(i, 0.5, s.scale.note(i % 5, 4), 0.8)
    s.track("drums", "drums").add(0, 1, "kick").add(7.5, 1, "snare")  # снейр на краю: хвост заворачивается
    mix, stems = s.render(loop=True)
    assert len(mix) == s.loop_samples == int(round(8 * 0.5 * SR))
    assert np.abs(sum(stems.values()) - mix).max() < 1e-6
    assert seam_jump(mix) <= 3 * typical_jump(mix)
    assert np.abs(mix[: int(0.05 * SR)]).max() > 1e-4  # хвост снейра на начале петли
    assert peak_db(mix) <= -1.0 + 1e-9 and max(peak_db(v) for v in stems.values()) <= -1.0 + 1e-9
    with pytest.raises(ValueError):
        s.track("lead", "pad")


def test_song_non_loop_has_tail_and_ends_silent():
    s = Song(bpm=100, bars=1, seed=1)
    s.track("p", "felt_piano", reverb_send=0.5).add(0, 4, "A3")
    mix, stems = s.render(loop=False)
    assert len(mix) > s.loop_samples
    assert np.abs(sum(stems.values()) - mix).max() < 1e-6
    assert edge_level(mix, ms=0.1)[1] < 1e-3


def test_song_validation_and_swing():
    with pytest.raises(ValueError):
        Song(bpm=0)
    with pytest.raises(ValueError):
        Song(bars=0)
    with pytest.raises(ValueError):
        Song(seed=-1).render()
    s = Song(swing=1.0)
    assert np.isclose(s._swing_shift(0.5), 1 / 6) and s._swing_shift(1.0) == 0
    assert isinstance(Song(seed=None).seed, int)


def test_song_custom_ir_and_callable_instrument():
    s = Song(bpm=120, bars=1, seed=2, ir=np.exp(-np.arange(2400) / 300.0))
    s.track("f", lambda f, d, v, r: lw.fade(lw.osc.saw(f, d, r) * 0.3, 0.005, 0.02)).add(0, 2, 60)
    mix, stems = s.render()
    assert np.all(np.isfinite(mix)) and np.abs(sum(stems.values()) - mix).max() < 1e-6


# ------------------------------------------------------------------ стили
@pytest.mark.parametrize("style", STYLE_NAMES)
def test_style_levels_and_loop(style):
    s, mix, stems = song_and_render(style)
    assert mix.shape == (s.loop_samples, 2)
    assert s.loop_samples == int(round(s.bars * s.beats_per_bar * 60 / s.bpm * SR))
    assert np.all(np.isfinite(mix)) and peak_db(mix) <= 0 and rms_db(mix) > -50
    for v in stems.values():
        assert v.shape == mix.shape and peak_db(v) <= 0
    assert np.abs(sum(stems.values()) - mix).max() < 1e-6
    assert seam_jump(mix) <= 3 * typical_jump(mix)
    for v in stems.values():
        if np.abs(v).max() > 1e-4:
            assert seam_jump(v) <= 3 * typical_jump(v) + 1e-6


@pytest.mark.parametrize("style", STYLE_NAMES)
def test_style_notes_in_scale_and_range(style):
    for seed in (1, 2, 3):
        s = compose(style, seed=seed, bars=8)
        tonal = [t for t in s.tracks if t.tonal]
        assert tonal, "в стиле нет тональных треков"
        for t in tonal:
            for n in t.notes:
                if n.is_drum:
                    continue
                if n.wrong:
                    assert not s.scale.contains(n.pitch), "wrong-нота на самом деле в гамме"
                    continue
                assert s.scale.contains(n.pitch), (t.name, n)
                if t.range:
                    assert t.range[0] <= n.midi <= t.range[1], (t.name, n.midi, t.range)
        for t in s.tracks:
            for n in t.notes:
                assert 0 <= n.t < s.beats + 1e-9 and n.dur > 0


@pytest.mark.parametrize("style", STYLE_NAMES)
@pytest.mark.parametrize("scale", ["dorian", "locrian", "whole_tone"])
def test_style_scale_override(style, scale):
    s = compose(style, seed=4, bars=4, key="G", scale=scale)
    assert s.scale.mode == scale and s.key == "G"
    for t in s.tracks:
        for n in t.notes:
            if not n.is_drum and not n.wrong:
                assert s.scale.contains(n.pitch)


@pytest.mark.parametrize("style", STYLE_NAMES)
def test_style_reproducible_and_variable(style):
    _, a, _ = song_and_render(style, seed=1)
    _, b, _ = song_and_render(style, seed=2)
    a2 = compose(style, seed=1, bars=4).render()[0]
    assert a.tobytes() == a2.tobytes()
    assert np.corrcoef(a[:, 0], b[:, 0])[0, 1] < 0.9


def test_music_box_is_3_4_and_degrades():
    s = compose("music_box_lullaby", seed=5, bars=16, decay=1.0, wrong=0.3)
    assert s.beats_per_bar == 3
    mel = s.tracks[0].notes
    early = np.std([n.kw["detune_cents"] for n in mel if n.t < s.beats / 4])
    late = np.std([n.kw["detune_cents"] for n in mel if n.t > 3 * s.beats / 4])
    assert late > early * 2
    assert any(n.wrong for n in mel)


def test_style_bars_edge_cases():
    for style in STYLE_NAMES:
        s = compose(style, seed=1, bars=1)
        mix, _ = s.render()
        assert len(mix) == s.loop_samples
    with pytest.raises(ValueError):
        compose("piano_lament", bars=0)
    with pytest.raises(KeyError):
        compose("polka")


def test_export(tmp_path):
    s = compose("industrial_pulse", seed=2, bars=2)
    info = s.export(tmp_path, loop=True, stems=True, bits=16)
    data = json.loads((tmp_path / "song.json").read_text(encoding="utf-8"))
    assert data == info
    for k in ("bpm", "bars", "beats_per_bar", "loop_samples", "key", "scale", "sample_rate", "stems"):
        assert k in data
    assert data["sample_rate"] == SR and data["loop_samples"] == s.loop_samples
    assert (tmp_path / "mix.wav").exists()
    for st in data["stems"]:
        assert (tmp_path / st["file"]).exists()
    from scipy.io import wavfile
    sr, raw = wavfile.read(tmp_path / "mix.wav")
    assert sr == SR and raw.shape == (s.loop_samples, 2)


def test_full_length_default_song_seam():
    """Полная песня по умолчанию (16 тактов) тоже бесшовна и сумма стемов совпадает."""
    s = compose("music_box_lullaby", seed=11)
    mix, stems = s.render()
    assert len(mix) == s.loop_samples
    assert np.abs(sum(stems.values()) - mix).max() < 1e-6
    assert seam_jump(mix) <= 3 * typical_jump(mix)
