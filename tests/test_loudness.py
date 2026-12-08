"""Громкость BS.1770: эталонные значения, нормализация, true peak, сохранение суммы стемов."""
import numpy as np
import pytest

import lostwave as lw
from lostwave import loudness as L
from lostwave.__main__ import main

SR = lw.SR


def sine(f=997.0, db=-20.0, sec=5.0):
    t = np.arange(int(sec * SR)) / SR
    return 10 ** (db / 20) * np.sin(2 * np.pi * f * t)


def test_reference_sine_mono():
    # BS.1770: синус 997 Гц, -20 dBFS в одном канале = -23.0 LUFS (K-фильтр на 1 кГц ~ +0.69 дБ)
    assert L.lufs(sine()) == pytest.approx(-23.0, abs=0.1)


def test_stereo_adds_3_db():
    x = sine()
    assert L.lufs(np.stack([x, x], axis=1)) == pytest.approx(L.lufs(x) + 3.01, abs=0.05)


def test_silence_and_gating():
    assert L.lufs(np.zeros(SR)) == float("-inf")
    # тишина в середине отсекается гейтом: громкость почти как у самого тона
    # (блоки на границе тон/тишина частично тихие и дают ~-0.2 дБ - так и должно быть по BS.1770)
    x = np.concatenate([sine(sec=3), np.zeros(10 * SR), sine(sec=3)])
    assert L.lufs(x) == pytest.approx(-23.0, abs=0.3)
    assert L.lufs(x) > L.lufs(np.concatenate([x, np.full(10 * SR, 1e-3)])) - 1  # без гейта было бы ~-27


def test_true_peak_sees_intersample_peaks():
    # синус на fs/4 со сдвигом фазы 45 градусов: сэмплы на 0.707, истинный пик 1.0
    n = np.arange(SR)
    x = 0.5 * np.sin(np.pi / 2 * n + np.pi / 4)
    assert 20 * np.log10(np.max(np.abs(x))) == pytest.approx(-9.03, abs=0.05)
    assert L.true_peak_db(x) == pytest.approx(-6.02, abs=0.3)


@pytest.mark.parametrize("name", ["footstep", "drone", "impact", "vhs", "geiger"])
def test_make_with_lufs_hits_target(name):
    x = lw.make(name, seed=1, lufs=-16)
    assert isinstance(x, lw.Sound)
    assert L.lufs(x) == pytest.approx(-16, abs=0.5) or L.true_peak_db(x) > -1.2  # громкость или потолок
    assert L.true_peak_db(x) <= -1.0 + 0.1


def test_normalize_quiet_tone_is_exact():
    y = L.normalize(sine(db=-40), -18)
    assert L.lufs(y) == pytest.approx(-18, abs=0.1)
    assert L.true_peak_db(y) <= -0.9


def test_limiter_keeps_ceiling_on_loud_transients():
    rng = np.random.default_rng(1)
    x = 0.05 * rng.standard_normal(4 * SR)
    x[SR:SR + 200] += 0.9  # резкий выброс
    y = L.normalize(x, -10)
    assert L.true_peak_db(y) <= -1.0 + 0.1


def test_song_lufs_keeps_stem_sum_and_loop_length():
    song = lw.compose("dark_ambient", seed=2, bars=4)
    mix, stems = song.render(loop=True, lufs=-18)
    assert len(mix) == song.loop_samples
    assert np.allclose(np.sum(np.stack(list(stems.values())), axis=0), mix, atol=1e-9)
    assert L.lufs(mix) == pytest.approx(-18, abs=0.7)
    assert L.true_peak_db(mix) <= -1.0 + 0.1


def test_cli_lufs(tmp_path, capsys):
    out = tmp_path / "f.wav"
    main(["render", "footstep", "--lufs", "-o", str(out)])
    assert "LUFS" in capsys.readouterr().out
    x, _ = lw.read_wav(out)
    # шаг - короткий транзиент: цель -16 недостижима без сплющивания атаки, лимитер держит потолок
    assert L.lufs(x) <= -16 + 0.5 and L.true_peak_db(x) <= -1.0 + 0.15
    main(["render", "drone", "--lufs", "-o", str(out)])
    x, _ = lw.read_wav(out)
    assert L.lufs(x) == pytest.approx(-16, abs=0.5)
    main(["song", "dark_ambient", "--bars", "4", "--lufs", "-20", "-o", str(tmp_path / "s")])
    mix, _ = lw.read_wav(tmp_path / "s" / "mix.wav")
    assert L.lufs(mix) == pytest.approx(-20, abs=0.7)
