"""Голос: разбор текста на слоги, выдуманный язык, высота речи и пения, интонация вопроса, шёпот, песни с вокалом."""
import numpy as np
import pytest
from scipy.signal import find_peaks

import lostwave as lw
from lostwave import voice as V

SR = lw.SR


def f0_of(x, a, b, lo=50, hi=600):
    """Основной тон по спектру: самый низкий заметный гармонический пик на отрезке a..b секунд."""
    seg = lw.to_mono(x)[int(a * SR):int(b * SR)]
    seg = seg * np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg, 1 << 17))
    f = np.fft.rfftfreq(1 << 17, 1 / SR)
    m = (f > lo) & (f < hi * 2.2)
    idx, _ = find_peaks(np.where(m, sp, 0), height=sp[m].max() * 0.15, distance=20)
    idx = idx[f[idx] < hi]
    return float(f[idx[0]])


def cents(a, b):
    return 1200 * np.log2(a / b)


def syl_str(word):
    return ["".join(s.onset) + s.vowel + "".join(s.coda) for s in V._syllabify(V._letters(word))]


def test_syllabify():
    assert syl_str("tamaru") == ["ta", "ma", "ru"]
    assert syl_str("kalto") == ["kal", "to"]
    assert syl_str("ka-lto") == ["ka", "lto"]
    assert syl_str("shima") == ["Si", "ma"]
    assert syl_str("ai") == ["a", "i"]
    assert syl_str("xqz") == []


def test_parse_phrases_and_stress():
    ph = V.parse("tamaru ke, sa linO? mu!")
    assert [p.end for p in ph] == ["pause", "quest", "excl"]
    assert ph[0].words[0][0].stress and not ph[0].words[0][1].stress
    assert ph[1].words[1][1].stress and not ph[1].words[1][0].stress  # заглавная гласная - ударение
    assert V.parse("123 ...") == []


def test_language_is_stable_and_distinct():
    a, b = V.language(3), V.language(3)
    assert a.lexicon == b.lexicon and a.consonants == b.consonants
    assert V.language(4).lexicon != a.lexicon
    assert len(set(a.lexicon)) == len(a.lexicon) == 60
    t1 = a.text(30, np.random.default_rng(1))
    assert t1 == a.text(30, np.random.default_rng(1))
    words = t1.replace(",", "").replace(".", "").replace("?", "").replace("!", "").split()
    assert len(set(words)) < len(words)  # частые слова повторяются - это и делает поток похожим на язык
    assert all(w in a.lexicon for w in words)


@pytest.mark.parametrize("voice", ["male", "female", "child"])
def test_speech_pitch_matches_voice(voice):
    x = V.speak("aaaa", voice=voice, room=0, seed=1)
    f0 = f0_of(x, 0.12, 0.32)
    assert abs(cents(f0, V.VOICES[voice].f0)) < 400  # интонация гуляет в пределах пары полутонов


def test_question_rises_statement_falls():
    q = V.speak("na ma laaa?", room=0, seed=2)
    s = V.speak("na ma laaa.", room=0, seed=2)
    # последний гласный: у вопроса конец выше начала, у утверждения - ниже
    def last_vowel_slope(x):
        voiced = np.abs(lw.to_mono(x)) > 0.05
        end = (len(voiced) - np.argmax(voiced[::-1])) / SR
        return f0_of(x, end - 0.12, end - 0.04) / f0_of(x, end - 0.3, end - 0.22)
    assert last_vowel_slope(q) > 1.08 > 0.98 > last_vowel_slope(s)


def test_whisper_has_no_pitch():
    # у голоса есть основной тон (энергия ниже 300 Гц), у шёпота - только шум через тракт
    def low_share(x):
        m = lw.to_mono(x)
        sp = np.abs(np.fft.rfft(m)) ** 2
        f = np.fft.rfftfreq(len(m), 1 / SR)
        return sp[(f > 60) & (f < 300)].sum() / sp.sum()
    voiced = V.speak("maaaa nooo", room=0, seed=3)
    whisp = V.speak("maaaa nooo", room=0, seed=3, whisper=True)
    assert low_share(voiced) > 20 * low_share(whisp)


def test_muffle_removes_highs():
    def hi_ratio(x):
        sp = np.abs(np.fft.rfft(lw.to_mono(x)))
        f = np.fft.rfftfreq(len(lw.to_mono(x)), 1 / SR)
        return sp[f > 3000].sum() / sp.sum()
    a = V.speak("sasa tika sheme", room=0, seed=4)
    b = V.speak("sasa tika sheme", room=0, seed=4, muffle=0.8)
    assert hi_ratio(b) < 0.3 * hi_ratio(a)


def test_speak_reproducible_and_seeded():
    a = V.speak("ta li mo", seed=5)
    assert a.tobytes() == V.speak("ta li mo", seed=5).tobytes()
    b = V.speak("ta li mo", seed=6)
    assert a.shape != b.shape or not np.array_equal(a, b)


@pytest.mark.parametrize("kw", [{"voice": "robot"}, {"mood": "happy"}, {"pitch": 0}, {"rate": -1}])
def test_speak_bad_args(kw):
    with pytest.raises(ValueError):
        V.speak("ta", **kw)
    with pytest.raises(ValueError):
        V.speak("1234")


@pytest.mark.parametrize("style", ["folk", "classical", "hum", "chant"])
def test_sing_hits_the_notes(style):
    notes = [(0.0, 0.7, "A3"), (0.7, 0.7, "E4"), (1.4, 0.9, "C4")]
    x = V.sing(notes, voice="male", style=style, lyrics="la mo na", seed=1)
    for st, d, name in notes:
        mid = V.SING_LEAD + st + d * 0.5
        target = lw.music.hz(lw.music.midi(name))
        assert abs(cents(f0_of(x, mid - 0.1, mid + 0.1), target)) < 35, (style, name)


def test_sing_args():
    with pytest.raises(ValueError):
        V.sing([])
    with pytest.raises(ValueError):
        V.sing([(0, 1, "A4")], style="rap")
    with pytest.raises(ValueError):
        V.sing([(0, 0, "A4")])
    x = V.sing([(0, 1.0, 440.0, 0.8, "mi")], voice="child", peak=None)
    assert np.isfinite(x).all() and np.abs(x).max() > 0.1


def test_voice_instrument_single_note():
    x = lw.music.play("voice", "A4", 1.0)
    assert np.isfinite(x).all() and abs(x[0]) < 1e-3 and abs(x[-1]) < 1e-3


def test_song_with_vocal():
    song = lw.compose("music_box_lullaby", seed=3, bars=4, vocal="child")
    voc = next(t for t in song.tracks if t.name == "vocal")
    lo, hi = lw.music.composer.VOCAL_RANGES["child"]
    assert voc.notes and all(lo - 2 <= n.pitch <= hi + 2 for n in voc.notes)
    assert all(n.kw["syl"] for n in voc.notes)
    mix, stems = song.render()
    assert len(mix) == song.loop_samples and "vocal" in stems
    assert np.allclose(np.sum(np.stack(list(stems.values())), axis=0), mix, atol=1e-9)
    assert np.sqrt(np.mean(stems["vocal"] ** 2)) > 0.05 * np.sqrt(np.mean(mix ** 2))
    with pytest.raises(ValueError):
        lw.compose("music_box_lullaby", seed=3, bars=4, vocal="robot")


def test_ballad_form_and_repeating_chorus():
    song = lw.compose("ballad", seed=2)
    assert song.meta["form"] == ["intro", "verse", "chorus", "verse", "chorus", "outro"]
    voc = next(t for t in song.tracks if t.name == "vocal")
    bpb = song.beats_per_bar
    secs = song.meta["sections"]

    def words(i):
        b0, _, n = secs[i]
        return [x.kw["syl"] for x in voc.notes if b0 * bpb <= x.t < (b0 + n) * bpb]
    assert words(2) == words(4) and words(2)  # припев повторяется слово в слово
    assert words(1) != words(3)               # куплеты - разные слова
    assert not [x for x in voc.notes if x.t < 4 * bpb]  # во вступлении голос молчит
    assert song.meta["vocal"]["singer"] == "female"


def test_cli_say_and_vocal_song(tmp_path):
    from lostwave.__main__ import main
    main(["say", "ka-li mo,", "tena ru?", "--voice", "female", "-o", str(tmp_path / "a.wav")])
    main(["say", "--lang", "4", "--dur", "2", "--mood", "mumble", "--muffle", "0.5", "--lufs", "-o",
          str(tmp_path / "b.wav")])
    a, _ = lw.read_wav(tmp_path / "a.wav")
    b, _ = lw.read_wav(tmp_path / "b.wav")
    assert len(a) > SR and abs(lw.loudness.lufs(b) + 16) < 1.5
    main(["song", "music_box_lullaby", "--bars", "2", "--vocal", "child", "--stems", "-o", str(tmp_path / "s")])
    assert (tmp_path / "s" / "stems" / "vocal.wav").exists()


# --- отзыв слушателя: между словами и посреди слов было рваное «тс»/«пс», пение обрывалось резко
def _segs_and_signal(text, **kw):
    cap = {}
    orig = V._render

    def spy(segs, *a, **k):
        cap["segs"] = list(segs)
        return orig(segs, *a, **k)

    V._render = spy
    try:
        V.speak(text, room=0.0, peak=None, **kw)
    finally:
        V._render = orig
    segs = cap["segs"]
    lens = np.array([max(int(round(s.dur * lw.SR)), 1) for s in segs])
    return segs, np.concatenate(([0], np.cumsum(lens)[:-1])), lens


def test_stops_before_obstruents_are_unreleased():
    segs, _, _ = _segs_and_signal("kat sen. tapko.")
    kinds = [s.kind for s in segs]
    for i, k in enumerate(kinds):
        if k == "burst":  # взрыв только перед гласной/сонорной, не перед шумной согласной и не в конце
            nxt = next(x for x in kinds[i + 1:] if x != "asp")
            assert nxt not in ("closure", "fric", "h", "pause"), kinds
    assert "burst" in kinds  # «t» перед «a» в «tapko» взрывается


def test_consonant_noise_is_soft_and_pauses_are_quiet():
    from scipy.signal import butter, sosfiltfilt
    x = V.speak("vitsa nupaskum, wit kesta tapsi. mosi patka!", room=0.0, peak=None)
    segs, st, lens = _segs_and_signal("vitsa nupaskum, wit kesta tapsi. mosi patka!")
    w = int(0.005 * lw.SR)
    env_ = np.sqrt(np.convolve(x ** 2, np.ones(w) / w, "same"))
    hf = sosfiltfilt(butter(4, [2000, 12000], "bandpass", fs=lw.SR, output="sos"), x)
    hf_env = np.sqrt(np.convolve(hf ** 2, np.ones(w) / w, "same"))
    vowel = np.median([env_[a:a + n].max() for s, a, n in zip(segs, st, lens) if s.vowel])
    noisy = [hf_env[a:a + n].max() for s, a, n in zip(segs, st, lens) if s.kind in ("burst", "asp", "fric", "h")]
    assert 20 * np.log10(max(noisy) / vowel) < -26  # шумы согласных заметно тише гласных
    for s, a, n in zip(segs, st, lens):  # в паузах (вдали от краёв) нет ни шипения, ни щелчков
        if s.kind == "pause" and n > int(0.2 * lw.SR):
            m = int(0.06 * lw.SR)
            assert 20 * np.log10(env_[a + m:a + n - m].max() / vowel + 1e-12) < -40


def test_speech_phrase_ends_fade():
    segs, _, _ = _segs_and_signal("lamo nula. ri wena.")
    rel = [s for s in segs if s.kind == "release"]
    assert len(rel) == 2 and all(s.av_end == 0.0 for s in rel)


@pytest.mark.parametrize("style", ["folk", "classical", "chant"])
def test_sung_ending_fades_gradually(style):
    x = V.sing([(0, .5, "A4"), (.5, .5, "C5"), (1.0, 1.5, "E5")], style=style, peak=None)
    w = int(0.02 * lw.SR)
    e = np.sqrt(np.convolve(x ** 2, np.ones(w) / w, "same"))
    at = lambda t: e[int((V.SING_LEAD + t) * lw.SR)]  # noqa: E731
    db = [20 * np.log10(at(2.5 + k * 0.15) / at(2.0) + 1e-12) for k in range(6)]
    assert db[0] > -10  # к концу ноты голос не оборван
    assert -16 < db[1] < -3  # через 0.15 с после конца ноты звук ещё есть, но тише
    assert all(b < a + 1 for a, b in zip(db, db[1:]))  # и затухает монотонно
    assert db[-1] < -18  # к 0.75 с почти затих
    # между фразами (пауза) голос тоже отпускается, а не обрывается
    y = V.sing([(0, 1.0, "A4"), (2.0, 1.0, "A4")], style=style, peak=None)
    e = np.sqrt(np.convolve(y ** 2, np.ones(w) / w, "same"))
    i = int((V.SING_LEAD + 1.0) * lw.SR)
    assert e[i + int(0.1 * lw.SR)] > 0.1 * e[i - int(0.3 * lw.SR)]


def test_consonant_noise_not_brighter_than_voice():
    # шум до 20 кГц поверх голоса, срезанного выше ~5 кГц, слышался отдельным «тс»
    x = V.speak("sasa fisi tasku. sisa!", room=0.0, peak=None)
    segs, st, lens = _segs_and_signal("sasa fisi tasku. sisa!")
    for s, a, n in zip(segs, st, lens):
        if s.kind == "fric" and n > 1024:
            sp = np.abs(np.fft.rfft(x[a:a + n] * np.hanning(n))) ** 2
            f = np.fft.rfftfreq(n, 1 / lw.SR)
            assert sp[f > 9000].sum() < 0.05 * sp.sum()


@pytest.mark.parametrize("c", ["s", "S", "f"])
def test_fricative_rises_slowly(c):
    # шум, выходящий на полную громкость быстрее ~30 мс, слышится как «тс/ц» вместо «с» (отзыв слушателя)
    a = V.VOWELS["a"]

    def render(with_noise):
        segs = [V._Seg(0.25, a, av=1.0, vowel=True, kind="vowel")]
        segs += V._cons_segs(c, 1.0, 1.0, np.random.default_rng(0), a)
        segs += [V._Seg(0.25, a, av=1.0, vowel=True, kind="vowel")]
        if not with_noise:
            segs = [V._Seg(**{**s.__dict__, "af": 0.0}) for s in segs]
        return V._render(segs, V.VOICES["male"], V.MOODS["calm"], np.random.default_rng(1))

    n = render(True) - render(False)  # вклад шума щелевой (всё остальное совпадает)
    e = np.sqrt(np.convolve(n ** 2, np.ones(192) / 192, "same"))
    plateau = np.percentile(e[e > 0.05 * e.max()], 75)  # шум «дрожит», поэтому не пик, а уровень плато
    rise_ms = (np.argmax(e > 0.5 * plateau) - np.argmax(e > 0.05 * plateau)) / SR * 1000
    assert rise_ms > 20  # было ~5-8 мс, когда слышалось «тс»
