import numpy as np
import pytest

import lostwave as lw
from lostwave.voice_ru import parse_ru


def _flat(text):
    out = []
    for ph in parse_ru(text):
        for w in ph.words:
            out.append("-".join("".join(s.onset) + ("[" + s.vowel + "]" if s.stress else s.vowel) + "".join(s.coda)
                                for s in w))
    return out


@pytest.mark.parametrize("text, want", [
    ("код", "k[o]t"),                 # оглушение на конце
    ("сад", "s[a]t"),
    ("прив+ет", "pr'i-v'[e]t"),       # мягкость, иканье, ударение «+»
    ("молок+о", "my-la-k[o]"),        # аканье: ə во втором предударном, «а» в первом
    ("сл+ышишь", "sl[ɨ]-SɨS"),        # «и» после ш -> ы
    ("щ+ука", "ɕ[u]-ky"),
    ("ч+ай", "t'ɕ[a]j"),
    ("ёж", "j[o]S"),                  # «ё» ударна сама, йот в начале
    ("лодка", "l[o]t-ky"),            # уподобление по глухости
    ("сделать", "zd'[e]-lyt'"),       # уподобление по звонкости
])
def test_russian_reading_rules(text, want):
    assert _flat(text) == [want]


def test_one_letter_prepositions_join_next_word():
    assert _flat("в лес+у") == ["vl'i-s[u]"]


def test_punctuation_sets_intonation():
    ends = [p.end for p in parse_ru("Ты зд+есь? Да. Беги!")]
    assert ends == ["quest", "end", "excl"]


def test_speak_russian_renders_and_is_deterministic():
    a = lw.voice.speak("Не открыв+ай эту дверь.", seed=3)
    b = lw.voice.speak("Не открыв+ай эту дверь.", seed=3)
    assert np.array_equal(a, b)
    assert 1.0 < len(a) / lw.SR < 4.0
    assert np.max(np.abs(a)) <= 10 ** (-1 / 20) + 1e-9


def test_latin_text_unchanged_by_russian_module():
    before = lw.voice.speak("ka-li mo, tena ru?", seed=5)
    parse_ru("щ+ука и жёлудь")             # регистрирует новые фонемы
    after = lw.voice.speak("ka-li mo, tena ru?", seed=5)
    assert np.array_equal(before, after)


def test_clear_zero_is_default_and_clear_changes_sound():
    t = "Ты зд+есь? Отв+еть."
    base = lw.voice.speak(t, seed=1)
    assert np.array_equal(base, lw.voice.speak(t, seed=1, clear=0.0))
    crisp = lw.voice.speak(t, seed=1, clear=1.0)
    assert not np.array_equal(base, crisp)
    assert np.max(np.abs(crisp)) <= 10 ** (-1 / 20) + 1e-9


def test_clear_out_of_range_raises():
    with pytest.raises(ValueError):
        lw.voice.speak("da", clear=1.5)
