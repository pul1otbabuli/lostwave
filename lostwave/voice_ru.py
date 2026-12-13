"""Русский текст -> фонемы для формантного голоса (voice.py). Без нейросетей и словарей: правила чтения.

    lw.voice.speak("Не открыв+ай эту дверь.", voice="male")

Ударение: «+» перед ударной гласной (``мол+око``) или знак ударения после неё (``моло́ко``); «ё» всегда
ударная. Без пометки ударение ставится на первый слог (правила для русского не угадают его надёжно, поэтому
лучше размечать многосложные слова). Предлоги, союзы и частицы из одного слога безударные.

Что учтено: мягкость согласных перед е, ё, ю, я, и, ь (сдвиг локуса F2 вверх), йотированные гласные в начале
слова и после гласной, ь и ъ; всегда твёрдые ж, ш, ц и всегда мягкие ч, щ, й; оглушение на конце слова и
уподобление по звонкости в группах согласных; аканье и иканье в безударных слогах (о -> а/ə, е/я -> и/ə).
"""
from __future__ import annotations

import re
from typing import List, Tuple

from .voice import _PUNCT, CONSONANTS, FRIC_AMP, VOWELS, Cons, _Phrase, _syllabify

# --------------------------------------------------------------------------- новые фонемы (ключи не латиница,
# чтобы не менять разбор латинского текста)
VOWELS.setdefault("ɨ", (300.0, 1500.0, 2400.0, 3400.0))                       # ы
_NEW = {
    "ʒ": Cons("fric", True, (320, 1800, 2300), (2900, 1.8), 0.08),             # ж
    "ɕ": Cons("fric", False, (300, 2100, 2800), (3900, 1.6), 0.14),            # щ
    "χ": Cons("fric", False, (330, 1300, 2400), (1400, 0.8), 0.09),            # х
}
for _k, _c in _NEW.items():
    CONSONANTS.setdefault(_k, _c)
FRIC_AMP.setdefault("ʒ", 0.4)
FRIC_AMP.setdefault("ɕ", 0.45)
FRIC_AMP.setdefault("χ", 0.3)


def _soft(c: str) -> str:
    """Мягкая пара согласной: тот же способ, локус F2 выше (язык поднят к нёбу), шум чуть выше."""
    key = c + "'"
    if key not in CONSONANTS:
        b = CONSONANTS[c]
        loc = None if b.loc is None else (min(b.loc[0], 300.0), max(b.loc[1], 2050.0), max(b.loc[2], 2900.0))
        CONSONANTS[key] = Cons(b.kind, b.voiced, loc, (b.noise[0] * 1.15, b.noise[1]), b.dur)
        if c in FRIC_AMP:
            FRIC_AMP[key] = FRIC_AMP[c]
    return key


_CONS = {"б": "b", "в": "v", "г": "g", "д": "d", "ж": "ʒ", "з": "z", "й": "j", "к": "k", "л": "l", "м": "m",
         "н": "n", "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "χ", "ц": "ts", "ч": "tɕ", "ш": "S",
         "щ": "ɕ"}
_HARD_ONLY = set("жшц")
_SOFT_ONLY = set("чщй")
_VOW = {"а": ("a", False), "о": ("o", False), "у": ("u", False), "э": ("e", False), "ы": ("ɨ", False),
        "я": ("a", True), "ё": ("o", True), "ю": ("u", True), "е": ("e", True), "и": ("i", True)}
_VOICED = {"b": "p", "v": "f", "g": "k", "d": "t", "z": "s", "ʒ": "S"}
_VOICELESS = {v: k for k, v in _VOICED.items()}
_UNSTRESSED = {"в", "к", "с", "о", "у", "и", "а", "но", "на", "не", "ни", "по", "за", "из", "от", "до", "же",
               "ли", "бы", "без", "под", "над", "про", "при", "для", "что", "как", "то", "ну", "да", "со", "во",
               "ко", "об", "иль", "ведь"}
_ACUTE = "́"


def _base(p: str) -> str:
    return p[:-1] if p.endswith("'") else p


def _word(tok: str) -> Tuple[List[str], int]:
    """Слово -> (фонемы, номер ударной гласной или -1)."""
    w = tok.lower()
    stress, letters = -1, []
    pending = False
    for ch in w:
        if ch == "+":
            pending = True
            continue
        if ch == _ACUTE:
            if letters and letters[-1] in _VOW:
                stress = sum(1 for x in letters if x in _VOW) - 1
            continue
        if pending and ch in _VOW:
            stress = sum(1 for x in letters if x in _VOW)
            pending = False
        letters.append(ch)
    if stress < 0 and "ё" in letters:
        stress = sum(1 for x in letters[: letters.index("ё")] if x in _VOW)
    ph: List[str] = []
    vi = 0
    vowels_at: List[int] = []
    for i, ch in enumerate(letters):
        prev = letters[i - 1] if i else ""
        nxt = letters[i + 1] if i + 1 < len(letters) else ""
        if ch in _VOW:
            v, iot = _VOW[ch]
            if iot and (not prev or prev in _VOW or prev in "ьъ"):
                if ch != "и" or (prev != "" and prev in "ьъ"):
                    ph.append("j")
            if ch == "и" and prev in _HARD_ONLY:
                v = "ɨ"
            vowels_at.append(len(ph))
            ph.append(v + ("*" if vi == stress else ""))
            vi += 1
        elif ch in _CONS:
            out = _CONS[ch]
            soft = ch in _SOFT_ONLY or (ch not in _HARD_ONLY and nxt != "" and nxt in "ьеёюяи")
            if out == "ts":
                ph += ["t", "s"]
            elif out == "tɕ":
                ph += [_soft("t"), "ɕ"]
            elif out in ("j", "ɕ"):
                ph.append(out)
            else:
                ph.append(_soft(out) if soft else out)
    return ph, stress


def _assimilate(ph: List[str]) -> List[str]:
    """Оглушение на конце и уподобление по звонкости (по последней согласной группы, кроме «в»)."""
    out = list(ph)
    is_v = [p.rstrip("*") in VOWELS for p in out]
    # конец слова
    j = len(out) - 1
    while j >= 0 and not is_v[j] and _base(out[j]) in _VOICED:
        b = _base(out[j])
        out[j] = _VOICED[b] + ("'" if out[j].endswith("'") else "")
        j -= 1
    for i in range(len(out) - 2, -1, -1):
        b, nb = _base(out[i]), _base(out[i + 1])
        tail = "'" if out[i].endswith("'") else ""
        if nb in _VOICELESS and b in _VOICED:
            out[i] = _VOICED[b] + tail
        elif nb in _VOICED and nb != "v" and b in _VOICELESS:
            out[i] = _VOICELESS[b] + tail
    for p in out:
        if p.endswith("'") and p not in CONSONANTS:
            _soft(p[:-1])
    return out


def _reduce(ph: List[str], stress: int) -> List[str]:
    """Безударные гласные: о и а -> «а» в первом предударном слоге и в начале слова, иначе нейтральная ə;
    е и я после мягкой -> «и» (предударный) или ə; э -> ы-образная."""
    out = list(ph)
    vpos = [i for i, p in enumerate(out) if p.rstrip("*") in VOWELS]
    for k, i in enumerate(vpos):
        v = out[i]
        if v.endswith("*") or k == stress or stress < 0:
            out[i] = v.rstrip("*")
            continue
        soft_before = i > 0 and (out[i - 1].endswith("'") or out[i - 1] in ("j", "ɕ"))
        pre = k == stress - 1 or i == 0
        if v in ("o", "a"):
            out[i] = ("i" if soft_before and pre else "a") if pre else "y"
        elif v == "e":
            out[i] = "i" if pre or soft_before else "ɨ"
    return out


def parse_ru(text: str) -> List[_Phrase]:
    """Русский текст -> фразы (как voice.parse для латиницы). Знаки препинания - паузы и интонация."""
    phrases: List[_Phrase] = [_Phrase()]
    carry: List[str] = []           # «в», «к», «с» без гласной приклеиваются к следующему слову
    for tok in re.findall("[а-яёА-ЯЁ+\u0301]+|[,.!?;:]", text.replace("—", ",").replace("–", ",")):
        if tok in _PUNCT:
            kind, pause = _PUNCT[tok]
            phrases[-1].end, phrases[-1].pause = kind, pause
            phrases.append(_Phrase())
            carry = []
            continue
        ph, stress = _word(tok)
        if not any(p.rstrip("*") in VOWELS for p in ph):
            carry += ph
            continue
        if stress < 0 and tok.lower().replace("+", "").replace(_ACUTE, "") not in _UNSTRESSED:
            stress = 0
        ph = _assimilate(carry + _reduce(ph, stress))
        carry = []
        sy = _syllabify(ph)
        if not sy:
            continue
        if 0 <= stress < len(sy):
            sy[stress].stress = True
        phrases[-1].words.append(sy)
    return [p for p in phrases if p.words]
