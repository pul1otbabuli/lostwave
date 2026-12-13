"""Голос: речь на выдуманном языке, бормотание и пение. Формантный синтез в духе Клатта на numpy.

    import lostwave as lw
    x = lw.voice.speak("ta-li no maru, keni sa? lo-ma te.", voice="female")   # свой «текст»
    x = lw.voice.babble(seed=3, dur=6, lang=7, mood="scared")                # язык генерируется сам
    x = lw.voice.sing([(0.0, 0.5, "A4"), (0.5, 0.5, "C5"), (1.0, 1.5, "E5")], voice="female", lang=2)

Как устроено:
  * источник - импульсы голосовой щели (модель Розенберга) с джиттером, шиммером, дыханием и тремором;
  * тракт - каскад из 5 резонаторов-формант (F1..F5), их частоты плавно переходят между целями фонем
    (коартикуляция), гласные и согласные: смычные (взрыв + придыхание), щелевые (шум), носовые, плавные;
  * язык - набор фонем, слоговая структура и словарь из seed `lang`; частые служебные слова повторяются,
    ударение и интонация (понижение к концу фразы, подъём в вопросе) делают поток похожим на речь.
Слов разобрать нельзя по построению: словарь выдуман. Это синтез, а не запись актёра: вблизи голос звучит
синтетически; убедительнее всего - за стеной, по радио, издалека, хором, в пении с реверберацией.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import env, osc
from .core import SR, Seed, Signal, fade, normalize, rng_from
from .fx import dc_block, filt, reverb

# --------------------------------------------------------------------------- фонемы
# форманты мужского голоса F1..F4 (Гц); женский/детский масштабируются (короче тракт)
VOWELS: Dict[str, Tuple[float, float, float, float]] = {
    "a": (730, 1090, 2440, 3400),
    "e": (530, 1840, 2480, 3500),
    "i": (290, 2250, 3000, 3700),
    "o": (570, 840, 2410, 3400),
    "u": (330, 900, 2250, 3350),
    "y": (500, 1450, 2450, 3450),  # нейтральная «ə»
}
SCHWA = VOWELS["y"]


@dataclass(frozen=True)
class Cons:
    """Согласная: kind - stop|fric|nasal|liquid|glide|asp; voiced - звонкая; loc - форманты F1..F3 в момент
    согласной (локус); noise - (центр Гц, Q) шумового источника; dur - длительность (с)."""

    kind: str
    voiced: bool
    loc: Optional[Tuple[float, float, float]]
    noise: Tuple[float, float] = (3000.0, 1.0)
    dur: float = 0.07


CONSONANTS: Dict[str, Cons] = {
    "p": Cons("stop", False, (280, 800, 2250), (1000, 0.7), 0.075),
    "b": Cons("stop", True, (280, 800, 2250), (1000, 0.7), 0.06),
    "t": Cons("stop", False, (320, 1750, 2700), (3600, 1.4), 0.07),
    "d": Cons("stop", True, (320, 1750, 2700), (3400, 1.4), 0.055),
    "k": Cons("stop", False, (320, 1950, 2400), (2000, 2.2), 0.075),
    "g": Cons("stop", True, (320, 1950, 2400), (2000, 2.2), 0.06),
    "f": Cons("fric", False, (330, 1100, 2400), (3800, 0.5), 0.10),
    "v": Cons("fric", True, (330, 1100, 2400), (3500, 0.5), 0.07),
    "s": Cons("fric", False, (320, 1700, 2700), (4800, 2.0), 0.12),
    "z": Cons("fric", True, (320, 1700, 2700), (4600, 2.0), 0.08),
    "S": Cons("fric", False, (320, 1900, 2350), (3100, 1.8), 0.12),  # «ш» (пишется sh)
    "h": Cons("asp", False, None, (1500, 0.4), 0.06),
    "m": Cons("nasal", True, (270, 1000, 2200), dur=0.07),
    "n": Cons("nasal", True, (270, 1650, 2600), dur=0.06),
    "l": Cons("liquid", True, (380, 1250, 2900), dur=0.06),
    "r": Cons("liquid", True, (420, 1300, 1700), dur=0.055),
    "j": Cons("glide", True, (300, 2200, 3000), dur=0.05),
    "w": Cons("glide", True, (320, 750, 2200), dur=0.05),
}
_BW = (60.0, 90.0, 140.0, 200.0, 260.0)  # полосы формант F1..F5 (Гц)
FRIC_AMP: Dict[str, float] = {"f": 0.3, "v": 0.25, "s": 0.55, "z": 0.4, "S": 0.5}  # громкость шума щелевых


@dataclass(frozen=True)
class VoiceType:
    """Тембр: f0 (Гц), fscale - масштаб формант (длина тракта), breath - придыхание, jitter/shimmer - неровность
    периода/громкости, oq - открытая фаза щели (меньше - «сдавленнее», ярче), tremor - дрожание голоса."""

    f0: float
    fscale: float
    breath: float = 0.15
    jitter: float = 0.006
    shimmer: float = 0.04
    oq: float = 0.6
    tremor: float = 0.0
    sub: float = 0.0  # субгармоника (хрип, «существо»)


VOICES: Dict[str, VoiceType] = {
    "male": VoiceType(112, 1.0, 0.15),
    "female": VoiceType(205, 1.17, 0.25, oq=0.65),
    "child": VoiceType(285, 1.32, 0.22, oq=0.65),
    "old": VoiceType(118, 1.03, 0.35, jitter=0.018, shimmer=0.1, tremor=0.6),
    "creature": VoiceType(62, 0.8, 0.3, jitter=0.03, shimmer=0.12, oq=0.5, sub=0.6),
}


@dataclass(frozen=True)
class Mood:
    """Манера: rate - темп, pitch - множитель f0, accent - ударный подъём (полутона), range - размах интонации,
    oq - поправка открытой фазы, breath - добавка дыхания, tremor - добавка дрожи, clarity - чёткость артикуляции
    (0 - мычание, 1 - чётко), energy - громкость гласных."""

    rate: float = 1.0
    pitch: float = 1.0
    accent: float = 2.0
    range: float = 1.0
    oq: float = 0.0
    breath: float = 0.0
    tremor: float = 0.0
    clarity: float = 1.0
    energy: float = 1.0
    crisp: float = 0.0  # чёткая выразительная дикция (speak(clear=...)): 0 - как раньше


MOODS: Dict[str, Mood] = {
    "calm": Mood(),
    "angry": Mood(rate=1.12, pitch=1.22, accent=4.5, range=1.5, oq=-0.13, energy=1.2),
    "scared": Mood(rate=1.3, pitch=1.3, accent=3.0, range=1.3, breath=0.25, tremor=0.5),
    "sad": Mood(rate=0.8, pitch=0.92, accent=1.2, range=0.8, breath=0.15, energy=0.8),
    "pray": Mood(rate=1.15, pitch=0.97, accent=0.6, range=0.3, clarity=0.55, energy=0.8),
    "mumble": Mood(rate=1.05, pitch=0.93, accent=0.8, range=0.5, breath=0.1, clarity=0.3, energy=0.7),
}


# --------------------------------------------------------------------------- текст -> фонемы
_CYR = re.compile("[а-яё]", re.IGNORECASE)
_PUNCT = {",": ("pause", 0.2), ".": ("end", 0.55), "!": ("excl", 0.55), "?": ("quest", 0.6),
          ";": ("pause", 0.3), ":": ("pause", 0.3)}


@dataclass
class _Syl:
    onset: List[str]
    vowel: str
    coda: List[str]
    stress: bool = False


@dataclass
class _Phrase:
    words: List[List[_Syl]] = field(default_factory=list)
    end: str = "end"  # end | quest | excl | pause
    pause: float = 0.5


def _letters(word: str) -> List[str]:
    w = word.lower().replace("sh", "S").replace("ch", "S")
    return [c for c in w if c in VOWELS or c in CONSONANTS or c == "-"]


def _syllabify(ph: List[str]) -> List[_Syl]:
    """Фонемы слова -> слоги: одна согласная между гласными уходит в начало следующего слога, из нескольких
    первая остаётся концом предыдущего. Дефис - явная граница слога."""
    groups: List[List[str]] = [[]]
    for p in ph:
        if p == "-":
            groups.append([])
        else:
            groups[-1].append(p)
    out: List[_Syl] = []
    for g in groups:
        vidx = [i for i, p in enumerate(g) if p in VOWELS]
        if not vidx:
            if out and g:
                out[-1].coda += g
            continue
        start = 0
        for k, vi in enumerate(vidx):
            nxt = vidx[k + 1] if k + 1 < len(vidx) else None
            onset = g[start:vi]
            if nxt is None:
                coda, start = g[vi + 1:], len(g)
            else:
                between = g[vi + 1:nxt]
                cut = 1 if len(between) >= 2 else 0
                coda, start = between[:cut], vi + 1 + cut
            out.append(_Syl(onset, g[vi], coda))
    return out


def parse(text: str) -> List[_Phrase]:
    """Текст латиницей -> фразы из слов из слогов. Знаки: «,» «;» «:» - пауза, «.» - конец (интонация вниз),
    «?» - вопрос (вверх), «!» - восклицание; «-» - граница слога; заглавная буква гласной - ударение
    (иначе ударен первый слог многосложного слова)."""
    phrases: List[_Phrase] = [_Phrase()]
    for tok in re.findall(r"[A-Za-z\-]+|[,.!?;:]", text):
        if tok in _PUNCT:
            kind, pause = _PUNCT[tok]
            phrases[-1].end, phrases[-1].pause = kind, pause
            phrases.append(_Phrase())
            continue
        sy = _syllabify(_letters(tok))
        if not sy:
            continue
        marked = [i for i, ch in enumerate(re.findall(r"[aeiouyAEIOUY]", tok)) if ch.isupper()]
        if marked and marked[0] < len(sy):
            sy[marked[0]].stress = True
        elif len(sy) > 1:
            sy[0].stress = True
        phrases[-1].words.append(sy)
    return [p for p in phrases if p.words]


# --------------------------------------------------------------------------- язык
@dataclass
class Language:
    """Выдуманный язык: гласные, согласные, слоговые шаблоны и словарь (частые слова - в начале)."""

    vowels: List[str]
    consonants: List[str]
    lexicon: List[str]
    question: float = 0.25

    def text(self, words: int, rng: np.random.Generator, exclaim: float = 0.1) -> str:
        """Сгенерировать «текст» из ~words слов: фразы по 2-8 слов, запятые, точки, вопросы."""
        zipf = 1.0 / np.arange(1, len(self.lexicon) + 1) ** 1.05
        zipf /= zipf.sum()
        out: List[str] = []
        left = int(words)
        while left > 0:
            n = int(min(left, rng.integers(2, 9)))
            ws = [self.lexicon[i] for i in rng.choice(len(self.lexicon), n, p=zipf)]
            if n >= 5 and rng.random() < 0.45:
                k = int(rng.integers(2, n - 1))
                ws[k - 1] += ","
            r = rng.random()
            end = "?" if r < self.question else ("!" if r < self.question + exclaim else ".")
            out.append(" ".join(ws) + end)
            left -= n
        return " ".join(out)


_COMMON_C = ["t", "n", "k", "m", "s", "l", "r", "d", "p", "v", "b", "g", "h", "S", "j", "z", "w", "f"]
_C_WEIGHT = np.array([9, 9, 8, 7, 7, 7, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2], dtype=float)


def language(lang: int = 0) -> Language:
    """Язык по номеру: один и тот же lang - тот же набор звуков и словарь."""
    r = rng_from([int(lang), 7_771])
    vowels = ["a", "i", "u"] + list(r.choice(["e", "o", "y"], int(r.integers(1, 4)), replace=False))
    nc = int(r.integers(8, 14))
    cons = list(r.choice(_COMMON_C, nc, replace=False, p=_C_WEIGHT / _C_WEIGHT.sum()))
    clusters = [c for c in cons if c in "pbtkgdfv"] and [c for c in cons if c in "lr"]
    w_cv, w_cvc, w_v, w_ccv = 0.6, r.uniform(0.1, 0.35), r.uniform(0.05, 0.2), (0.1 if clusters else 0.0)
    shapes = np.array([w_cv, w_cvc, w_v, w_ccv])
    shapes /= shapes.sum()

    def syl() -> str:
        k = int(r.choice(4, p=shapes))
        v = str(r.choice(vowels))
        c1 = str(r.choice(cons))
        if k == 0:
            return c1 + v
        if k == 1:
            return c1 + v + str(r.choice([c for c in cons if c in "nmlrskt"] or cons))
        if k == 2:
            return v
        return str(r.choice([c for c in cons if c in "pbtkgdfv"])) + str(r.choice([c for c in cons if c in "lr"])) + v

    lex: List[str] = []
    seen = set()
    while len(lex) < 60:
        n = 1 if len(lex) < 8 else int(r.choice([1, 2, 2, 3, 3, 4]))  # частые слова короткие
        w = "".join(syl() for _ in range(n)).replace("S", "sh")
        if w not in seen:
            seen.add(w)
            lex.append(w)
    return Language(vowels, cons, lex, question=float(r.uniform(0.15, 0.35)))


# --------------------------------------------------------------------------- сегменты
@dataclass
class _Seg:
    dur: float
    F: Optional[Tuple[float, ...]]  # цели F1..F3(4); None - взять от соседей
    av: float = 0.0  # громкость голоса
    ah: float = 0.0  # придыхание через тракт
    af: float = 0.0  # шум (фрикация/взрыв) параллельно
    fc: float = 3000.0
    fq: float = 1.0
    bw: float = 1.0  # множитель полос (носовые - шире)
    vowel: bool = False
    accent: float = 0.0  # полутоны ударного подъёма в центре
    f0: Optional[float] = None  # абсолютная высота (пение)
    kind: str = ""  # closure|burst|asp|fric|h|nasal|liquid|vowel|release|pause - для склейки и тестов
    av_end: Optional[float] = None  # если задано - голос плавно (экспоненциально) уходит от av к av_end


def _cons_segs(c: str, rate: float, clarity: float, rng, next_v: Optional[Tuple], crisp: float = 0.0) -> List[_Seg]:
    spec = CONSONANTS[c]
    d = spec.dur * rng.uniform(0.85, 1.15) / rate * (0.6 + 0.4 * clarity)
    loc = None if spec.loc is None else tuple(spec.loc) + (3400.0,)
    fc, fq = spec.noise
    k = (0.35 + 0.65 * clarity) * (1 + 1.2 * crisp)
    # Шумы согласных тихие и мягкие: громкий короткий взрыв и шипение между словами слышатся как «тс», «пс»
    # (так оценил слушатель). Смычка тоже короче: голос не должен рваться посреди слова.
    if spec.kind == "stop":
        segs = [_Seg(d * 0.8 * (1 + 0.3 * crisp), loc, av=0.15 if spec.voiced else 0.0, kind="closure")]  # смычка
        segs.append(_Seg(0.015, loc, af=(0.16 if spec.voiced else 0.3) * k, fc=fc, fq=fq,
                         av=0.35 if spec.voiced else 0.0, kind="burst"))  # взрыв
        if not spec.voiced:
            segs.append(_Seg(0.03 / rate, next_v, ah=0.2 * k, kind="asp"))  # придыхание
        return segs
    if spec.kind == "fric":
        amp = FRIC_AMP.get(c, 0.5) * k
        return [_Seg(d * (1 + 0.25 * crisp), loc, af=amp, fc=fc, fq=fq, av=0.45 if spec.voiced else 0.0, kind="fric")]
    if crisp > 0 and c in ("r", "r'"):   # русское «р» дрожит: голос прерывается 1-2 ударами кончика языка
        taps = 2 if rng.random() < 0.5 else 1
        part = d / (2 * taps + 1)
        segs = [_Seg(part * 1.2, loc, av=0.8, kind="liquid")]
        for _ in range(taps):
            segs += [_Seg(part * 0.8, loc, av=0.8 * (1 - 0.75 * crisp), kind="liquid"),
                     _Seg(part, loc, av=0.8, kind="liquid")]
        return segs
    if spec.kind == "asp":
        return [_Seg(d, next_v, ah=0.3 * k, kind="h")]
    if spec.kind == "nasal":
        return [_Seg(d, loc, av=0.55, bw=2.2, kind="nasal")]
    return [_Seg(d, loc, av=0.8, kind="liquid")]  # плавные и глайды


_OBSTRUENT = ("closure", "fric", "h")
FRIC_RISE = 0.07
FRIC_PRE = 0.035  # из них в хвосте предыдущего звука
"""Нарастание шума щелевых (с): с, ш, ф, з, в. Короче ~0.03 с - слышно «ц/тс» вместо «с» (отзыв слушателя)."""


def _unrelease(segs: List[_Seg]) -> List[_Seg]:
    """Смычная перед другой шумной согласной или паузой не взрывается (как в живой речи: «ко[т] сидит»):
    взрыв и придыхание убираются, смычка удлиняется на их длину."""
    out: List[_Seg] = []
    i = 0
    while i < len(segs):
        s = segs[i]
        if s.kind == "burst":
            j = i + 1 + (i + 1 < len(segs) and segs[i + 1].kind == "asp")
            nxt = segs[j] if j < len(segs) else None
            if nxt is None or nxt.kind in _OBSTRUENT + ("pause",):
                if out and out[-1].kind == "closure":
                    out[-1].dur += sum(x.dur for x in segs[i:j])
                i = j
                continue
        out.append(s)
        i += 1
    return out


def _phrase_segs(ph: _Phrase, mood: Mood, rng, last: bool) -> List[_Seg]:
    segs: List[_Seg] = []
    syls = [s for w in ph.words for s in w]
    for i, s in enumerate(syls):
        F = VOWELS[s.vowel]
        Fv = tuple(SCHWA[j] + mood.clarity * (F[j] - SCHWA[j]) for j in range(4))
        for c in s.onset:
            segs += _cons_segs(c, mood.rate, mood.clarity, rng, Fv, mood.crisp)
        final = i == len(syls) - 1
        cr = mood.crisp      # чёткая дикция: ударный слог длиннее и выше, безударные короче и тише
        vd = (0.15 * (1 + 0.5 * cr) if s.stress else 0.1 * (1 - 0.25 * cr)) * rng.uniform(0.85, 1.2) / mood.rate
        if final:
            vd *= 1.6
        acc = mood.accent * (1 + 1.5 * cr) * (1.0 if s.stress else 0.15) * rng.uniform(0.7, 1.2)
        segs.append(_Seg(vd, Fv, av=mood.energy * (1.0 if s.stress else 0.82 - 0.25 * cr), vowel=True, accent=acc))
        for c in s.coda:
            segs += _cons_segs(c, mood.rate, mood.clarity, rng, Fv, mood.crisp)
    segs = _unrelease(segs)
    if segs and segs[-1].av > 0:  # конец фразы на гласной/сонорной: голос затухает, а не обрывается
        lv = segs[-1]
        segs.append(_Seg(0.09 / mood.rate, lv.F, av=lv.av, av_end=0.0, bw=lv.bw, kind="release"))
    return segs


# --------------------------------------------------------------------------- синтез
def _glottal(f0: np.ndarray, oq: float, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Поток через щель по Розенбергу и его производная (с излучением губ) для кривой f0."""
    ph = np.cumsum(f0) / SR + rng.random()
    ph -= np.floor(ph)
    tp, tn = oq * 0.66, oq * 0.34
    flow = np.where(ph < tp, 0.5 * (1 - np.cos(np.pi * ph / tp)),
                    np.where(ph < tp + tn, np.cos(0.5 * np.pi * (ph - tp) / tn), 0.0))
    return flow, np.diff(flow, prepend=0.0)


def _curve(seg_t: np.ndarray, seg_v: np.ndarray, n: int) -> np.ndarray:
    return np.interp(np.arange(n), seg_t, seg_v) if len(seg_t) else np.zeros(n)


def _render(segs: List[_Seg], vt: VoiceType, mood: Mood, rng, f0_curve: Optional[np.ndarray] = None,
            singer: float = 0.0) -> Signal:
    """Сегменты -> моно сигнал: источник, каскад формант, параллельный шум."""
    lens = np.array([max(int(round(s.dur * SR)), 1) for s in segs])
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    n = int(lens.sum())
    dur = n / SR
    # --- форманты: цели в устойчивой части гласной и в середине согласной, между ними - интерполяция
    pts_t: List[float] = []
    pts_v: List[Tuple[float, ...]] = []
    for s, a, ln in zip(segs, starts, lens):
        if s.F is None:
            continue
        if s.vowel:
            pts_t += [a + 0.3 * ln, a + 0.7 * ln]
            pts_v += [s.F, s.F]
        else:
            pts_t.append(a + 0.5 * ln)
            pts_v.append(s.F)
    if not pts_t:
        pts_t, pts_v = [0.0], [SCHWA]
    P = np.array([tuple(v[:4]) + (4500.0,) for v in pts_v], dtype=float)
    sm = max(int(0.018 * (1 - 0.5 * mood.crisp) * SR), 1)
    F = [uniform_filter1d(_curve(np.array(pts_t), P[:, k], n), sm, mode="nearest") * vt.fscale for k in range(5)]
    rep = np.repeat(np.arange(len(segs)), lens)

    def per(name: str, smooth: float) -> np.ndarray:
        v = np.array([getattr(s, name) for s in segs], dtype=float)[rep]
        if name == "av":  # затухания: экспонента от av к av_end, к концу сегмента ровно av_end
            for s, a, ln in zip(segs, starts, lens):
                if s.av_end is not None:
                    x = np.arange(ln) / ln
                    g = (np.exp(-4.0 * x) - np.exp(-4.0)) / (1 - np.exp(-4.0))
                    v[a:a + ln] = s.av_end + (s.av - s.av_end) * g
        if name == "af":  # щелевые нарастают медленно: шум, выходящий на полную громкость за ~15 мс, слух
            for i, (s, a, ln) in enumerate(zip(segs, starts, lens)):  # принимает за «тс» (так отличают с от ц)
                if s.kind == "fric":
                    # шум начинается ещё в хвосте предыдущего звука (как в живой речи), поэтому нарастание
                    # длинное, а сам звук не растягивается
                    pre = min(int(FRIC_PRE * SR), lens[i - 1] // 2) if i and segs[i - 1].kind != "fric" else 0
                    r = min(int(FRIC_RISE * SR) - pre, int(ln * 0.6))
                    tot = pre + max(r, 0)
                    if tot > 0:
                        v[a - pre:a] = s.af
                        v[a - pre:a + tot - pre] *= np.sin(0.5 * np.pi * np.arange(tot) / tot) ** 2
                        fc_arr[a - pre:a], fq_arr[a - pre:a] = s.fc, s.fq
                    f = min(int(0.03 * SR), int(ln * 0.3))
                    v[a + ln - f:a + ln] *= np.cos(0.5 * np.pi * np.arange(f) / max(f, 1)) ** 2
        k = max(int(smooth * SR), 1)
        return uniform_filter1d(uniform_filter1d(v, k, mode="nearest"), k, mode="nearest")

    # сглаживание огибающих: два прохода ящиком = треугольник ~2k; короче - шум и голос «рвутся» («тс», «пс»)
    fc_arr = np.array([s.fc for s in segs])[rep]
    fq_arr = np.array([s.fq for s in segs])[rep]
    # чёткая дикция: огибающие резче - пауза смычки перед п/т/к не заплывает голосом (главный признак смычных)
    sh = 1 - 0.6 * mood.crisp
    av, ah, af = per("av", 0.01 * sh), per("ah", 0.01 * sh), per("af", 0.008 * sh)
    bw = per("bw", 0.01)
    fc, fq = fc_arr, fq_arr
    # --- высота
    if f0_curve is None:
        f0_curve = np.full(n, vt.f0 * mood.pitch)
    trem = vt.tremor + mood.tremor
    f0 = f0_curve * (1 + vt.jitter * env.drift(dur, 35.0, rng)) * (1 + 0.012 * env.drift(dur, 0.8, rng))
    if trem > 0:
        f0 *= 1 + 0.025 * trem * env.lfo(dur, 5.5 + rng.uniform(-0.5, 0.5), phase=rng.random())
    oq = float(np.clip(vt.oq + mood.oq, 0.35, 0.8))
    flow, src = _glottal(f0, oq, rng)
    if vt.sub > 0:  # субгармоника: каждый второй период громче - хрип
        flow2, src2 = _glottal(f0 / 2, oq, rng)
        src = src + vt.sub * 0.6 * src2
    src = src / (np.sqrt(np.mean(src ** 2)) + 1e-12)
    src *= 1 + vt.shimmer * 2 * env.drift(dur, 40.0, rng)
    nz = osc.noise(dur, "white", rng)[:n]
    asp = filt(nz, "highpass", 400)
    breath = min(vt.breath + mood.breath, 0.9)
    # дыхание в голосе пульсирует с периодом (щель открыта/закрыта), придыхание и шёпот - ровный шум
    exc = src * av * (1 - 0.5 * breath) + asp * (0.5 * breath * av * (0.35 + 0.65 * flow) + 1.6 * ah)
    if singer > 0:  # певческая форманта: сгущение F3-F5 около 3 кГц
        F[2] = F[2] + singer * (2800 * vt.fscale - F[2]) * 0.5
        F[3] = F[3] + singer * (3200 * vt.fscale - F[3]) * 0.5
    # F1 не ниже основного тона (иначе высокие ноты «пропадают»; так делают и певцы)
    F[0] = np.maximum(F[0], f0 * 1.08)
    y = exc
    for k in range(5):
        q = np.clip(F[k] / (_BW[k] * (bw if k > 0 else 1.0 + 0.3 * (bw - 1))), 0.5, 40.0)
        y = filt(y, "lowpass", np.minimum(F[k], SR * 0.45), q=q, block=64)
    y = y / (np.sqrt(np.mean(y[av > 0.5] ** 2)) + 1e-12 if np.any(av > 0.5) else np.sqrt(np.mean(y ** 2)) + 1e-12)
    # шум согласных: полосовой с поправкой на ширину полосы (громкость не зависит от Q)
    fric = filt(osc.noise(dur, "white", rng)[:n], "bandpass", fc, q=fq, block=64)
    fric = fric / np.sqrt(np.clip((fc / fq) / (SR / 2), 1e-3, 1.0))
    # шум не ярче голоса: каскад формант срезает голос выше ~F5, и шум до 20 кГц звучал отдельным «тс»
    # поверх тусклого голоса (за стеной, где верх срезан у обоих, «тс» не было)
    # при чёткой дикции голос ярче (highshelf в speak), и шум можно открыть до ~10 кГц: у «с» энергия на 4-8 кГц,
    # без неё «с» и «ш» сливаются
    fric = filt(fric, "lowpass", min(5200.0 * vt.fscale * (1 + 0.9 * mood.crisp), SR * 0.45), q=0.6, order=2)
    out = y + 0.26 * af * fric
    return filt(out, "highpass", 70)


def _f0_speech(segs: List[_Seg], ends: List[Tuple[int, int, str]], base: float, mood: Mood, n: int,
               lens: np.ndarray) -> np.ndarray:
    """Интонация: понижение по фразе, ударные подъёмы, конец фразы вниз/вверх."""
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    st = np.zeros(n)
    for a, b, kind in ends:  # a..b - индексы сегментов фразы
        s0, s1 = starts[a], starts[b] + lens[b]
        st[s0:s1] += np.linspace(2.0, -2.0, s1 - s0) * mood.range * (1 + 0.5 * mood.crisp)
        vows = [i for i in range(a, b + 1) if segs[i].vowel]
        if not vows:
            continue
        lv = vows[-1]
        v0, v1 = starts[lv], starts[lv] + lens[lv]
        stressed = [i for i in vows if segs[i].accent > 0.5 * mood.accent]
        if mood.crisp > 0 and stressed and kind in ("quest", "end", "excl"):
            # русская интонация: вопрос - резкий подъём на ударном слоге и спад после него (ИК-3);
            # утверждение - падение на последнем ударном (ИК-1), восклицание - выше и круче (ИК-2)
            ls = stressed[-1]
            u0, u1 = starts[ls], starts[ls] + lens[ls]
            amt = {"quest": 7.0, "end": -4.0, "excl": -5.5}[kind] * mood.crisp * max(mood.range, 0.6)
            st[u0:u1] += np.linspace(0, amt, u1 - u0) if kind != "quest" else amt * np.sin(
                0.5 * np.pi * np.linspace(0, 1, u1 - u0))
            tail_end = s1
            if kind == "quest":
                st[u1:tail_end] += np.linspace(amt, -1.0 * mood.crisp, tail_end - u1)
            else:
                st[u1:tail_end] += amt
            if kind == "excl":
                st[s0:u0] += 2.0 * mood.crisp
            continue
        if kind == "quest":
            st[v0:v1] += np.linspace(0, 6.5, v1 - v0) * max(mood.range, 0.6)
        elif kind in ("end", "excl"):
            st[v0:v1] += np.linspace(0, -3.0, v1 - v0) * max(mood.range, 0.5)
    for i, s in enumerate(segs):  # ударение: колокол на гласной
        if s.vowel and s.accent:
            a, ln = starts[i], lens[i]
            w = np.hanning(ln + 2)[1:-1]
            st[a:a + ln] += s.accent * w
            st[a + ln: a + ln + ln // 2] += s.accent * 0.5 * np.linspace(1, 0, len(st[a + ln: a + ln + ln // 2]))
    st = uniform_filter1d(st, max(int(0.03 * SR), 1), mode="nearest")
    return base * 2 ** (st / 12)


def _post(x: Signal, rng, muffle: float, room: float, peak: Optional[float]) -> Signal:
    if muffle > 0:  # за стеной / под водой: срез верха
        x = filt(x, "lowpass", 8000 * (1 - muffle) ** 2 + 700, q=0.6, order=2)
    if room > 0:
        x = reverb(x, rt60=0.4 + 2.2 * room, damp=5000, mix=0.12 + 0.35 * room, seed=int(rng.integers(1 << 30)))
    x = fade(dc_block(x), 0.01, 0.06)
    return x if peak is None else normalize(x, peak)


def _check(voice: Union[str, VoiceType], mood: Union[str, Mood]) -> Tuple[VoiceType, Mood]:
    if isinstance(voice, str):
        if voice not in VOICES:
            raise ValueError(f"voice: {' | '.join(VOICES)}")
        voice = VOICES[voice]
    if isinstance(mood, str):
        if mood not in MOODS:
            raise ValueError(f"mood: {' | '.join(MOODS)}")
        mood = MOODS[mood]
    return voice, mood


# --------------------------------------------------------------------------- речь
def speak(text: str, voice: Union[str, VoiceType] = "male", mood: Union[str, Mood] = "calm", seed: Seed = 0,
          pitch: float = 1.0, rate: float = 1.0, muffle: float = 0.0, room: float = 0.15,
          whisper: bool = False, peak: Optional[float] = -1.0, clear: float = 0.0) -> Signal:
    """Произнести «текст» латиницей (см. parse): ``speak("ka-li mo, tena ru?")`` -> моно сигнал 48 кГц.
    Русский текст читается по правилам (экспериментально, см. voice_ru): ``speak("Не открыв+ай дверь.")``,
    ударение - «+» перед ударной гласной.

    voice: male|female|child|old|creature (или свой VoiceType); mood: calm|angry|scared|sad|pray|mumble;
    pitch, rate - множители высоты и темпа; muffle 0..1 - «за стеной»; room 0..1 - помещение;
    whisper=True - шёпот (только шум дыхания через тракт); peak - нормализация пика (дБ), None - без неё.
    clear 0..1 - чёткая выразительная дикция: громче и резче согласные, меньше придыхания и комнаты, ярче,
    ударение длиннее и выше, интонация вопроса и утверждения на ударном слоге. 0 - прежний мягкий голос
    (хорош для неразборчивой речи и шёпота).
    """
    vt, md = _check(voice, mood)
    if pitch <= 0 or rate <= 0:
        raise ValueError("pitch и rate должны быть > 0")
    if not 0.0 <= clear <= 1.0:
        raise ValueError("clear: от 0 до 1")
    md = Mood(**{**md.__dict__, "rate": md.rate * rate})
    if clear > 0:
        md = Mood(**{**md.__dict__, "crisp": clear})
        vt = VoiceType(**{**vt.__dict__, "breath": vt.breath * (1 - 0.8 * clear), "oq": vt.oq - 0.1 * clear})
        room = room * (1 - 0.7 * clear)
    rng = rng_from(seed)
    if _CYR.search(text):          # русский текст: правила чтения, мягкость, ударение «+» (voice_ru.py)
        from .voice_ru import parse_ru
        phrases = parse_ru(text)
    else:
        phrases = parse(text)
    if not phrases:
        raise ValueError("в тексте нет слогов (нужны латинские или русские буквы)")
    segs: List[_Seg] = [_Seg(0.08, None, kind="pause")]
    ends: List[Tuple[int, int, str]] = []
    for k, ph in enumerate(phrases):
        a = len(segs)
        segs += _phrase_segs(ph, md, rng, k == len(phrases) - 1)
        ends.append((a, len(segs) - 1, ph.end))
        p = ph.pause * rng.uniform(0.8, 1.25) / md.rate
        rng.random()  # (был слышимый вдох между фразами: шипел «пс»; убран, ход rng сохранён)
        segs.append(_Seg(p if k < len(phrases) - 1 else 0.35, None, kind="pause"))
    if whisper:
        for s in segs:
            s.ah, s.av = max(s.ah, s.av * 0.9), 0.0
    lens = np.array([max(int(round(s.dur * SR)), 1) for s in segs])
    f0 = _f0_speech(segs, ends, vt.f0 * md.pitch * pitch, md, int(lens.sum()), lens)
    x = _render(segs, vt, md, rng, f0_curve=f0)
    if clear > 0:
        x = filt(x, "highshelf", 2500, gain_db=8 * clear)
    return _post(x, rng, muffle, room, peak)


def babble(seed: Seed = 0, dur: float = 6.0, lang: int = 0, voice: Union[str, VoiceType] = "male",
           mood: Union[str, Mood] = "calm", **kw) -> Signal:
    """Речь на выдуманном языке lang длиной около dur секунд (слова не разобрать, язык узнаваем)."""
    if dur <= 0:
        raise ValueError("dur должен быть > 0")
    rng = rng_from(seed)
    md = _check(voice, mood)[1]
    lg = language(lang)
    words = max(1, int(round(dur * 2.3 * md.rate * kw.get("rate", 1.0))))
    text = lg.text(words, rng, exclaim=0.35 if md is MOODS["angry"] else 0.08)
    return speak(text, voice=voice, mood=mood, seed=int(rng.integers(1 << 31)), **kw)


# --------------------------------------------------------------------------- пение
SING_LEAD = 0.25
"""Сколько секунд перед первой нотой отдаёт sing(): согласные звучат до доли, гласная - на долю."""

NoteSpec = Union[Tuple[float, float, Union[float, str]], Tuple[float, float, Union[float, str], float],
                 Tuple[float, float, Union[float, str], float, str]]


def _hz(p: Union[float, str]) -> float:
    from .music.theory import hz, midi
    if isinstance(p, str):
        return float(hz(midi(p)))
    return float(p)


def sing(notes: Sequence[NoteSpec], voice: Union[str, VoiceType] = "female", lang: int = 0,
         lyrics: Optional[Union[str, Sequence[str]]] = None, seed: Seed = 0, vibrato: float = 0.5,
         style: str = "folk", breath: float = 0.0, room: float = 0.0, peak: Optional[float] = -1.0) -> Signal:
    """Спеть мелодию. notes: (начало с, длительность с, высота[, сила 0..1[, слог]]), высота - Гц или имя ноты.

    Слоги: lyrics (строка «la-li mo ...» или список слогов) либо выдуманный язык lang; «a» - вокализ.
    style: folk (просто, с дыханием) | classical (вибрато шире, певческая форманта) | hum (с закрытым ртом,
    «м-м») | chant (ровно, без вибрато). Сигнал начинается за SING_LEAD с до первой ноты.
    """
    if not notes:
        raise ValueError("нужна хотя бы одна нота")
    if style not in ("folk", "classical", "hum", "chant"):
        raise ValueError("style: folk | classical | hum | chant")
    vt, _ = _check(voice, "calm")
    rng = rng_from(seed)
    ns = sorted([(float(n[0]), float(n[1]), _hz(n[2]), float(n[3]) if len(n) > 3 else 0.8,
                  n[4] if len(n) > 4 else None) for n in notes], key=lambda z: z[0])
    if any(d <= 0 or f <= 0 for _, d, f, _, _ in ns):
        raise ValueError("длительности и высоты нот должны быть > 0")
    # слоги
    if isinstance(lyrics, str):
        sy_text = re.findall(r"[A-Za-z]+", lyrics.replace("-", " "))
    elif lyrics is not None:
        sy_text = list(lyrics)
    else:
        lg = language(lang)
        words = lg.text(len(ns) + 8, rng).replace(",", " ").replace(".", " ").replace("?", " ").replace("!", " ")
        sy_text = [("".join(s.onset) + s.vowel + "".join(s.coda)) for w in words.split()
                   for s in _syllabify(_letters(w))]
    sy = []
    for i in range(len(ns)):
        txt = ns[i][4] or (sy_text[i % len(sy_text)] if sy_text else "a")
        parsed = _syllabify(_letters(txt)) or [_Syl([], "a", [])]
        sy.append(parsed[0])
    md = Mood(clarity=0.85 if style != "hum" else 0.2, breath=breath + (0.1 if style == "folk" else 0.0))
    segs: List[_Seg] = []
    t = -SING_LEAD
    f0_pts: List[Tuple[float, float]] = []
    spans: List[Tuple[float, float, float]] = []  # (начало, конец звучания с затуханием, длительность ноты)
    for i, (st, d, f, vel, _) in enumerate(ns):
        s = sy[i]
        F = VOWELS[s.vowel]
        Fv = tuple(SCHWA[j] + md.clarity * (F[j] - SCHWA[j]) for j in range(4))
        on: List[_Seg] = []
        for c in s.onset:
            on += _cons_segs(c, 1.6, md.clarity, rng, Fv)
        if style == "hum":
            on = [_Seg(0.05, CONSONANTS["m"].loc + (3400.0,), av=0.6, bw=2.2)]
        on_d = sum(x.dur for x in on)
        gap = st - on_d - t
        if gap > 0:  # пауза (без слышимого вдоха: шипение между фразами слышалось как «пс»)
            segs.append(_Seg(gap, None, kind="pause"))
        elif gap < 0 and segs:  # не хватает места: укоротить предыдущее затухание или гласную
            for prev in reversed(segs):
                if prev.vowel or prev.kind == "release":
                    prev.dur = max(prev.dur + gap, 0.03)
                    break
        segs += on
        last = i + 1 == len(ns)
        end_next = ns[i + 1][0] if not last else st + d
        coda: List[_Seg] = []
        for c in s.coda:
            coda += _cons_segs(c, 1.6, md.clarity, rng, Fv)
        legato = not last and end_next - (st + d) < 0.08
        if style == "hum":
            Fn, av, bw = CONSONANTS["m"].loc + (3400.0,), 0.75 * (0.5 + 0.5 * vel), 2.2
        else:
            Fn, av, bw = Fv, 0.55 + 0.5 * vel, 1.0
        if legato:
            vd = min(max(end_next - st, 0.05), max(end_next - st - 0.01, 0.05))
            segs.append(_Seg(vd, Fn, av=av, bw=bw, vowel=True, kind="vowel"))
            segs += coda
            t = st + vd + sum(x.dur for x in coda)
            end = st + d
        else:
            # конец фразы или пауза: певец не обрывает звук, а отпускает его - голос затухает на гласной
            # (финальная согласная не поётся), к последней ноте - долго, как хор
            rest = 1.0 if last else end_next - (st + d)
            rel_in = min(0.2 * d, 0.25)
            tail = 1.1 if last else float(np.clip(0.6 * rest - 0.1, 0.0, 0.6))
            vd = max(d - rel_in, 0.05)
            rel = max(rel_in + tail, 0.08)
            segs.append(_Seg(vd, Fn, av=av, bw=bw, vowel=True, kind="vowel"))
            segs.append(_Seg(rel, Fn, av=av, av_end=0.0, bw=bw, kind="release"))
            t = st + vd + rel
            end = t
            f0_pts.append((st + d, f))
            f = f * 2 ** (-0.3 / 12)  # высота чуть проседает на выдохе
        f0_pts += [(st, ns[i][2]), (end, f)]
        spans.append((st, end, d))
    segs.append(_Seg(0.3, None, kind="pause"))
    lens = np.array([max(int(round(s.dur * SR)), 1) for s in segs])
    n = int(lens.sum())
    tt = np.arange(n) / SR - SING_LEAD
    f0_pts.sort(key=lambda p: p[0])
    pt = np.array([p[0] for p in f0_pts])
    lf = np.log2([p[1] for p in f0_pts])
    f0 = 2 ** np.interp(tt, pt, lf)
    # портаменто: сглаживание в логарифме ~70 мс, небольшой «подъезд» снизу к каждой ноте
    f0 = 2 ** uniform_filter1d(np.log2(f0), max(int(0.07 * SR), 1), mode="nearest")
    vib = np.zeros(n)
    depth = {"folk": 0.35, "classical": 0.7, "hum": 0.25, "chant": 0.0}[style] * vibrato
    if depth > 0:
        for st, end, d in spans:  # вибрато вступает через ~0.25 с, только на длинных нотах, тянется в затухание
            a, b = int((st + SING_LEAD) * SR), min(int((end + SING_LEAD) * SR), n)
            if d < 0.35 or b <= a:
                continue
            tn = np.arange(b - a) / SR
            ramp = np.clip((tn - 0.22) / 0.35, 0, 1)
            vib[a:b] += depth * ramp * np.sin(2 * np.pi * rng.uniform(5.0, 5.9) * tn + rng.random() * 6.3)
    f0 = f0 * 2 ** (vib / 12)
    x = _render(segs, vt, md, rng, f0_curve=f0, singer=1.0 if style == "classical" else 0.0)
    x = fade(dc_block(x), 0.005, 0.12)
    if room > 0:
        x = reverb(x, rt60=0.5 + 2.5 * room, damp=5000, mix=0.15 + 0.35 * room, seed=int(rng.integers(1 << 30)))
    return x if peak is None else normalize(x, peak)
