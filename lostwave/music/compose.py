"""Композиция от seed: мотив -> развитие -> фразы A A' B каденция, гармония, стили.

Общая мелодическая логика (используется всеми стилями):
  1. ``make_motif`` - ритм из ячеек + ступени случайным блужданием (в основном ходы на секунду);
  2. развитие: ``transpose``, ``invert``, ``fragment``, ``vary_rhythm`` (и повтор как есть);
  3. ``melody`` раскладывает план фраз A A' B cad по тактам, сильные доли притягивает
     к аккордовым тонам текущего аккорда, держит диапазон, по желанию вставляет помеченные
     «неправильные» ноты (Note.wrong=True).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core import Seed, rng_from
from .sequencer import Note, Song
from .theory import Scale, euclid, progression, voice_lead


# ================================================================= мотивы
@dataclass(frozen=True)
class MNote:
    """Нота мотива: t и dur в долях от начала мотива, deg - ступень относительно тоники."""

    t: float
    dur: float
    deg: int


Motif = List[MNote]

_CELLS = {
    4: [(1.0,), (0.5, 0.5), (1.5, 0.5), (2.0,), (0.75, 0.25), (1.0, 1.0), (3.0, 1.0), (0.5, 0.5, 1.0)],
    3: [(1.0,), (0.5, 0.5), (1.5, 0.5), (2.0,), (1.0, 0.5, 0.5), (3.0,), (2.0, 1.0)],
}
_STEPS = (-1, 1, -2, 2, 0, 3, -3, 4, -4)
_STEP_W = np.array([5, 5, 2.5, 2.5, 1.2, 0.8, 0.8, 0.3, 0.3])


def make_motif(rng: Seed, beats: float, beats_per_bar: int = 4, density: float = 0.6,
               lo: int = -3, hi: int = 7) -> Motif:
    """Случайный мотив длиной beats долей. density 0..1: выше - больше коротких нот.

    Ритм собирается из ячеек (чётные/трёхдольные), высоты - блуждание по ступеням с
    преобладанием поступенного движения; последняя нота удлиняется (дыхание фразы).
    """
    r = rng_from(rng)
    cells = _CELLS[3 if beats_per_bar % 3 == 0 else 4]
    durs: List[float] = []
    t = 0.0
    while t < beats - 1e-9:
        fit = [c for c in cells if sum(c) <= beats - t + 1e-9]
        if not fit:
            durs.append(beats - t)
            break
        w = np.array([len(c) ** (2 * density) / sum(c) ** (1 - density) for c in fit])
        c = fit[int(r.choice(len(fit), p=w / w.sum()))]
        durs.extend(c)
        t += sum(c)
    deg = int(r.choice([0, 2, 4]))
    out: Motif = []
    t = 0.0
    for d in durs:
        out.append(MNote(t, d, deg))
        t += d
        step = int(r.choice(_STEPS, p=_STEP_W / _STEP_W.sum()))
        deg = int(np.clip(deg + step, lo, hi))
    if len(out) > 2 and out[-1].dur < 1.0:  # короткий конец -> склеить с предпоследней (дыхание фразы)
        a, b = out[-2], out[-1]
        out[-2:] = [MNote(a.t, a.dur + b.dur, b.deg)]
    return out


def transpose(m: Motif, k: int) -> Motif:
    """Сдвинуть мотив на k ступеней."""
    return [replace(n, deg=n.deg + k) for n in m]


def invert(m: Motif, axis: Optional[int] = None) -> Motif:
    """Обращение: интервалы зеркально относительно axis (по умолчанию первая нота)."""
    a = m[0].deg if axis is None else axis
    return [replace(n, deg=2 * a - n.deg) for n in m]


def fragment(m: Motif, k: int = 1) -> Motif:
    """Фрагментация: первая половина мотива + она же, сдвинутая на k ступеней (секвенция)."""
    total = sum(n.dur for n in m)
    half = [n for n in m if n.t < total / 2 - 1e-9]
    span = total / 2
    head = [replace(n, dur=min(n.dur, span - n.t)) for n in half]
    return head + [replace(n, t=n.t + span, deg=n.deg + k) for n in head]


def vary_rhythm(m: Motif, rng: Seed) -> Motif:
    """Смена ритма: склеить две соседние ноты или раздробить длинную (сохраняя длину мотива)."""
    r = rng_from(rng)
    out = list(m)
    longs = [i for i, n in enumerate(out) if n.dur >= 1.0]
    if longs and (r.random() < 0.6 or len(out) < 3):
        i = int(r.choice(longs))
        n = out[i]
        h = n.dur / 2
        out[i: i + 1] = [replace(n, dur=h), replace(n, t=n.t + h, dur=h, deg=n.deg + int(r.choice([-1, 1])))]
    elif len(out) >= 2:
        i = int(r.integers(0, len(out) - 1))
        a, b = out[i], out[i + 1]
        out[i: i + 2] = [replace(a, dur=a.dur + b.dur)]
    return out


def develop(m: Motif, rng: Seed) -> Motif:
    """Случайное развитие: повтор, транспозиция, обращение, фрагментация или смена ритма."""
    r = rng_from(rng)
    op = int(r.integers(0, 5))
    if op == 0:
        return list(m)
    if op == 1:
        return transpose(m, int(r.choice([-2, -1, 1, 2])))
    if op == 2:
        return invert(m)
    if op == 3:
        return fragment(m, int(r.choice([-1, 1])))
    return vary_rhythm(m, r)


# ================================================================= мелодия
def _strong_beats(bpb: int) -> Tuple[float, ...]:
    """Сильные доли такта: 3/4 -> только первая, чётный размер -> первая и середина."""
    return (0.0, bpb / 2) if bpb % 2 == 0 else (0.0,)


def _fit_range(p: int, lo: int, hi: int) -> int:
    while p > hi:
        p -= 12
    while p < lo:
        p += 12
    return p


def melody(scale: Scale, chords: Sequence[int], bars: int, bpb: int, rng: Seed, octave: int = 5,
           motif_bars: int = 1, density: float = 0.55, rng_range: Tuple[int, int] = (62, 86),
           wrong_prob: float = 0.0, vel: float = 0.7, kind: str = "triad",
           plan: Sequence[str] = ("A", "A'", "B", "cad")) -> List[Note]:
    """Мелодия по плану фраз (A, A' развитие A, B контраст, cad - каденция на тонику).

    chords - ступень аккорда для каждого такта (длина >= bars). Сильные доли притягиваются к
    аккордовым тонам, высоты держатся в rng_range (MIDI). wrong_prob - доля «неправильных» нот
    на слабых долях (полутон мимо гаммы, помечаются wrong=True).
    """
    r = rng_from(rng)
    lo, hi = rng_range
    unit = max(1, int(motif_bars))
    beats_u = unit * bpb
    a = make_motif(r, beats_u, bpb, density)
    a2 = develop(a, r)
    b = develop(invert(a) if r.random() < 0.5 else make_motif(r, beats_u, bpb, density * 0.8), r)
    head = [n for n in a if n.t < beats_u / 2 - 1e-9]
    cad = [replace(n, dur=min(n.dur, beats_u / 2 - n.t)) for n in head] + [MNote(beats_u / 2, beats_u / 2, 0)]
    library = {"A": a, "A'": a2, "B": b, "cad": cad}
    units = (bars + unit - 1) // unit
    labels = [plan[i % len(plan)] for i in range(units)]
    if units >= 2:
        labels[-1] = "cad"
    strong = _strong_beats(bpb)
    notes: List[Note] = []
    prev = None
    for ui, lab in enumerate(labels):
        start = ui * beats_u
        for mn in library[lab]:
            t = start + mn.t
            bar = int(t // bpb)
            if bar >= bars:
                break
            pitch = scale.note(mn.deg, octave)
            pos = round(t - bar * bpb, 6)
            ch = chords[bar % len(chords)]
            if pos in strong or lab == "cad" and mn is library["cad"][-1]:
                pitch = scale.nearest(pitch, scale.chord_pcs(ch, kind))
            pitch = _fit_range(pitch, lo, hi)
            if prev is not None and abs(pitch - prev) > 9:  # сгладить большие скачки
                alt = pitch - 12 if pitch > prev else pitch + 12
                if lo <= alt <= hi:
                    pitch = alt
            v = vel * (1.12 if pos in strong else 0.92) * r.uniform(0.92, 1.05)
            wrong = False
            if wrong_prob > 0 and pos not in strong and mn.dur <= 1.0 and r.random() < wrong_prob:
                for d in r.permutation([-1, 1]):
                    if not scale.contains(pitch + int(d)):
                        pitch, wrong = pitch + int(d), True
                        break
            dur = min(mn.dur, bars * bpb - t)
            notes.append(Note(t, dur, int(pitch), float(min(v, 1.0)), {}, wrong))
            prev = pitch
    return notes


# ------------------------------------------------------------- колыбельная
# Прогрессии по 4 такта (ступени, по аккорду на такт). Вопрос заканчивается на v (полукаденция),
# ответ повторяет начало вопроса и закрывается v -> i; середина (B) уходит в III/VI.
_LULL_ANTE = ((0, 3, 0, 4), (0, 5, 3, 4), (0, 2, 3, 4), (0, 6, 2, 4), (0, 3, 6, 4))
_LULL_B = ((2, 5, 3, 4), (5, 2, 3, 4), (3, 0, 5, 4), (5, 3, 2, 4))
_LULL_RHYTHMS = ((2.0, 1.0), (1.0, 1.0, 1.0), (1.5, 0.5, 1.0), (1.0, 2.0), (2.0, 0.5, 0.5))
_LULL_RW = np.array([4.0, 3.0, 2.5, 1.0, 1.0])


def _chord_tone(scale: Scale, chord: int, ref: float, lo: int, hi: int, octave: int, rng) -> int:
    """Ступень-аккордовый тон аккорда chord, ближайшая к ref (в пределах MIDI-диапазона lo..hi)."""
    pcs = {(chord + k) % scale.size for k in (0, 2, 4)}
    best, cost = None, np.inf
    for d in range(int(ref) - 7, int(ref) + 8):
        if d % scale.size not in pcs or not lo <= scale.note(d, octave) <= hi:
            continue
        c = abs(d - ref) + 0.01 * rng.random()
        if c < cost:
            best, cost = d, c
    return int(ref if best is None else best)


def lullaby_melody(scale: Scale, bars: int, rng: Seed, octave: int = 5, rng_range: Tuple[int, int] = (64, 93),
                   vel: float = 0.75, wrong_prob: float = 0.0) -> Tuple[List[Note], List[int]]:
    """Простая колыбельная в 3/4: фразы по 4 такта «вопрос - ответ - середина - ответ».

    Сильная доля каждого такта - аккордовый тон (контур: подъём к 3-му такту, спад к каденции),
    слабые доли поступенно ведут к следующей опорной ноте. Ритм такта берётся из короткого словаря,
    1-й и 3-й такты фразы ритмически повторяют друг друга, последний такт фразы - долгая нота.
    Ответ повторяет первые два такта вопроса. Возвращает (ноты, аккорд-ступень на каждый такт).
    """
    r = rng_from(rng)
    lo, hi = rng_range
    ante = _LULL_ANTE[int(r.integers(len(_LULL_ANTE)))]
    mid = _LULL_B[int(r.integers(len(_LULL_B)))]
    cons = (ante[0], ante[1], 4, 0)
    pick = lambda: _LULL_RHYTHMS[int(r.choice(len(_LULL_RHYTHMS), p=_LULL_RW / _LULL_RW.sum()))]  # noqa: E731
    r1, r2 = pick(), pick()
    tone = lambda c, ref: _chord_tone(scale, c, ref, lo, hi, octave, r)  # noqa: E731

    a1 = tone(ante[0], float(r.choice([4, 2, 4])))
    a2 = tone(ante[1], a1 + 1)
    a3 = tone(ante[2], a2 + 2)
    sk_ante = [a1, a2, a3, tone(ante[3], a3 - 2)]
    sk_cons = [a1, a2, tone(cons[2], a2), 0 if abs(a2) <= abs(a2 - 7) else 7]
    m1 = tone(mid[0], a3 + 1)
    m2 = tone(mid[1], m1 + 1)
    m3 = tone(mid[2], m2 + 1)
    sk_mid = [m1, m2, m3, tone(mid[3], m3 - 2)]
    phrases = [(ante, sk_ante), (cons, sk_cons), (mid, sk_mid), (cons, sk_cons)]
    rhythm = [r1, r2, r1, (3.0,)]

    chords: List[int] = []
    skel: List[int] = []
    rhy: List[Tuple[float, ...]] = []
    for b in range(bars):
        ch, sk = phrases[(b // 4) % 4]
        chords.append(ch[b % 4])
        skel.append(sk[b % 4])
        rhy.append(rhythm[b % 4] if bars - b > 1 else (3.0,))
    if bars >= 2:
        chords[-1], skel[-1] = 0, sk_cons[-1]
    notes: List[Note] = []
    for b in range(bars):
        nxt = skel[(b + 1) % bars]
        start = skel[b]
        k = len(rhy[b])
        # слабые доли идут к ноте, соседней с опорной нотой следующего такта, и входят в неё шагом
        end = nxt - int(np.sign(nxt - start)) if nxt != start else nxt + 1
        if end == start:
            end = nxt + (nxt - start)
        t = float(b * 3)
        step = int(np.sign(end - start)) or 1
        prev_deg = None
        for j, d in enumerate(rhy[b]):
            cur = start if j == 0 else int(round(start + (end - start) * j / (k - 1)))
            if cur == prev_deg:                        # не повторять ноту: вспомогательная с другой стороны
                cur = prev_deg - step if j < k - 1 else prev_deg + step
            if j > 0 and d >= 1.5:                     # долгая нота на слабой доле - только аккордовый тон
                snap = _chord_tone(scale, chords[b], cur, lo, hi, octave, r)
                cur = snap if snap != prev_deg else _chord_tone(scale, chords[b], cur + 2 * step, lo, hi, octave, r)
            pitch = scale.note(cur, octave)
            if not lo <= pitch <= hi:
                cur = start
                pitch = scale.note(start, octave)
            prev_deg = cur
            wrong = False
            if wrong_prob > 0 and j > 0 and r.random() < wrong_prob:
                for dd in r.permutation([-1, 1]):
                    if not scale.contains(pitch + int(dd)):
                        pitch, wrong = pitch + int(dd), True
                        break
            v = vel * (1.08 if j == 0 else 0.84) * r.uniform(0.94, 1.04)
            notes.append(Note(t, d, int(pitch), float(min(v, 1.0)), {}, wrong))
            t += d
    return notes, chords


def chord_voicings(scale: Scale, chords: Sequence[int], kind: str = "triad",
                   rng_range: Tuple[int, int] = (50, 72)) -> List[List[int]]:
    """Аккорды по ступеням с плавным голосоведением в диапазоне rng_range."""
    out: List[List[int]] = []
    prev = None
    for d in chords:
        v = voice_lead(prev, scale.chord(d, kind, 3), *rng_range)
        out.append(v)
        prev = v
    return out


def _per_bar(prog: Sequence[int], bars: int, bars_per_chord: int) -> List[int]:
    return [prog[(b // bars_per_chord) % len(prog)] for b in range(bars)]


def _root(scale: Scale, deg: int, lo: int, hi: int) -> int:
    return _fit_range(scale.note(deg, 2), lo, hi)


# ================================================================= стили
STYLES: Dict[str, Callable[..., Song]] = {}
"""Генераторы стилей: f(seed, bars, bpm, key, scale, **kw) -> Song."""
STYLE_DEFAULTS: Dict[str, dict] = {}


def _style(defaults: dict):
    def deco(fn: Callable[..., Song]) -> Callable[..., Song]:
        STYLES[fn.__name__] = fn
        STYLE_DEFAULTS[fn.__name__] = defaults
        return fn
    return deco


def _song(name: str, seed: int, bars, bpm, key, scale, bpb: int, **kw) -> Song:
    d = STYLE_DEFAULTS[name]
    return Song(bpm=bpm or d["bpm"], bars=bars or d["bars"], beats_per_bar=bpb, seed=seed,
                key=key or d["key"], scale=scale or d["scale"], style=name, **kw)


@_style({"bpm": 56, "bars": 16, "key": "C#", "scale": "phrygian", "beats_per_bar": 4})
def dark_ambient(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None, key: Optional[str] = None,
                 scale: Optional[str] = None) -> Song:
    """Тёмный эмбиент: медленные пэды с голосоведением, суб, хоровые вздохи, редкие ноты
    фетрового пианино в высоком регистре, далёкий металл."""
    s = _song("dark_ambient", seed, bars, bpm, key, scale, 4, rt60=5.5, damp=3000, predelay=0.05)
    r = rng_from([seed, 1])
    sc, B, bpb = s.scale, s.bars, 4
    prog = progression(sc, max(2, (B + 1) // 2), r)
    chords = _per_bar(prog, B, 2)
    kinds = ["sus2", "add9", "triad", "cluster"]
    pad = s.track("pad", "pad", gain_db=-3, reverb_send=0.55, range=(48, 74), humanize=0.3)
    sub = s.track("sub", "sub", gain_db=-6, reverb_send=0.0, range=(25, 40))
    choir = s.track("choir", "choir", gain_db=-8, reverb_send=0.7, pan=-0.2, range=(55, 76))
    keys = s.track("piano", "felt_piano", gain_db=-7, reverb_send=0.75, pan=0.25, range=(66, 90), humanize=0.6)
    metal = s.track("metal", "drums", gain_db=-16, reverb_send=0.9, lp=2500, pan=0.4)
    prev = None
    for bar in range(0, B, 2):
        kind = kinds[int(r.integers(0, len(kinds)))]
        v = voice_lead(prev, sc.chord(chords[bar], kind, 3), 48, 74)
        prev = v
        span = min(2, B - bar) * bpb
        for p in v:
            pad.add(bar * bpb, span, p, 0.55 + 0.1 * r.random())
        sub.add(bar * bpb, span, _root(sc, chords[bar], 25, 40), 0.7)
        if r.random() < 0.6:
            choir.add(bar * bpb + r.choice([0, 1, 2]), span - 1, _fit_range(max(v) + 12, 55, 76), 0.5)
    mel = melody(sc, chords, B, bpb, r, octave=5, motif_bars=2, density=0.15, rng_range=(66, 90), vel=0.45)
    for i, n in enumerate(mel):
        if r.random() < 0.55 or i == len(mel) - 1:  # разрежённо: пустота важнее нот
            keys.notes.append(replace(n, dur=n.dur * 1.5))
    for bar in range(1, B, 4):
        metal.add(bar * bpb + float(r.choice([1.5, 2.5, 3.0])), 1, "clang", 0.4 + 0.3 * r.random())
    s.meta["progression"] = prog
    return s


@_style({"bpm": 84, "bars": 16, "key": "E", "scale": "minor", "beats_per_bar": 3})
def music_box_lullaby(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None,
                      key: Optional[str] = None, scale: Optional[str] = None, decay: float = 1.0,
                      wrong: float = 0.0) -> Song:
    """Колыбельная на музыкальной шкатулке (3/4): фразы «вопрос - ответ - середина - ответ»,
    аккомпанемент «бас-аккорд-аккорд». Шкатулка расстраивается по ходу песни (decay 0..1): у каждого
    язычка своя постоянная расстройка, как у старой гребёнки. wrong - доля помеченных «неправильных» нот."""
    s = _song("music_box_lullaby", seed, bars, bpm, key, scale, 3, rt60=2.8, damp=5000, predelay=0.02)
    r = rng_from([seed, 2])
    sc, B, bpb = s.scale, s.bars, 3
    box = s.track("melody", "music_box", gain_db=-2, reverb_send=0.35, pan=0.1, range=(64, 96), humanize=0.25)
    acc = s.track("accomp", "music_box", gain_db=-9, reverb_send=0.35, pan=-0.15, range=(45, 72), humanize=0.2)
    bed = s.track("pad", "strings", gain_db=-16, reverb_send=0.6, lp=3000, range=(48, 72))
    mel, prog = lullaby_melody(sc, B, r, octave=5, rng_range=(64, 96), vel=0.75, wrong_prob=wrong)
    total = B * bpb
    tine = r.normal(0, 1, 128)          # постоянная расстройка каждого язычка (по MIDI-номеру)
    for n in mel:
        prog_t = n.t / total
        det = float(tine[n.pitch] * (2 + 14 * decay * prog_t ** 1.5) + r.normal(0, 1))
        box.notes.append(replace(n, kw={"detune_cents": det, "ring": 1.0 - 0.3 * decay * prog_t}))
    voic = chord_voicings(sc, prog, "triad", (52, 72))
    for bar, v in enumerate(voic):
        root = _root(sc, prog[bar], 45, 57)
        prog_t = bar / B
        spread = 2 + 14 * decay * prog_t ** 1.5
        acc.add(bar * bpb, 1, root, 0.7, detune_cents=float(tine[root] * spread))
        for beat in (1, 2):
            for p in v[-2:]:
                acc.add(bar * bpb + beat, 1, p, 0.45, detune_cents=float(tine[p] * spread))
        if bar % 2 == 0:
            for p in v:
                bed.add(bar * bpb, min(2, B - bar) * bpb, p, 0.4)
    s.meta["progression"] = prog
    return s


@_style({"bpm": 104, "bars": 8, "key": "E", "scale": "phrygian", "beats_per_bar": 4})
def industrial_pulse(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None,
                     key: Optional[str] = None, scale: Optional[str] = None) -> Song:
    """Индустриальный пульс: эвклидовы ритмы бочки/металла/хэтов, пульсирующий бас на корне,
    перегруженные стабы на сильных долях, райзер перед концом петли."""
    s = _song("industrial_pulse", seed, bars, bpm, key, scale, 4, rt60=1.6, damp=3500, predelay=0.01, swing=0.12)
    r = rng_from([seed, 3])
    sc, B, bpb = s.scale, s.bars, 4
    prog = progression(sc, max(2, B // 2), r)
    chords = _per_bar(prog, B, 2)
    kick = s.track("kick", "drums", gain_db=-1, reverb_send=0.05)
    perc = s.track("metal", "drums", gain_db=-7, reverb_send=0.35, pan=0.3)
    hats = s.track("hats", "drums", gain_db=-11, reverb_send=0.1, pan=-0.25, humanize=0.4)
    snare = s.track("snare", "drums", gain_db=-4, reverb_send=0.25)
    bass = s.track("bass", "bass", gain_db=-4, reverb_send=0.05, range=(28, 60), lp=4000)
    stab = s.track("stab", "stab", gain_db=-9, reverb_send=0.45, range=(48, 76))
    k_pat = euclid(int(r.choice([5, 6, 7])), 16, int(r.integers(0, 3)))
    m_pat = euclid(int(r.choice([3, 5])), 16, int(r.integers(2, 6)))
    h_pat = euclid(int(r.choice([9, 11, 13])), 16)
    b_pat = euclid(int(r.choice([7, 9, 11])), 16, int(r.integers(0, 4)))
    for bar in range(B):
        t0 = bar * bpb
        k_pat_bar = k_pat if bar % 4 != 3 else euclid(sum(k_pat) + 1, 16)
        for i in range(16):
            t = t0 + i / 4
            if k_pat_bar[i] or i == 0:
                kick.add(t, 0.25, "kick", 0.95 if i % 4 == 0 else 0.75)
            if m_pat[i]:
                perc.add(t, 0.5, "industrial_hit" if i % 8 == 0 else "clang", 0.55 + 0.3 * r.random(),
                         pan=float(r.uniform(-0.6, 0.6)))
            if h_pat[i]:
                hats.add(t, 0.25, "hat_open" if i % 8 == 6 else "hat_closed", 0.6 if i % 2 else 0.4)
            if b_pat[i]:
                bass.add(t, 0.22, _root(sc, chords[bar], 28, 45) + (12 if i % 8 == 7 else 0),
                         0.85 if i % 4 == 0 else 0.65)
        for beat in (1, 3):
            snare.add(t0 + beat, 0.5, "snare", 0.85)
        if bar % 2 == 0:
            v = voice_lead(None, sc.chord(chords[bar], "power" if r.random() < 0.5 else "cluster", 3), 48, 76)
            for p in v:
                stab.add(t0, 0.5, p, 0.8)
                if r.random() < 0.5:
                    stab.add(t0 + 2.5, 0.25, p, 0.6)
    if B >= 2:
        perc.add((B - 1) * bpb, bpb, "riser", 0.7)
    s.meta["progression"] = prog
    return s


@_style({"bpm": 140, "bars": 8, "key": "D", "scale": "harmonic_minor", "beats_per_bar": 4})
def tension_chase(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None,
                  key: Optional[str] = None, scale: Optional[str] = None) -> Song:
    """Погоня/напряжение: остинато шестнадцатыми (щипок), томы по эвклиду, бэкбит, бас восьмыми,
    тянущиеся струнные с мотивом, стабы на смене аккорда, райзер в конце."""
    s = _song("tension_chase", seed, bars, bpm, key, scale, 4, rt60=2.0, damp=4500, predelay=0.015)
    r = rng_from([seed, 4])
    sc, B, bpb = s.scale, s.bars, 4
    prog = progression(sc, max(2, B // 2), r)
    chords = _per_bar(prog, B, 2)
    ost = s.track("ostinato", "pluck", gain_db=-6, reverb_send=0.2, pan=0.2, range=(50, 79), humanize=0.15)
    toms = s.track("toms", "drums", gain_db=-5, reverb_send=0.25, pan=-0.15)
    kit = s.track("kit", "drums", gain_db=-7, reverb_send=0.15)
    bass = s.track("bass", "bass", gain_db=-5, reverb_send=0.05, range=(28, 52))
    strg = s.track("strings", "strings", gain_db=-8, reverb_send=0.45, pan=-0.2, range=(57, 86))
    hits = s.track("hits", "stab", gain_db=-10, reverb_send=0.5, range=(45, 76))
    shape = [0, 0, 4, 0, 5, 0, 4, 2] if r.random() < 0.5 else [0, 4, 0, 5, 0, 4, 7, 4]
    t_pat = euclid(int(r.choice([5, 7])), 16, int(r.integers(0, 4)))
    t2_pat = euclid(3, 16, int(r.integers(4, 8)))
    for bar in range(B):
        t0 = bar * bpb
        root_deg = chords[bar]
        for i in range(16):
            t = t0 + i / 4
            deg = root_deg + shape[i % len(shape)]
            p = _fit_range(sc.note(deg, 3), 50, 79)
            ost.add(t, 0.2, p, 0.85 if i % 4 == 0 else 0.6)
            if t_pat[i]:
                toms.add(t, 0.5, "tom_low", 0.85)
            if t2_pat[i]:
                toms.add(t, 0.5, "tom_mid", 0.7)
            if i % 2 == 0:
                kit.add(t, 0.25, "hat_closed", 0.5 if i % 4 else 0.35, pan=0.35)
        kit.add(t0 + 1, 0.5, "snare", 0.9)
        kit.add(t0 + 3, 0.5, "snare", 0.9)
        if bar % 2 == 1:
            kit.add(t0 + 3.75, 0.25, "snare", 0.4)
        for i in range(8):
            bass.add(t0 + i / 2, 0.4, _root(sc, root_deg, 28, 45), 0.8 if i % 2 == 0 else 0.6)
        if bar % 2 == 0:
            for p in voice_lead(None, sc.chord(root_deg, "cluster", 3), 45, 76):
                hits.add(t0, 0.75, p, 0.85)
    mel = melody(sc, chords, B, bpb, r, octave=5, motif_bars=2, density=0.2, rng_range=(57, 86), vel=0.7)
    for n in mel:
        strg.notes.append(replace(n, dur=n.dur * 0.95))
    if B >= 2:
        kit.add((B - 1) * bpb, bpb, "riser", 0.75)
    s.meta["progression"] = prog
    return s


@_style({"bpm": 60, "bars": 16, "key": "F", "scale": "minor", "beats_per_bar": 4})
def piano_lament(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None,
                 key: Optional[str] = None, scale: Optional[str] = None) -> Song:
    """Плач на фортепиано с фетром: мелодия правой руки (A A' B cad), разложенные аккорды левой,
    струнные вступают во второй половине, виолончельный корень."""
    s = _song("piano_lament", seed, bars, bpm, key, scale, 4, rt60=3.2, damp=4000, predelay=0.03)
    r = rng_from([seed, 5])
    sc, B, bpb = s.scale, s.bars, 4
    prog = progression(sc, B, r)
    rh = s.track("piano_rh", "felt_piano", gain_db=-2, reverb_send=0.4, pan=0.1, range=(62, 86), humanize=0.6)
    lh = s.track("piano_lh", "felt_piano", gain_db=-6, reverb_send=0.4, pan=-0.1, range=(36, 64), humanize=0.5)
    strg = s.track("strings", "strings", gain_db=-11, reverb_send=0.55, range=(50, 76))
    cello = s.track("cello", "strings", gain_db=-10, reverb_send=0.45, range=(33, 52), lp=1800)
    mel = melody(sc, prog, B, bpb, r, octave=5, motif_bars=2, density=0.45, rng_range=(62, 86), vel=0.65)
    rh.notes.extend(mel)
    voic = chord_voicings(sc, prog, "triad", (50, 64))
    patt = [0, 2, 1, 2] if r.random() < 0.5 else [0, 1, 2, 1]
    for bar, v in enumerate(voic):
        t0 = bar * bpb
        root = _root(sc, prog[bar], 36, 50)
        lh.add(t0, 2.0, root, 0.6)
        for i in range(8):
            if i == 0:
                continue
            lh.add(t0 + i * 0.5, 0.9, v[patt[i % 4] % len(v)], 0.38 + 0.08 * (i % 2 == 0))
        if bar >= B // 2:
            for p in v:
                strg.add(t0, bpb, _fit_range(p + 12, 50, 76), 0.45)
            cello.add(t0, bpb, _fit_range(root, 33, 52), 0.55)
    s.meta["progression"] = prog
    return s


@_style({"bpm": 72, "bars": 40, "key": "A", "scale": "minor", "beats_per_bar": 4})
def ballad(seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None, key: Optional[str] = None,
           scale: Optional[str] = None) -> Song:
    """Мрачная баллада с голосом: вступление 4 такта, куплет 8, припев 8, куплет 8, припев 8, кода 4.
    Куплеты поют одну мелодию на разные слова, припев выше, с одинаковыми словами оба раза.
    Аккомпанемент: фортепиано (разложенные аккорды), в припеве струнные и виолончель, мягкий пульс.
    Голос добавляет compose (vocal=..., по умолчанию female)."""
    s = _song("ballad", seed, bars, bpm, key, scale, 4, rt60=2.8, damp=4500, predelay=0.03)
    r = rng_from([seed, 6])
    sc, B, bpb = s.scale, s.bars, 4
    plan = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("outro", 4)]
    verse_prog = progression(sc, 8, r)
    chorus_prog = [5, 2, 6, 0] * 2 if r.random() < 0.5 else [5, 3, 0, 4] * 2  # светлее: VI III VII i / VI iv i v
    verse_mel = melody(sc, verse_prog, 8, bpb, r, octave=5, motif_bars=2, density=0.5, rng_range=(62, 76), vel=0.6)
    chorus_mel = melody(sc, chorus_prog, 8, bpb, r, octave=5, motif_bars=2, density=0.55, rng_range=(66, 81),
                        vel=0.72)
    mel = s.track("melody", "felt_piano", gain_db=-4, reverb_send=0.4, pan=0.15, range=(60, 84), humanize=0.4)
    lh = s.track("piano", "felt_piano", gain_db=-6, reverb_send=0.4, pan=-0.1, range=(36, 66), humanize=0.5)
    strg = s.track("strings", "strings", gain_db=-12, reverb_send=0.55, range=(50, 78))
    cello = s.track("cello", "strings", gain_db=-10, reverb_send=0.45, range=(33, 52), lp=1800)
    kit = s.track("pulse", "drums", gain_db=-14, reverb_send=0.3)
    bar0 = 0
    sections = []
    for name, n in plan:
        n = min(n, B - bar0)
        if n <= 0:
            break
        sections.append((bar0, name, n))
        prog = chorus_prog if name == "chorus" else verse_prog
        if name in ("verse", "chorus"):
            src = chorus_mel if name == "chorus" else verse_mel
            for nt in src:
                if nt.t < n * bpb:
                    mel.notes.append(Note(nt.t + bar0 * bpb, nt.dur, nt.pitch, nt.vel))
        voic = chord_voicings(sc, prog, "triad", (50, 66))
        for b in range(n):
            t0 = (bar0 + b) * bpb
            deg = prog[b % len(prog)]
            v = voic[b % len(voic)]
            root = _root(sc, deg, 36, 50)
            soft = 0.75 if name in ("intro", "outro") else 1.0
            lh.add(t0, 2.0, root, 0.55 * soft)
            for i, p in enumerate([v[0], v[1 % len(v)], v[2 % len(v)], v[1 % len(v)]] * 2):
                if i:
                    lh.add(t0 + i * 0.5, 0.9, p, (0.34 + 0.06 * (i % 2 == 0)) * soft)
            if name == "chorus":
                for p in v:
                    strg.add(t0, bpb, _fit_range(p + 12, 50, 78), 0.5)
                cello.add(t0, bpb, _fit_range(root, 33, 52), 0.55)
                kit.add(t0, 0.5, "kick", 0.55)
                kit.add(t0 + 2, 0.3, "rim", 0.4)
            elif name == "verse" and bar0 >= 12:  # второй куплет: только виолончель
                cello.add(t0, bpb, _fit_range(root, 33, 52), 0.45)
        if name == "outro":
            lh.add((bar0 + n - 1) * bpb, bpb, _root(sc, 0, 36, 50), 0.5)
        bar0 += n
    s.meta["form"] = [p[0] for p in plan]
    s.meta["sections"] = sections
    return s


# ================================================================= вокал
VOCAL_RANGES: Dict[str, Tuple[int, int]] = {"female": (57, 77), "male": (45, 65), "child": (60, 79),
                                            "old": (45, 63), "creature": (36, 55)}
MELODY_TRACKS: Dict[str, str] = {"dark_ambient": "choir", "music_box_lullaby": "melody", "industrial_pulse": "stab",
                                 "tension_chase": "strings", "piano_lament": "piano_rh", "ballad": "melody"}


def _skyline(notes: Sequence[Note]) -> List[Note]:
    """Одноголосная линия: из одновременных нот - верхняя, длительности не залезают на следующую ноту."""
    by_t: Dict[float, Note] = {}
    for n in notes:
        if n.is_drum:
            continue
        k = round(n.t, 6)
        if k not in by_t or n.midi > by_t[k].midi:
            by_t[k] = n
    line = [by_t[k] for k in sorted(by_t)]
    out = []
    for i, n in enumerate(line):
        d = n.dur if i + 1 == len(line) else min(n.dur, line[i + 1].t - n.t)
        out.append(Note(n.t, max(d, 0.1), int(round(n.midi)), n.vel))
    return out


def lyric_lines(lang: int, rng, phrases: Sequence[tuple]) -> List[List[str]]:
    """Слоги для фраз: фразы с одинаковым ключом получают одинаковые слова (припев повторяется).
    Ключ - кортеж, последний элемент которого - высоты нот фразы (по ним считается число слогов)."""
    from ..voice import _letters, _syllabify, language
    lg = language(lang)
    pool: List[str] = []
    memo: Dict[Tuple[int, ...], List[str]] = {}
    out = []
    for ph in phrases:
        if ph in memo:
            out.append(memo[ph])
            continue
        need = len(ph[-1])
        while len(pool) < need:
            words = lg.text(12, rng).replace(",", " ").replace(".", " ").replace("?", " ").replace("!", " ")
            pool += ["".join(s.onset) + s.vowel + "".join(s.coda)
                     for w in words.split() for s in _syllabify(_letters(w))]
        line, pool = pool[:need], pool[need:]
        memo[ph] = line
        out.append(line)
    return out


def add_vocal(song: Song, source: str, singer: str = "female", style: str = "folk", lang: int = 0,
              gain_db: float = -2.0, duck_db: float = -6.0) -> None:
    """Добавить в песню трек «vocal»: голос поёт верхнюю линию трека source на слоги выдуманного языка lang.
    Мелодия переносится на октаву в диапазон голоса; исходный трек тише на duck_db."""
    if singer not in VOCAL_RANGES:
        raise ValueError(f"vocal: {' | '.join(VOCAL_RANGES)}")
    src = next((t for t in song.tracks if t.name == source), None)
    if src is None:
        raise ValueError(f"нет трека {source!r}")
    line = _skyline(src.notes)
    if not line:
        return
    lo, hi = VOCAL_RANGES[singer]
    med = float(np.median([n.midi for n in line]))
    shift = 12 * int(round(((lo + hi) / 2 - med) / 12))
    r = rng_from([song.seed, 911])
    # секции формы (если стиль их записал): фраза не переходит через начало секции
    bpb = song.beats_per_bar
    sections = song.meta.get("sections") or [(0, "all", song.bars)]

    def section_of(t: float) -> int:
        return max(i for i, (b0, _, _) in enumerate(sections) if b0 * bpb <= t + 1e-9) if t >= 0 else 0

    # фразы: разрыв >= 1 доли между нотами или новая секция
    phrases, cur = [], [0]
    for i in range(1, len(line)):
        gap = line[i].t - (line[i - 1].t + line[i - 1].dur)
        if gap >= 0.99 or section_of(line[i].t) != section_of(line[i - 1].t):
            phrases.append(cur)
            cur = []
        cur.append(i)
    phrases.append(cur)
    # ключ слов: припев - одни и те же слова на ту же мелодию; куплеты и прочее - новые слова каждый раз
    keys = []
    for ph in phrases:
        si = section_of(line[ph[0]].t)
        name = sections[si][1]
        pitches = tuple(line[i].midi for i in ph)
        keys.append((name, pitches) if name == "chorus" else (name, si, pitches))
    lines = lyric_lines(lang, r, keys)
    pitches = [min(max(n.midi + shift, lo - 2), hi + 2) for n in line]
    voc = song.track("vocal", "voice", gain_db=gain_db, reverb_send=0.3, range=(min(pitches), max(pitches)),
                     humanize=0.2)
    for ph, words in zip(phrases, lines):
        for i, syl in zip(ph, words):
            n = line[i]
            voc.add(n.t, n.dur, pitches[i], min(1.0, n.vel + 0.1), singer=singer, style=style, lang=lang, syl=syl)
    src.gain_db += duck_db
    song.meta["vocal"] = {"singer": singer, "style": style, "lang": lang, "source": source}


def compose(style: str, seed: int = 0, bars: Optional[int] = None, bpm: Optional[float] = None,
            key: Optional[str] = None, scale: Optional[str] = None, vocal: Optional[str] = None,
            vocal_style: str = "folk", lang: Optional[int] = None, **kw) -> Song:
    """Сочинить песню в стиле style: ``lw.compose("dark_ambient", seed=3, bars=16).render() -> (mix, stems)``.

    Параметры, не заданные явно, берутся из STYLE_DEFAULTS[style].
    vocal: female|male|child|old|creature - добавить голос, поющий мелодию на выдуманном языке lang
    (по умолчанию lang = seed); vocal_style: folk|classical|hum|chant. У стиля ballad голос есть всегда
    (по умолчанию female)."""
    if style not in STYLES:
        raise KeyError(f"нет стиля {style!r}. Есть: {', '.join(STYLES)}")
    if bars is not None and int(bars) < 1:
        raise ValueError("bars должен быть >= 1")
    if style == "ballad" and vocal is None:
        vocal = "female"
    if vocal_style not in ("folk", "classical", "hum", "chant"):
        raise ValueError("vocal_style: folk | classical | hum | chant")
    song = STYLES[style](seed=seed, bars=bars, bpm=bpm, key=key, scale=scale, **kw)
    if vocal:
        add_vocal(song, MELODY_TRACKS[style], vocal, vocal_style, seed if lang is None else int(lang))
    return song
