"""Пресеты голоса: речь на выдуманном языке, бормотание/толпа, напевание. Движок - lostwave.voice."""
from __future__ import annotations

import numpy as np

from . import voice as V
from .core import SR, Seed, Signal, check_positive, mix, n_of, normalize, pan, rng_from
from .fx import filt, reverb
from .presets import register


@register
def speech(seed: Seed = 0, dur: float = 6.0, voice: str = "male", mood: str = "calm", lang: int = 0,
           muffle: float = 0.0, room: float = 0.15) -> Signal:
    """Речь на выдуманном языке: язык узнаваем (свои звуки, слова повторяются, интонация), слов не разобрать.
    voice: male|female|child|old|creature; mood: calm|angry|scared|sad|pray|mumble; lang - номер языка;
    muffle 0..1 - «за стеной»."""
    check_positive(dur)
    return V.babble(seed=seed, dur=dur, lang=lang, voice=voice, mood=mood, muffle=muffle, room=room)


@register
def murmur(seed: Seed = 0, dur: float = 8.0, voices: int = 1, lang: int = 0, muffle: float = 0.45,
           room: float = 0.35) -> Signal:
    """Бормотание: невнятная речь себе под нос; voices > 1 - несколько голосов вразнобой (толпа, молитва
    за стеной). Стерео."""
    check_positive(dur)
    if int(voices) < 1:
        raise ValueError("voices должен быть >= 1")
    rng = rng_from(seed)
    kinds = ["male", "female", "old", "male", "female"]
    layers = []
    for i in range(int(voices)):
        v = kinds[i % len(kinds)] if i else str(rng.choice(["male", "old"]))
        mood = "pray" if rng.random() < 0.5 else "mumble"
        x = V.babble(seed=int(rng.integers(1 << 31)), dur=dur * rng.uniform(0.85, 1.0), lang=lang, voice=v,
                     mood=mood, pitch=float(rng.uniform(0.9, 1.1)), muffle=0.0, room=0.0, peak=None)
        start = 0.0 if i == 0 else float(rng.uniform(0.0, dur * 0.25))
        layer = np.zeros(n_of(start) + len(x))
        layer[n_of(start):] = x * (1.0 if i == 0 else rng.uniform(0.45, 0.8))
        p = 0.0 if voices == 1 else float(rng.uniform(-0.8, 0.8))
        layers.append(pan(layer, p))
    x = mix(*layers)[: n_of(dur)]
    if muffle > 0:
        x = filt(x, "lowpass", 8000 * (1 - muffle) ** 2 + 600, q=0.6, order=2)
    if room > 0:
        x = reverb(x, rt60=0.6 + 2.4 * room, damp=4500, mix=0.15 + 0.35 * room, seed=int(rng.integers(1 << 30)))
    k = min(int(0.4 * SR), len(x) // 3)
    x[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2
    x[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))[:, None]
    return normalize(x, -1.0)


@register
def humming(seed: Seed = 0, dur: float = 10.0, voice: str = "female", key: str = "E", style: str = "hum",
            room: float = 0.45) -> Signal:
    """Напевание колыбельной: style hum - с закрытым ртом, folk - вполголоса на слоги «на-на» выдуманного языка.
    Мелодия сочиняется из seed (фразы вопрос-ответ в миноре)."""
    check_positive(dur)
    from .music.compose import lullaby_melody
    from .music.theory import Scale, hz
    rng = rng_from(seed)
    bpm = float(rng.uniform(66, 80))
    spb = 60.0 / bpm
    bars = max(2, int(np.ceil(dur / (3 * spb))))
    lo, hi = (57, 76) if voice != "male" else (45, 64)
    notes, _ = lullaby_melody(Scale(key, "minor"), bars, rng, octave=4 if voice == "male" else 5, rng_range=(lo, hi),
                              wrong_prob=0.0)
    ns = []
    for nt in notes:
        t0 = nt.t * spb
        if t0 >= dur - 0.3:
            break
        ns.append((t0, min(nt.dur * spb * 0.95, dur - t0), float(hz(nt.midi)), nt.vel))
    if not ns:
        ns = [(0.0, dur, float(hz(lo + 7)), 0.7)]
    x = V.sing(ns, voice=voice, lang=int(rng.integers(1000)), style=style, vibrato=0.4, breath=0.15,
               seed=int(rng.integers(1 << 31)), peak=None)
    if room > 0:
        x = reverb(x, rt60=0.8 + 2.5 * room, damp=4000, mix=0.2 + 0.35 * room, seed=int(rng.integers(1 << 30)))
    k = min(int(0.3 * SR), len(x) // 3)
    x[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)).reshape((-1,) + (1,) * (x.ndim - 1)) ** 2
    return normalize(x, -1.0)
