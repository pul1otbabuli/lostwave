"""Теория: ноты и частоты, гаммы, аккорды по ступеням, марковские прогрессии, голосоведение, эвклидовы ритмы.

Высота везде - MIDI-номер (A4 = 69 = 440 Гц), может быть дробным (микротональная расстройка).
Ступени (degree) считаются от 0: 0 = тоника, 4 = доминанта; выход за 0..len-1 переносит октаву.
"""
from __future__ import annotations

import itertools
import re
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..core import Seed, rng_from

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

SCALES: Dict[str, tuple] = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "whole_tone": (0, 2, 4, 6, 8, 10),
    "chromatic": tuple(range(12)),
}
"""Гаммы как интервалы от тоники в полутонах."""

CHORD_KINDS: Dict[str, tuple] = {
    "triad": (0, 2, 4),
    "seventh": (0, 2, 4, 6),
    "sus2": (0, 1, 4),
    "sus4": (0, 3, 4),
    "power": (0, 4, 7),
    "cluster": (0, 1, 2),
    "add9": (0, 2, 4, 8),
}
"""Аккорды как наборы ступеней от основания (всё внутри гаммы, поэтому любой аккорд «в ладу»)."""

Pitch = Union[int, float, str]


def pitch_class(name: str) -> int:
    """Имя ноты без октавы ('A', 'C#', 'Bb') -> класс высоты 0..11."""
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]*)\s*", name)
    if not m:
        raise ValueError(f"не понимаю ноту: {name!r}")
    pc = _PC[m.group(1).upper()] + m.group(2).count("#") - m.group(2).count("b")
    return pc % 12


def midi(note: Pitch) -> float:
    """Имя ноты с октавой ('A2', 'C#4', 'Bb1') или число -> MIDI-номер. midi('A4') == 69."""
    if isinstance(note, (int, float, np.integer, np.floating)):
        return float(note)
    m = re.fullmatch(r"\s*([A-Ga-g][#b]*)(-?\d+)\s*", note)
    if not m:
        raise ValueError(f"нужна нота с октавой, например 'A2': {note!r}")
    return float(pitch_class(m.group(1)) + 12 * (int(m.group(2)) + 1))


def hz(note: Pitch) -> float:
    """MIDI-номер или имя ноты -> частота, Гц (равномерная темперация, A4 = 440)."""
    return float(440.0 * 2 ** ((midi(note) - 69) / 12))


def note_name(m: float) -> str:
    """MIDI-номер -> имя ('A2'). Дробная часть округляется."""
    k = int(round(m))
    return f"{NOTE_NAMES[k % 12]}{k // 12 - 1}"


class Scale:
    """Гамма от тоники: ``Scale('A', 'phrygian')``.

    ``note(degree, octave)`` - MIDI ступени; ``chord(degree, kind, octave)`` - аккорд из ступеней;
    ``contains(pitch)`` - принадлежит ли нота гамме; ``degree_of(pitch)`` - ступень ноты или None.
    """

    def __init__(self, root: Union[str, int] = "A", mode: str = "minor") -> None:
        if mode not in SCALES:
            raise ValueError(f"нет гаммы {mode!r}. Есть: {', '.join(SCALES)}")
        self.root_pc = pitch_class(root) if isinstance(root, str) else int(root) % 12
        self.mode = mode
        self.steps = SCALES[mode]
        self.size = len(self.steps)

    def __repr__(self) -> str:
        return f"Scale({NOTE_NAMES[self.root_pc]!r}, {self.mode!r})"

    @property
    def root(self) -> str:
        return NOTE_NAMES[self.root_pc]

    def note(self, degree: int, octave: int = 4) -> int:
        """MIDI-номер ступени degree (0 = тоника) в октаве octave тоники (тоника 'A', octave 2 -> A2)."""
        o, d = divmod(int(degree), self.size)
        return 12 * (octave + 1 + o) + self.root_pc + self.steps[d]

    def chord(self, degree: int, kind: str = "triad", octave: int = 3, inversion: int = 0) -> List[int]:
        """Аккорд на ступени degree: triad | seventh | sus2 | sus4 | power | cluster | add9.

        inversion - обращение (нижние ноты переносятся на октаву вверх).
        """
        if kind not in CHORD_KINDS:
            raise ValueError(f"нет аккорда {kind!r}. Есть: {', '.join(CHORD_KINDS)}")
        notes = sorted(self.note(degree + k, octave) for k in CHORD_KINDS[kind])
        for _ in range(int(inversion) % len(notes)):
            notes = notes[1:] + [notes[0] + 12]
        return notes

    def chord_pcs(self, degree: int, kind: str = "triad") -> set:
        """Классы высот (0..11) аккорда - для привязки мелодии к аккордовым тонам."""
        return {p % 12 for p in self.chord(degree, kind)}

    def contains(self, pitch: Pitch) -> bool:
        """Нота (MIDI, допускается дробная расстройка < 0.5 полутона) принадлежит гамме?"""
        return (int(round(midi(pitch))) - self.root_pc) % 12 in self.steps

    def degree_of(self, pitch: Pitch) -> Optional[int]:
        """Абсолютная ступень ноты (с учётом октавы: тоника октавы 4 -> 7*5 и т.д.) или None."""
        k = int(round(midi(pitch)))
        rel = (k - self.root_pc) % 12
        if rel not in self.steps:
            return None
        octave = (k - self.root_pc) // 12 - 1
        return (octave + 1) * self.size + self.steps.index(rel)

    def nearest(self, pitch: float, pcs: Optional[set] = None) -> int:
        """Ближайшая к pitch нота гаммы (или из набора классов высот pcs)."""
        allowed = pcs if pcs is not None else {(self.root_pc + s) % 12 for s in self.steps}
        k = int(round(pitch))
        for d in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6):
            if (k + d) % 12 in allowed:
                return k + d
        return k


# ---------------------------------------------------------------- прогрессии
_DARK_MINOR = {  # ступень -> {следующая: вес}; i, iv, v, VI, VII, ii°, III
    0: {5: 3, 3: 3, 6: 2, 4: 2, 1: 1, 2: 1},
    1: {4: 4, 0: 1, 5: 1},
    2: {5: 2, 3: 2, 0: 1},
    3: {0: 3, 4: 2, 5: 2, 1: 1},
    4: {0: 4, 5: 2},
    5: {3: 3, 6: 2, 0: 2, 1: 1, 4: 1},
    6: {0: 3, 2: 2, 5: 1},
}
_DARK_PHRYGIAN = {  # упор на bII и bVII - узнаваемо мрачный оборот
    0: {1: 4, 6: 2, 3: 2, 5: 1},
    1: {0: 4, 6: 1},
    2: {1: 2, 0: 1},
    3: {1: 2, 0: 2},
    4: {1: 1, 0: 2},
    5: {1: 2, 6: 2, 0: 1},
    6: {0: 3, 1: 2},
}
_CADENCE = {"minor": (5, 4), "harmonic_minor": (5, 4), "dorian": (3, 6), "phrygian": (1,), "locrian": (1,)}


def progression(scale: Scale, length: int, rng: Seed = 0, cadence: bool = True) -> List[int]:
    """Марковская прогрессия ступеней в мрачном ключе: начинается с тоники (0).

    cadence=True - предпоследний аккорд из каденционных (VI/v для минора, bII для фригийского),
    последний повторяет тонику. Для 6-ступенных и хроматических гамм ступени берутся по модулю.
    """
    r = rng_from(rng)
    length = max(int(length), 1)
    table = _DARK_PHRYGIAN if scale.mode in ("phrygian", "locrian") else _DARK_MINOR
    seq = [0]
    while len(seq) < length:
        row = table[seq[-1] % 7]
        keys = [k % scale.size for k in row]
        w = np.array(list(row.values()), dtype=float)
        nxt = int(r.choice(keys, p=w / w.sum()))
        if len(seq) == length - 1 and cadence and length >= 3:
            nxt = 0
        elif len(seq) == length - 2 and cadence and length >= 3:
            nxt = int(r.choice(_CADENCE.get(scale.mode, (4,)))) % scale.size
        seq.append(nxt)
    return seq


def voice_lead(prev: Optional[Sequence[float]], chord: Sequence[float], low: float = 45, high: float = 72) -> List[int]:
    """Плавное голосоведение: переставить ноты аккорда по октавам так, чтобы голоса двигались
    минимально от предыдущего аккорда и оставались в диапазоне [low, high] (MIDI)."""
    pcs = [int(round(p)) % 12 for p in chord]
    if high - low < 12:
        raise ValueError("диапазон голосоведения должен быть не меньше октавы")
    options = []
    for pc in pcs:
        first = low + (pc - low) % 12
        options.append([p for p in range(first, int(high) + 1, 12)])
    if prev is None or len(prev) == 0:
        center = (low + high) / 2
        prev = [center - 4 + 4 * i for i in range(len(pcs))]
    prev_sorted = sorted(prev)
    best, best_cost = None, np.inf
    # перебор: у каждой ноты 1-3 октавы, нот <= 5 -> не больше 243 вариантов
    for combo in itertools.product(*options):
        v = sorted(combo)
        if v[-1] - v[0] > 19:  # не шире дуодецимы - аккорд остаётся компактным
            continue
        m = min(len(v), len(prev_sorted))
        cost = sum(abs(a - b) for a, b in zip(v[:m], prev_sorted[:m])) + 0.1 * (v[-1] - v[0])
        if cost < best_cost:
            best, best_cost = v, cost
    if best is None:
        best = sorted(o[0] for o in options)
    return [int(p) for p in best]


# ---------------------------------------------------------------- ритм
def euclid(k: int, n: int, rot: int = 0) -> List[bool]:
    """Эвклидов ритм: k ударов, максимально равномерно распределённых по n шагам, с поворотом rot.

    euclid(3, 8) -> [x . . x . . x .] (тресильо).
    """
    n = int(n)
    k = max(0, min(int(k), n))
    if n <= 0:
        return []
    pattern = [((i * k) % n) < k for i in range(n)]
    # каноническая форма начинается с удара
    if k:
        first = pattern.index(True)
        pattern = pattern[first:] + pattern[:first]
    r = int(rot) % n
    return pattern[r:] + pattern[:r] if r else pattern
