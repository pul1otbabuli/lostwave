"""Экспорт песни в Standard MIDI File (тип 1) - свой писатель, без зависимостей.

    song = lw.compose("dark_ambient", seed=3)
    lw.music.write_midi(song, "out/song.mid")   # или song.export(..., midi=True)

Дорожка 0 - темп, размер и тональность; дальше по дорожке на каждый трек песни (имя = имя стема),
чтобы ноты можно было переозвучить своими инструментами в DAW. Ударные - на 10-м канале (GM).
Что не переносится: humanize (MIDI ровный, сетка как в нотах), микроотстройка нот (detune_cents и
дробные высоты округляются до полутона), параметры синтеза. Свинг переносится.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

from ..io import PathLike

if TYPE_CHECKING:
    from .sequencer import Song, Track

PPQ = 480

# ударные lostwave -> General MIDI percussion (канал 10)
GM_DRUMS: Dict[str, int] = {
    "kick": 36, "snare": 38, "rim": 37, "hat_closed": 42, "hat_open": 46, "tom_low": 45, "tom_mid": 47,
    "clang": 56, "industrial_hit": 39, "riser": 55,
}
# инструменты lostwave -> программа General MIDI (0-based), ближайший по смыслу тембр
GM_PROGRAMS: Dict[str, int] = {
    "pad": 89, "strings": 48, "choir": 52, "music_box": 10, "felt_piano": 0, "pluck": 45, "bass": 33,
    "sub": 38, "stab": 62, "voice": 53,
}
_MINOR_MODES = {"minor", "harmonic_minor", "dorian", "phrygian", "locrian"}


def _vlq(n: int) -> bytes:
    """Число переменной длины (variable-length quantity) SMF."""
    if n < 0:
        raise ValueError("отрицательная дельта времени")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _chunk(kind: bytes, data: bytes) -> bytes:
    return kind + struct.pack(">I", len(data)) + data


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _track_bytes(events: List[Tuple[int, int, bytes]], end_tick: int) -> bytes:
    """events: (тик, порядок, байты события). Порядок: при равном тике note-off (0) раньше note-on (1)."""
    events = sorted(events, key=lambda e: (e[0], e[1]))
    out = bytearray()
    t = 0
    for tick, _, ev in events:
        out += _vlq(tick - t) + ev
        t = tick
    out += _vlq(max(end_tick - t, 0)) + _meta(0x2F, b"")
    return _chunk(b"MTrk", bytes(out))


def _key_signature(root_pc: int, mode: str) -> bytes:
    """Ключевые знаки по кругу квинт: -6..+6 (бемоли/диезы); минорные лады - от параллельного мажора."""
    minor = mode in _MINOR_MODES
    major_pc = (root_pc + 3) % 12 if minor else root_pc
    sf = (major_pc * 7) % 12
    if sf > 6:
        sf -= 12
    return _meta(0x59, struct.pack(">bB", sf, 1 if minor else 0))


def _conductor(song: Song, end_tick: int) -> bytes:
    tempo = int(round(60_000_000 / song.bpm))
    denom_pow = 2  # x/4
    ev = [
        (0, 0, _meta(0x03, (song.style or "lostwave").encode("utf-8"))),
        (0, 0, _meta(0x51, tempo.to_bytes(3, "big"))),
        (0, 0, _meta(0x58, bytes([song.beats_per_bar, denom_pow, 24, 8]))),
        (0, 0, _key_signature(song.scale.root_pc, song.scale.mode)),
        (0, 0, _meta(0x01, f"lostwave seed={song.seed}".encode())),
    ]
    return _track_bytes(ev, end_tick)


def _note_track(song: Song, tr: Track, channel: int) -> Tuple[List[Tuple[int, int, bytes]], int]:
    drums = not tr.tonal
    ch = 9 if drums else channel
    name = tr.name.encode("utf-8")
    ev: List[Tuple[int, int, bytes]] = [(0, 0, _meta(0x03, name))]
    inst = tr.instrument if isinstance(tr.instrument, str) else ""
    if not drums:
        ev.append((0, 0, bytes([0xC0 | ch, GM_PROGRAMS.get(inst, 0)])))
    vol = int(round(max(0.0, min(1.0, 10 ** (tr.gain_db / 40))) * 127))  # CC7 ~ квадратичная кривая
    ev.append((0, 0, bytes([0xB0 | ch, 7, vol])))
    ev.append((0, 0, bytes([0xB0 | ch, 10, int(round((tr.pan + 1) / 2 * 127))])))
    end = 0
    for n in tr.notes:
        if n.is_drum:
            key = GM_DRUMS.get(str(n.pitch), 39)
        else:
            m = n.midi
            if m is None:
                continue
            key = int(round(m))
        if not 0 <= key <= 127:
            continue
        t0 = n.t + song._swing_shift(n.t)
        on = int(round(t0 * PPQ))
        off = max(on + 1, int(round((t0 + n.dur) * PPQ)))
        vel = max(1, min(127, int(round(n.vel * 127))))
        ev.append((on, 1, bytes([0x90 | ch, key, vel])))
        ev.append((off, 0, bytes([0x80 | ch, key, 0])))
        end = max(end, off)
    return ev, end


def to_midi(song: Song) -> bytes:
    """Песня -> байты SMF тип 1 (PPQ 480)."""
    song_end = int(round(song.beats * PPQ))
    tracks: List[Tuple[List[Tuple[int, int, bytes]], int]] = []
    ch = 0
    for tr in song.tracks:
        if tr.tonal:
            if ch == 9:
                ch += 1
            channel = ch % 16
            ch += 1
        else:
            channel = 9
        tracks.append(_note_track(song, tr, channel))
    end = max([song_end] + [e for _, e in tracks])
    body = [_conductor(song, end)] + [_track_bytes(ev, end) for ev, _ in tracks]
    header = _chunk(b"MThd", struct.pack(">HHH", 1, len(body), PPQ))
    return header + b"".join(body)


def write_midi(song: Song, path: PathLike) -> Path:
    """Записать song в .mid; возвращает путь."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(to_midi(song))
    return p
