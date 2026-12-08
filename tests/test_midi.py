"""Экспорт MIDI: структура SMF, ноты совпадают с песней, темп/размер, ударные на 10-м канале."""
import struct

import pytest

import lostwave as lw
from lostwave.__main__ import main
from lostwave.music.smf import GM_DRUMS, PPQ, _key_signature, _vlq


def read_vlq(data, i):
    v = 0
    while True:
        c = data[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if c < 0x80:
            return v, i


def parse_smf(b):
    """Минимальный разбор SMF: (format, ppq, [дорожки: список (abs_tick, событие)])."""
    assert b[:4] == b"MThd"
    fmt, ntr, ppq = struct.unpack(">HHH", b[8:14])
    pos, tracks = 14, []
    for _ in range(ntr):
        assert b[pos:pos + 4] == b"MTrk"
        ln = struct.unpack(">I", b[pos + 4:pos + 8])[0]
        data, i, t, ev, run = b[pos + 8:pos + 8 + ln], 0, 0, [], None
        pos += 8 + ln
        while i < len(data):
            d, i = read_vlq(data, i)
            t += d
            st = data[i]
            if st == 0xFF:
                kind = data[i + 1]
                n, i = read_vlq(data, i + 2)
                ev.append((t, ("meta", kind, bytes(data[i:i + n]))))
                i += n
                continue
            assert st & 0x80, "running status не используется"
            run = st
            i += 1
            k = 1 if run & 0xF0 in (0xC0, 0xD0) else 2
            ev.append((t, ("ch", run & 0xF0, run & 0x0F, tuple(data[i:i + k]))))
            i += k
        assert ev[-1][1][:2] == ("meta", 0x2F)
        tracks.append(ev)
    assert pos == len(b)
    return fmt, ppq, tracks


def test_vlq():
    assert _vlq(0) == b"\x00" and _vlq(0x7F) == b"\x7f"
    assert _vlq(0x80) == b"\x81\x00" and _vlq(0x0FFFFFFF) == b"\xff\xff\xff\x7f"


@pytest.mark.parametrize("pc,mode,sf,mi", [(0, "major", 0, 0), (9, "minor", 0, 1), (7, "major", 1, 0),
                                           (5, "major", -1, 0), (4, "minor", 1, 1), (2, "minor", -1, 1)])
def test_key_signature(pc, mode, sf, mi):
    assert _key_signature(pc, mode)[-2:] == struct.pack(">bB", sf, mi)


@pytest.mark.parametrize("style", list(lw.STYLES))
def test_notes_round_trip(style):
    song = lw.compose(style, seed=2, bars=4)
    fmt, ppq, tracks = parse_smf(song.to_midi())
    assert fmt == 1 and ppq == PPQ and len(tracks) == len(song.tracks) + 1
    metas = {e[1][1]: e[1][2] for e in tracks[0] if e[1][0] == "meta"}
    assert round(60_000_000 / int.from_bytes(metas[0x51], "big"), 2) == pytest.approx(song.bpm, abs=0.01)
    assert metas[0x58][0] == song.beats_per_bar
    for tr, ev in zip(song.tracks, tracks[1:]):
        name = next(e[1][2] for e in ev if e[1][:2] == ("meta", 0x03))
        assert name.decode() == tr.name
        ons = [(t, e) for t, e in ev if e[0] == "ch" and e[1] == 0x90]
        offs = [(t, e) for t, e in ev if e[0] == "ch" and e[1] == 0x80]
        assert len(ons) == len(offs) == len(tr.notes)
        chans = {e[2] for _, e in ons}
        if ons:  # пустой трек (например, ударные во вступлении ballad при bars=4) нот не пишет
            assert chans == ({9} if not tr.tonal else chans - {9})
        if tr.tonal:
            got = sorted((t, e[3][0]) for t, e in ons)
            want = sorted((int(round((n.t + song._swing_shift(n.t)) * PPQ)), int(round(n.midi)))
                          for n in tr.notes)
            assert got == want
        else:
            assert {e[3][0] for _, e in ons} <= set(GM_DRUMS.values())


def test_export_and_cli_write_mid(tmp_path):
    song = lw.compose("music_box_lullaby", seed=1, bars=4)
    info = song.export(tmp_path / "a", stems=False, midi=True)
    assert info["midi"] == "song.mid" and (tmp_path / "a" / "song.mid").read_bytes() == song.to_midi()
    main(["song", "dark_ambient", "--bars", "4", "--midi", "-o", str(tmp_path / "b")])
    parse_smf((tmp_path / "b" / "song.mid").read_bytes())


def test_pack_has_midi(tmp_path):
    m = lw.pack.build("godot", tmp_path, presets=[], styles=["tension_chase"], bars=4)
    mid = tmp_path / m["music"][0]["midi"]
    assert mid.suffix == ".mid" and mid.exists()
    parse_smf(mid.read_bytes())
