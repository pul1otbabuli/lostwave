import json

import numpy as np
import pytest

import lostwave as lw
from lostwave.io import read_wav
from lostwave.pack import ENGINES, build

from .test_cli import run


@pytest.mark.parametrize("engine", list(ENGINES))
def test_pack_engine_layout(tmp_path, engine):
    m = build(engine, tmp_path, presets=["footstep", "drone"], variants=2, styles=["music_box_lullaby"], bars=1,
              seed=5, bits=16)
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved == m
    assert m["engine"] == engine and m["license"] == "CC0-1.0" and m["sample_rate"] == lw.SR
    assert m["version"] == lw.__version__
    sfx = {s["preset"]: s for s in m["sfx"]}
    assert len(sfx["footstep"]["files"]) == 2 and not sfx["footstep"]["loop"]
    assert len(sfx["drone"]["files"]) == 1 and sfx["drone"]["loop"]     # петля: один вариант
    for s in m["sfx"]:
        for f in s["files"]:
            assert (tmp_path / f).is_file()
    (song,) = m["music"]
    mix, sr = read_wav(tmp_path / song["mix"])
    assert sr == lw.SR and len(mix) == song["loop_samples"]
    total = np.zeros_like(mix)
    for st in song["stems"]:
        x, _ = read_wav(tmp_path / st["file"])
        assert len(x) == song["loop_samples"]
        total += x
    assert np.max(np.abs(total - mix)) < 1e-3      # сумма стемов == микс (с точностью 16 бит)
    info = json.loads((tmp_path / song["song_json"]).read_text(encoding="utf-8"))
    base = (tmp_path / song["song_json"]).parent
    assert (base / info["mix"]).is_file()
    assert all((base / st["file"]).is_file() for st in info["stems"])
    assert info["loop_samples"] == song["loop_samples"] and info["length_samples"] == song["loop_samples"]


def test_pack_engine_names(tmp_path):
    m = build("ue5", tmp_path, presets=["fluorescent"], variants=1, styles=[])
    assert m["sfx"][0]["files"] == ["Audio/SFX/Fluorescent/A_Fluorescent_01.wav"] and m["music"] == []
    m = build("godot", tmp_path / "g", presets=[], styles=[])
    assert m["sfx"] == [] and (tmp_path / "g" / "manifest.json").exists()


def test_pack_reproducible(tmp_path):
    build("unity", tmp_path / "a", presets=["creak"], variants=1, styles=[], seed=9)
    build("unity", tmp_path / "b", presets=["creak"], variants=1, styles=[], seed=9)
    rel = "Assets/Audio/SFX/Creak/Creak_01.wav"
    assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


def test_pack_errors(tmp_path):
    with pytest.raises(ValueError):
        build("cryengine", tmp_path)
    with pytest.raises(ValueError):
        build("ue5", tmp_path, presets=["nope"])
    with pytest.raises(ValueError):
        build("ue5", tmp_path, presets=[], styles=["polka"])


def test_cli_pack(tmp_path):
    out = run("pack", "--engine", "godot", "--out", str(tmp_path), "--presets", "drip,creak", "--variants", "2",
              "--styles", "", "--bits", "16")
    assert "manifest.json" in out
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [s["preset"] for s in m["sfx"]] == ["drip", "creak"] and m["music"] == []
    assert (tmp_path / "audio/sfx/creak/creak_02.wav").is_file()


def test_song_export_names_mix(tmp_path):
    info = lw.compose("dark_ambient", seed=1, bars=1).export(tmp_path, stems=False)
    assert info["mix"] == "mix.wav" and (tmp_path / info["mix"]).is_file()
