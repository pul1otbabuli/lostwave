import json
import subprocess
import sys

import pytest

from lostwave.__main__ import _parse_sets
from lostwave.music import STYLES


def run(*args, cwd=None):
    r = subprocess.run([sys.executable, "-m", "lostwave", *args], capture_output=True, cwd=cwd,
                       encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_parse_sets():
    assert _parse_sets(["loop=false", "dur=2", "material=metal", "x=None", "b=True"]) == {
        "loop": False, "dur": 2, "material": "metal", "x": None, "b": True}
    with pytest.raises(SystemExit):
        _parse_sets(["novalue"])


def test_cli_list_styles_check():
    assert "creak" in run("list")
    assert "dark_ambient" in run("styles")
    assert "FAIL" not in run("check")


def test_cli_render_and_variants(tmp_path):
    out = run("render", "creak", "-o", str(tmp_path / "c.wav"), "--seed", "3", "--set", "material=metal",
              "--sr", "44100", "--bits", "16")
    assert "c.wav" in out and (tmp_path / "c.wav").exists()
    run("variants", "footstep", "-o", str(tmp_path / "steps"), "-n", "2", "--set", "surface=gravel")
    assert len(list((tmp_path / "steps").glob("*.wav"))) == 2
    run("render", "drone", "-o", str(tmp_path / "d.wav"), "--set", "loop=false", "--set", "dur=2")


@pytest.mark.parametrize("style", list(STYLES))
def test_cli_song_all_styles(tmp_path, style):
    out = run("song", style, "-o", str(tmp_path / style), "--seed", "2", "--bars", "2", "--stems")
    info = json.loads(out.splitlines()[0])
    assert info["style"] == style and info["bars"] == 2
    assert (tmp_path / style / "mix.wav").exists() and list((tmp_path / style / "stems").glob("*.wav"))


def test_cli_song_options(tmp_path):
    out = run("song", "piano_lament", "-o", str(tmp_path / "p"), "--bars", "1", "--bpm", "72", "--key", "A",
              "--scale", "phrygian", "--no-loop")
    info = json.loads(out.splitlines()[0])
    assert info["bpm"] == 72 and info["key"] == "A" and info["scale"] == "phrygian" and info["loop"] is False
    assert info["length_samples"] > info["loop_samples"]
