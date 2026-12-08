"""tools/build_pack.py: структура набора, имена файлов, громкость, каталог, лицензия, zip."""
import csv
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

import lostwave as lw

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bp():
    spec = importlib.util.spec_from_file_location("build_pack", ROOT / "tools" / "build_pack.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_pack"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_every_preset_is_in_the_pack(bp):
    used = {p for items in bp.SFX.values() for p, _, _ in items}
    assert used == set(lw.REGISTRY)
    labels = [lab for items in bp.SFX.values() for _, lab, _ in items]
    assert len(labels) == len(set(labels))
    assert not any("creak" in lab or "door" in lab for lab in labels)  # rope - не скрип двери


def test_small_pack(bp, tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "SFX", {"Footsteps": [("footstep", "footstep_wood", {"surface": "wood"})],
                                    "Ambience": [("drone", "drone_loop", {"dur": 3.0})]})
    res = bp.build(tmp_path, variants=2, bars=1, bits=16, log=lambda _m: None)
    root = res["dir"]
    assert (root / "SFX/Footsteps/lostwave_footstep_wood_02.wav").exists()
    assert (root / "SFX/Ambience/lostwave_drone_loop_01.wav").exists()
    assert not (root / "SFX/Ambience/lostwave_drone_loop_02.wav").exists()  # петля - один вариант
    for style in lw.STYLES:
        d = root / "Music" / style
        assert (d / f"lostwave_{style}_loop.wav").exists() and (d / f"lostwave_{style}.mid").exists()
        assert list((d / "stems").glob("*.wav"))
    rows = list(csv.DictReader(open(root / "catalog.csv", encoding="utf-8")))
    assert len(rows) == res["files"] and all((root / r["file"]).exists() for r in rows)
    drone = next(r for r in rows if r["preset"] == "drone")
    assert abs(float(drone["lufs"]) + 16) < 0.6 and float(drone["true_peak_dbtp"]) <= -0.9
    text = (root / "README_PACK.txt").read_text(encoding="utf-8")
    assert "CC0" in text and "LUFS" in text and "door" not in text.lower()
    assert "CC0 1.0" in (root / "LICENSE.txt").read_text(encoding="utf-8")
    with zipfile.ZipFile(res["zip"]) as z:
        names = z.namelist()
    assert f"{bp.NAME}/README_PACK.txt" in names and len([n for n in names if n.endswith(".wav")]) == res["files"]
