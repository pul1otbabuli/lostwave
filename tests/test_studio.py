"""Браузерная студия docs/studio/: данные для интерфейса, архив с исходниками, Python-код воркера (тот же, что
выполняет Pyodide в браузере, здесь - на обычном Python), шрифты страницы."""
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

import lostwave as lw

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "docs" / "studio"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("studio")
    res = _load("build_studio").build(out)
    return out, res


def test_presets_json_covers_everything(built):
    out, _ = built
    data = json.loads((out / "presets.json").read_text(encoding="utf-8"))
    assert set(data["sfx"]) == set(lw.REGISTRY)
    assert set(data["styles"]) == set(lw.STYLES)
    for name, p in data["sfx"].items():
        assert p["description"], name
        for spec in p["params"]:
            if spec["kind"] == "range":
                assert spec["min"] <= spec["default"] <= spec["max"], (name, spec)
            elif spec["kind"] == "select":
                assert spec["default"] in spec["choices"], (name, spec)
    assert "door" not in data["sfx"]["rope"]["description"].lower()  # rope - не скрип двери


def test_bundle_has_all_sources(built):
    out, res = built
    names = set(zipfile.ZipFile(out / "lostwave.zip").namelist())
    src = {p.relative_to(ROOT).as_posix() for p in (ROOT / "lostwave").rglob("*.py") if "__pycache__" not in p.parts}
    assert names == src
    assert res["bytes"] < 400_000


def test_param_spec_rejects_unknown_string():
    bs = _load("build_studio")
    with pytest.raises(ValueError):
        bs.param_spec("x", "flavour", "sweet")
    with pytest.raises(ValueError):
        bs.param_spec("footstep", "surface", "carpet")


@pytest.fixture(scope="module")
def helpers(tmp_path_factory):
    """Python-код из worker.js, выполненный здесь (в браузере его выполняет Pyodide)."""
    js = (STUDIO / "worker.js").read_text(encoding="utf-8")
    code = re.search(r"const PY_HELPERS = `(.*?)`;", js, re.S).group(1)
    wav = tmp_path_factory.mktemp("w") / "out.wav"
    ns = {}
    exec(code.replace('"/tmp/out.wav"', repr(str(wav))), ns)  # noqa: S102
    return ns, wav


def test_worker_renders_sfx_with_ui_values(helpers):
    ns, wav = helpers
    # значения из слайдеров приходят числами JS: int-параметр может прийти как 3.0
    info = json.loads(ns["render_sfx"](json.dumps({"preset": "relay", "seed": 2, "bits": 16,
                                                   "params": {"clicks": 3.0, "size": 0.8, "junk": 1}})))
    assert info["seconds"] > 0 and wav.stat().st_size > 1000 and len(info["peaks"]) > 100
    assert max(info["peaks"]) == pytest.approx(1.0)
    info = json.loads(ns["render_sfx"](json.dumps({"preset": "footstep", "seed": 3, "bits": 24, "lufs": -16,
                                                   "params": {"surface": "wood"}})))
    assert info["true_peak"] <= -0.9


def test_worker_renders_song_with_vocal(helpers):
    ns, wav = helpers
    req = {"style": "music_box_lullaby", "seed": 1, "bars": 4, "vocal": "child", "bits": 16, "lufs": None}
    info = json.loads(ns["render_song"](json.dumps(req)))
    assert info["channels"] == 2 and "vocal" in info["stems"] and info["bars"] == 4


def test_studio_page_sans_only_and_wired():
    page = (STUDIO / "index.html").read_text(encoding="utf-8")
    low = page.lower()
    assert 'rel="stylesheet"' not in low and "fonts.googleapis" not in low and "@font-face" not in low
    fams = re.findall(r"font-family\s*:\s*([^;}]+)", page)
    assert fams
    for f in fams:
        if f.strip() == "inherit":
            continue
        stack = [x.strip().strip('"').lower() for x in f.split(",")]
        assert stack[-1] == "sans-serif", f
        assert not any(x in ("serif", "monospace", "cursive", "fantasy") for x in stack), f
    # <code> и <kbd> по умолчанию моноширинные: шрифт должен наследоваться
    assert re.search(r"code,kbd\{font-family:inherit", page)
    js = (STUDIO / "studio.js").read_text(encoding="utf-8")
    worker = (STUDIO / "worker.js").read_text(encoding="utf-8")
    assert 'type: "module"' in js  # importScripts() с CDN не работал в Chrome
    ver = re.findall(r"pyodide/v([\d.]+)/full/", worker)
    assert ver and len(set(ver)) == 1
    for el in re.findall(r'\$\("([\w-]+)"\)', js):  # все элементы, к которым обращается скрипт, есть на странице
        assert f'id="{el}"' in page, el


def test_bundle_is_not_gitignored():
    # без lostwave.zip студия на сайте не запустится, а *.zip в .gitignore (для паков)
    import shutil
    import subprocess
    if not shutil.which("git") or not (ROOT / ".git").exists():
        pytest.skip("нет git")
    r = subprocess.run(["git", "check-ignore", "-q", "docs/studio/lostwave.zip"], cwd=ROOT)
    assert r.returncode == 1


def test_studio_default_durations_are_short(built):
    """В браузере звук считается медленно: по умолчанию в студии не больше 8 с (отзыв с Хабра)."""
    data = json.loads((built[0] / "presets.json").read_text(encoding="utf-8"))
    for name, d in data["sfx"].items():
        for p in d["params"]:
            if p["name"] == "dur":
                assert p["default"] <= 8.0, name
    assert all(s["beats_per_bar"] in (3, 4, 6) for s in data["styles"].values())
