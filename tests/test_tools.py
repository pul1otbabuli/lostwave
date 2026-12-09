"""Сборка демо-страницы (tools/build_demo.py --quick) и проверка её содержимого."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("matplotlib")
pytest.importorskip("soundfile")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    _load("build_demo").main(["--quick", "--out", str(out)])
    return out


def test_demo_builds(demo):
    page = (demo / "index.html").read_text(encoding="utf-8")
    data = json.loads((demo / "demo" / "demo.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in data["sfx"]] == ["footstep", "rope"]
    assert [s["style"] for s in data["songs"]] == ["industrial_pulse"]
    refs = set(re.findall(r'(?:src|data-src|href)="(demo/[^"]+)"', page))
    refs |= {f["src"] for s in data["sfx"] for f in s["files"]} | {s["img"] for s in data["sfx"]}
    refs |= {s["mix"] for s in data["songs"]} | {st["src"] for s in data["songs"] for st in s["stems"]}
    assert refs
    for r in refs:
        assert (demo / r).is_file(), r
    assert (demo / "demo/audio/sfx/rope_1.mp3").stat().st_size > 1000


def test_demo_fonts_sans_only(demo):
    page = (demo / "index.html").read_text(encoding="utf-8")
    low = page.lower()                                         # никаких внешних шрифтов и стилей
    assert 'rel="stylesheet"' not in low and "fonts.googleapis" not in low and "fonts.gstatic" not in low
    fams = re.findall(r"font-family\s*:\s*([^;}]+)", page)
    assert fams
    for f in fams:
        if f.strip() == "inherit":
            continue
        stack = [x.strip().strip('"').lower() for x in f.split(",")]
        assert stack[-1] == "sans-serif", f
        assert not any(x in ("serif", "monospace", "cursive", "fantasy") for x in stack), f
        assert not any(x in stack for x in ("times new roman", "georgia", "courier new", "consolas")), f
    assert "@font-face" not in page and "font:" not in page.replace("font:inherit", "")


def test_full_demo_within_budget():
    """Собранная полная демо-страница в docs/ укладывается в 30 МБ (если она есть в рабочей копии).
    Было 25 МБ при 26 пресетах; с 41 пресетом (0.4.0) поднято до 30. Звук на странице грузится по нажатию
    (preload="none"), так что бюджет ограничивает размер сайта в репозитории, а не загрузку страницы."""
    demo = ROOT / "docs" / "demo"
    if not demo.exists():
        pytest.skip("docs/demo не собрана")
    total = sum(f.stat().st_size for f in demo.rglob("*") if f.is_file())
    assert total <= 30e6
    video = demo / "lostwave-30s.mp4"
    if video.exists():
        assert video.stat().st_size <= 10e6


def test_demo_page_meta_and_tools(demo):
    page = (demo / "index.html").read_text(encoding="utf-8")
    for tag in ('property="og:image" content="https://', 'name="twitter:card" content="summary_large_image"',
                'property="og:title"', 'name="twitter:image"'):
        assert tag in page, tag
    ids = re.findall(r'<article[^>]* id="([a-z_]+)"', page)
    assert len(ids) == len(set(ids)) == 3                   # каждая карточка ровно один раз (без дублей витрины)
    assert page.count('class="copy"') == 3
    assert "releases/download/v" in page and "lostwave-rope-seed1.wav" in page
    assert 'loading="lazy"' in page and 'preload="auto"' not in page


def test_demo_includes_studio(demo):
    page = (demo / "index.html").read_text(encoding="utf-8")
    assert 'href="studio/"' in page
    for f in ("index.html", "studio.js", "worker.js", "lostwave.zip", "presets.json"):
        assert (demo / "studio" / f).is_file(), f
