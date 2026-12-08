"""Документация не ссылается на несуществующие пресеты, стили и инструменты."""
import re
from pathlib import Path

import pytest

import lostwave as lw
from lostwave.mcp import TOOLS
from lostwave.music import DRUMS, INSTRUMENTS, SCALES, STYLES

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "README.ru.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "docs" / "index.html"]
PRESETS, STYLE_NAMES = set(lw.REGISTRY), set(STYLES)
SOUNDS = PRESETS | STYLE_NAMES

# (шаблон, допустимые имена)
PATTERNS = [
    (r'\bmake\(\s*"([a-z_]+)"', PRESETS),
    (r'render_variants\(\s*"([a-z_]+)"', PRESETS),
    (r'compose\(\s*"([a-z_]+)"', STYLE_NAMES),
    (r'(?:lostwave|python -m lostwave) (?:render|variants) ([a-z_]+)', PRESETS),
    (r'(?:lostwave|python -m lostwave) song ([a-z_]+)', STYLE_NAMES),
    (r'pul1otbabuli\.github\.io/lostwave/#([a-z_]+)', SOUNDS),
]


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_doc_names_exist(path):
    text = _text(path)
    bad = []
    for pat, allowed in PATTERNS:
        bad += [m for m in re.findall(pat, text) if m not in allowed]
    for opt, allowed in (("--presets", PRESETS), ("--styles", STYLE_NAMES)):
        for csv in re.findall(rf"{opt}[ =]([a-z_,]+)", text):
            bad += [x for x in csv.split(",") if x and x not in allowed]
    # строки таблиц вида | `name` | в README - пресет, стиль, инструмент, ударный, лад или инструмент MCP
    known = SOUNDS | set(INSTRUMENTS) | set(DRUMS) | set(SCALES) | {t["name"] for t in TOOLS}
    cells = re.findall(r"^\|\s*`([a-z_]+)`\s*\|", text, re.M) + re.findall(r"\[▶ `([a-z_]+)`\]", text)
    bad += [m for m in cells if m not in known]
    assert not bad, f"{path.name}: неизвестные имена {sorted(set(bad))}"


def test_readme_lists_all_presets_and_styles():
    text = _text(ROOT / "README.md")
    m = re.search(r"\*\*(\d+) SFX presets\*\*: (.+?)\. `lostwave list`", text, re.S)
    names = re.findall(r"`([a-z_]+)`", m.group(2))
    assert int(m.group(1)) == len(PRESETS) and set(names) == PRESETS
    m = re.search(r"\*\*(\d+) music styles\*\*: (.+?)\. All take", text, re.S)
    names = re.findall(r"`([a-z_]+)`", m.group(2))
    assert int(m.group(1)) == len(STYLE_NAMES) and set(names) == STYLE_NAMES
