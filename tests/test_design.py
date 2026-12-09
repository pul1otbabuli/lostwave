"""Конструктор звука lw.design: описание слоями, ошибки с адресом, детерминизм, независимость слоёв."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import lostwave as lw
from lostwave.core import SR
from lostwave.designer import EXAMPLES, DesignError

from .conftest import edge_level, seam_jump, typical_jump

ROOT = Path(__file__).resolve().parents[1]
BASIC = {"layers": [{"type": "hit", "material": "wood"},
                    {"type": "noise", "color": "pink", "dur": 0.3, "env": {"attack": 0.01, "decay": 0.05},
                     "filter": {"kind": "bandpass", "freq": [[0, 3000], [0.3, 500]], "q": 1.5}}]}


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_render_clean(name):
    spec = EXAMPLES[name]
    x = lw.design(spec, seed=1)
    assert np.all(np.isfinite(x)) and 20 * np.log10(np.max(np.abs(x))) <= -0.99
    if spec.get("loop"):
        assert len(x) == int(spec["dur"] * SR) or abs(len(x) - spec["dur"] * SR) < 2
        assert seam_jump(x) <= 3 * typical_jump(x)
    else:
        head, tail = edge_level(x, ms=0.05)
        assert head < 1e-3 and tail < 1e-3
    assert np.array_equal(x, lw.design(spec, seed=1))
    assert not np.array_equal(x[: SR // 4], lw.design(spec, seed=2)[: SR // 4])


def test_docs_examples_render():
    """Каждый JSON-блок в docs/design.md - рабочее описание."""
    text = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```json\n(.+?)```", text, re.S)
    assert len(blocks) >= len(EXAMPLES)
    for b in blocks:
        assert len(lw.design(json.loads(b), seed=1)) > 0


def test_json_string_and_file(tmp_path):
    a = lw.design(BASIC, seed=3)
    assert np.array_equal(a, lw.design(json.dumps(BASIC), seed=3))
    p = tmp_path / "s.json"
    p.write_text(json.dumps(BASIC), encoding="utf-8")
    assert np.array_equal(a, lw.design(str(p), seed=3))


def test_editing_one_layer_keeps_the_others():
    """Правка слоя 1 не меняет слой 0: генераторы слоёв независимы."""
    only_hit = {"layers": [BASIC["layers"][0]], "dur": 1.0, "peak_db": -1}
    a = lw.design({"layers": [BASIC["layers"][0], {"type": "noise", "gain_db": -90, "dur": 0.1}], "dur": 1.0},
                  seed=4)
    b = lw.design(only_hit, seed=4)
    assert np.max(np.abs(a - b)) < 1e-3


def test_layer_seed_rerolls_only_that_layer():
    s1 = {"layers": [{"type": "hit", "material": "metal"}, {"type": "hit", "material": "glass", "at": 2.0}],
          "dur": 3.0}
    s2 = json.loads(json.dumps(s1))
    s2["layers"][1]["seed"] = 7
    a, b = lw.design(s1, seed=1), lw.design(s2, seed=1)
    assert not np.array_equal(a, b)
    k = int(1.9 * SR)                                         # первый слой (до 2 с) почти тот же
    assert np.corrcoef(a[:k], b[:k])[0, 1] > 0.99


@pytest.mark.parametrize("spec,where", [
    ({}, "spec.layers"),
    ({"layers": [{"type": "boom"}]}, "layers[0].type"),
    ({"layers": [{"type": "hit", "materail": "wood"}]}, "layers[0]"),
    ({"layers": [{"type": "hit", "material": "glas"}]}, "layers[0].material"),
    ({"layers": [{"type": "tone", "freq": "H9"}]}, "layers[0].freq"),
    ({"layers": [{"type": "noise", "filter": {"kind": "lowpas", "freq": 100}}]}, "layers[0].filter.kind"),
    ({"layers": [{"type": "noise", "env": {"adsr": [0.1, 0.1]}}]}, "layers[0].env.adsr"),
    ({"layers": [{"type": "preset", "name": "nope"}]}, "layers[0].name"),
    ({"layers": [{"type": "noise"}], "loop": True}, "spec.loop"),
    ({"layers": [{"type": "noise"}], "fx": {"reverb": {"rt": 2}}}, "spec.fx.reverb"),
])
def test_errors_say_where(spec, where):
    with pytest.raises(DesignError, match=re.escape(where)):
        lw.design(spec)


def test_materials_differ_and_parameters_work():
    def cen(x):
        m = x if x.ndim == 1 else x.mean(axis=1)
        s = np.abs(np.fft.rfft(m))
        f = np.fft.rfftfreq(len(m), 1 / SR)
        return float((f * s).sum() / s.sum())

    def hit(**kw):
        return lw.design({"layers": [dict(type="hit", **kw)], "dur": 1.5}, seed=1)
    assert cen(hit(material="glass")) > cen(hit(material="skin"))
    assert cen(hit(material="wood", size=3.0)) < cen(hit(material="wood", size=0.3))
    rms = [np.sqrt(np.mean(hit(material="metal", ring=r)[SR // 2:] ** 2)) for r in (0.3, 3.0)]
    assert rms[1] > 2 * rms[0]                            # ring - дольше звенит
    assert lw.design({"layers": [{"type": "noise", "pan": -1.0, "dur": 0.2}]}).ndim == 2


def test_tone_follows_pitch_curve():
    x = lw.design({"layers": [{"type": "tone", "freq": [[0, "A3"], [1.0, "A5"]], "dur": 1.0}], "dur": 1.0})

    def f0(seg):
        s = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        return np.fft.rfftfreq(len(seg), 1 / SR)[np.argmax(s)]
    k = SR // 10                                              # интерполяция по октавам: в 0.85 с 220 * 2^1.7 = 713 Гц
    assert 200 < f0(x[:k]) < 260 and 650 < f0(x[-2 * k: -k]) < 780


def test_cli_design(tmp_path):
    from lostwave.__main__ import main
    out = tmp_path / "crate.wav"
    main(["design", "--example", "crate_drop", "-o", str(out), "-n", "2", "--bits", "16"])
    assert (tmp_path / "crate_01.wav").exists() and (tmp_path / "crate_02.wav").exists()
    with pytest.raises(SystemExit):
        main(["design", '{"layers": [{"type": "nope"}]}', "-o", str(out)])


def test_mcp_design_tool(tmp_path):
    from lostwave.mcp import Server
    srv = Server(tmp_path)
    res = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                      "params": {"name": "design_sfx", "arguments": {"spec": BASIC, "variants": 2, "name": "thud"}}})
    data = res["result"]["structuredContent"]
    assert [f["seed"] for f in data["files"]] == [1, 2] and (tmp_path / data["files"][0]["path"]).exists()
    bad = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"name": "design_sfx", "arguments": {"spec": {"layers": [{"type": "x"}]}}}})
    assert bad["result"]["isError"] and "layers[0].type" in bad["result"]["content"][0]["text"]


def test_make_lufs_treats_new_loops_as_loops():
    assert set(lw.LOOP_PRESETS) >= {"drone", "ambience", "rain", "wind", "fire", "water"}
