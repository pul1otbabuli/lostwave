"""MCP-сервер: рукопожатие, список инструментов, вызовы, ошибки, запрет путей вне корня, настоящий stdio."""
import json
import subprocess
import sys

import pytest

import lostwave as lw
from lostwave.mcp import PROTOCOL_VERSIONS, TOOLS, Server


def call(srv, name, **args):
    r = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    return r["result"]


def test_initialize_and_list(tmp_path):
    srv = Server(tmp_path)
    r = srv.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}}})
    assert r["result"]["protocolVersion"] == "2025-03-26"
    assert r["result"]["serverInfo"] == {"name": "lostwave", "version": lw.__version__}
    r = srv.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}})
    assert r["result"]["protocolVersion"] == PROTOCOL_VERSIONS[0]
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = [t["name"] for t in srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
    assert names == ["list_presets", "render_sfx", "compose_song", "speak", "design_sfx", "pack"]
    assert all(t["inputSchema"]["type"] == "object" for t in TOOLS)
    assert srv.handle({"jsonrpc": "2.0", "id": 3, "method": "nope"})["error"]["code"] == -32601


def test_list_presets(tmp_path):
    data = call(Server(tmp_path), "list_presets")["structuredContent"]
    assert set(data["sfx"]) == set(lw.REGISTRY) and set(data["styles"]) == set(lw.STYLES)
    assert data["sfx"]["rope"]["params"]["material"] == "wood"
    json.dumps(data)  # всё сериализуется


def test_render_sfx(tmp_path):
    r = call(Server(tmp_path), "render_sfx", preset="rope", seed=2, variants=2, params={"material": "metal"},
             lufs=-16)
    assert not r["isError"]
    files = r["structuredContent"]["files"]
    assert [f["seed"] for f in files] == [2, 3]
    for f in files:
        assert (tmp_path / f["path"]).exists() and f["peak_db"] <= -0.9
    x, _ = lw.read_wav(tmp_path / files[0]["path"])
    assert x.shape == lw.make("rope", seed=2, material="metal", lufs=-16).shape


@pytest.mark.parametrize("args", [{"preset": "door_creak"}, {"preset": "rope", "params": {"material": "glass"}},
                                  {"preset": "rope", "params": {"bogus": 1}}, {"preset": "rope", "out_dir": "../x"},
                                  {"preset": "rope", "colour": "red"}])
def test_render_errors_are_tool_errors(tmp_path, args):
    r = call(Server(tmp_path / "root"), "render_sfx", **args)
    assert r["isError"] and r["content"][0]["text"].startswith("error:")
    assert not (tmp_path / "x").exists()


def test_compose_song_and_pack(tmp_path):
    srv = Server(tmp_path)
    r = call(srv, "compose_song", style="music_box_lullaby", seed=3, bars=4, lufs=-18)["structuredContent"]
    assert r["song"]["bars"] == 4
    assert all((tmp_path / f).exists() for f in r["files"]) and any(f.endswith("song.mid") for f in r["files"])
    r = call(srv, "pack", engine="godot", presets=["drip"], styles=[], variants=2)["structuredContent"]
    assert r["sfx"] == ["drip"] and (tmp_path / r["manifest"]).exists()
    assert call(srv, "pack", engine="cryengine")["isError"]


def test_unknown_tool(tmp_path):
    r = Server(tmp_path).handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "rm"}})
    assert r["error"]["code"] == -32602


def test_stdio_subprocess(tmp_path):
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "t", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "render_sfx", "arguments": {"preset": "relay", "seed": 1}}}]
    inp = "".join(json.dumps(m) + "\n" for m in msgs) + "not json\n"
    p = subprocess.run([sys.executable, "-m", "lostwave", "mcp", "--out", str(tmp_path)], input=inp.encode(),
                       capture_output=True, timeout=120)
    lines = [json.loads(x) for x in p.stdout.decode().splitlines()]
    assert [m.get("id") for m in lines] == [1, 2, None]
    assert lines[0]["result"]["protocolVersion"] == "2025-06-18"
    assert lines[2]["error"]["code"] == -32700
    path = lines[1]["result"]["structuredContent"]["files"][0]["path"]
    assert (tmp_path / path).exists()


def test_speak_and_vocal_song(tmp_path):
    srv = Server(tmp_path)
    r = call(srv, "speak", text="ka-li mo, tena ru?", voice="female", seed=2)
    assert not r["isError"] and (tmp_path / r["structuredContent"]["files"][0]["path"]).exists()
    r = call(srv, "speak", dur=2.0, lang=4, mood="mumble", muffle=0.5)
    assert not r["isError"]
    assert call(srv, "speak", voice="robot")["isError"]
    r = call(srv, "compose_song", style="music_box_lullaby", bars=2, vocal="child", midi=False)["structuredContent"]
    assert any(f.endswith("stems/vocal.wav") for f in r["files"])
