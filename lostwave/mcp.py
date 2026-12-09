"""MCP-сервер lostwave (Model Context Protocol, транспорт stdio) - без зависимостей.

    lostwave mcp --out ./lostwave_out

ИИ-агент (Claude Code, Claude Desktop, Cursor...) получает инструменты:
    list_presets  - пресеты SFX и музыкальные стили с параметрами;
    render_sfx    - отрендерить пресет (несколько вариантов) в WAV;
    compose_song  - сочинить музыку: mix + стемы + song.json (+ song.mid), по желанию с голосом;
    speak         - речь на выдуманном языке;
    design_sfx    - собрать звук из слоёв по описанию (когда подходящего пресета нет);
    pack          - набор для движка (ue5 | godot | unity) с manifest.json.
Все файлы пишутся только внутри корня --out (пути наружу отклоняются).

Протокол: JSON-RPC 2.0, одно сообщение на строку в stdin/stdout; логи - в stderr.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO

from . import REGISTRY, STYLES, __version__, loudness, make, write_wav
from .core import SR, peak_db
from .designer import EXAMPLES as DESIGN_EXAMPLES
from .designer import HELP as DESIGN_HELP
from .designer import DesignError, design
from .music import STYLE_DEFAULTS, compose

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


class ToolError(Exception):
    """Ошибка инструмента: уходит агенту как результат с isError=true, а не как сбой протокола."""


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return repr(v)


def _params_of(fn: Callable) -> Dict[str, Any]:
    return {p.name: _jsonable(p.default) for p in inspect.signature(fn).parameters.values()
            if p.name != "seed" and p.default is not inspect.Parameter.empty}


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_presets",
        "description": "List lostwave SFX presets (with parameters, defaults and a one-line description) and "
                       "music styles. Call this first to choose a preset.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "render_sfx",
        "description": "Render a lostwave SFX preset to 48 kHz WAV files (one per seed) and return their paths "
                       "with duration, peak and loudness. Deterministic per seed. Use several variants and "
                       "tell the human which files to listen to.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "preset name from list_presets"},
                "seed": {"type": "integer", "minimum": 0, "default": 1},
                "variants": {"type": "integer", "minimum": 1, "maximum": 32, "default": 1,
                             "description": "seeds seed..seed+variants-1"},
                "params": {"type": "object", "description": "preset parameters, e.g. {\"material\": \"metal\"}"},
                "lufs": {"type": ["number", "null"], "description": "loudness target, e.g. -16; null = peak"},
                "out_dir": {"type": "string", "default": "sfx", "description": "folder inside the server root"},
            },
            "required": ["preset"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compose_song",
        "description": "Compose a seamless music loop in a lostwave style: mix.wav, stems/*.wav (they sum to "
                       "the mix), song.json and optionally song.mid.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": list(STYLES)},
                "seed": {"type": "integer", "minimum": 0, "default": 1},
                "bars": {"type": "integer", "minimum": 1, "maximum": 128},
                "bpm": {"type": "number", "exclusiveMinimum": 0},
                "key": {"type": "string", "description": "e.g. A, C#, Eb"},
                "scale": {"type": "string"},
                "loop": {"type": "boolean", "default": True},
                "stems": {"type": "boolean", "default": True},
                "midi": {"type": "boolean", "default": True},
                "lufs": {"type": ["number", "null"], "description": "e.g. -18; null = peak normalization"},
                "vocal": {"type": ["string", "null"], "enum": ["female", "male", "child", "old", "creature", None],
                          "description": "add a voice singing the melody in a made-up language (ballad: female)"},
                "vocal_style": {"type": "string", "enum": ["folk", "classical", "hum", "chant"], "default": "folk"},
                "lang": {"type": "integer", "minimum": 0, "description": "made-up language number (default: seed)"},
                "out_dir": {"type": "string", "description": "folder inside the server root (default: style)"},
            },
            "required": ["style"],
            "additionalProperties": False,
        },
    },
    {
        "name": "speak",
        "description": "Speech in a made-up language: sounds like a real language (consistent sounds, repeating "
                       "words, intonation) but no words can be understood. Give your own Latin-letter text "
                       "('ka-li mo, tena ru?') or leave it empty to generate dur seconds in language lang.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Latin letters; , pause  . fall  ? rise  ! exclaim"},
                "dur": {"type": "number", "exclusiveMinimum": 0, "default": 6},
                "lang": {"type": "integer", "minimum": 0, "default": 0},
                "voice": {"type": "string", "enum": ["male", "female", "child", "old", "creature"], "default": "male"},
                "mood": {"type": "string", "enum": ["calm", "angry", "scared", "sad", "pray", "mumble"],
                         "default": "calm"},
                "seed": {"type": "integer", "minimum": 0, "default": 1},
                "muffle": {"type": "number", "minimum": 0, "maximum": 1, "default": 0, "description": "behind a wall"},
                "whisper": {"type": "boolean", "default": False},
                "out_dir": {"type": "string", "default": "voice"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "design_sfx",
        "description": "Build a sound that no preset covers from layers (noise, tone, hit on a material body, "
                       "crackle, or any preset), each with envelope, filters, pitch curves, pan, drive. "
                       "Render a few seeds, ask the human which is closest, then edit ONE layer at a time "
                       "(other layers keep their sound). Spec format:\n" + DESIGN_HELP
                       + "Example: " + json.dumps(DESIGN_EXAMPLES["bottle_on_table"], separators=(",", ":")),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {"type": "object", "description": "{layers: [...], dur?, fx?, peak_db?, loop?}"},
                "name": {"type": "string", "default": "design", "description": "file name stem"},
                "seed": {"type": "integer", "minimum": 0, "default": 1},
                "variants": {"type": "integer", "minimum": 1, "maximum": 16, "default": 1},
                "lufs": {"type": ["number", "null"], "description": "loudness target, e.g. -16; null = peak"},
                "out_dir": {"type": "string", "default": "design"},
            },
            "required": ["spec"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pack",
        "description": "Build a sound pack for a game engine (SFX variants + music with stems) with "
                       "manifest.json. Slow for all presets and styles (minutes); narrow it with presets/styles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {"type": "string", "enum": ["ue5", "godot", "unity"]},
                "presets": {"type": "array", "items": {"type": "string"}, "description": "default: all"},
                "styles": {"type": "array", "items": {"type": "string"}, "description": "default: all"},
                "variants": {"type": "integer", "minimum": 1, "maximum": 16, "default": 4},
                "bars": {"type": "integer", "minimum": 1, "maximum": 128},
                "seed": {"type": "integer", "minimum": 0, "default": 1},
                "lufs": {"type": "boolean", "default": True},
                "out_dir": {"type": "string", "default": "pack"},
            },
            "required": ["engine"],
            "additionalProperties": False,
        },
    },
]


class Server:
    """Обработчик сообщений MCP. root - папка, внутри которой разрешено писать файлы."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    # ------------------------------------------------------------ пути
    def _dir(self, rel: Optional[str], default: str) -> Path:
        p = (self.root / (rel or default)).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"out_dir must stay inside the server root {self.root}")
        return p

    def _rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    # ------------------------------------------------------------ инструменты
    def list_presets(self) -> Dict[str, Any]:
        sfx = {}
        for name in sorted(REGISTRY):
            fn = REGISTRY[name]
            sfx[name] = {"description": (fn.__doc__ or "").strip().splitlines()[0], "params": _params_of(fn)}
        styles = {name: {"description": (fn.__doc__ or "").strip().splitlines()[0],
                         "defaults": _jsonable(STYLE_DEFAULTS.get(name, {}))} for name, fn in STYLES.items()}
        return {"sample_rate": SR, "sfx": sfx, "styles": styles,
                "loudness_targets": {"sfx_lufs": loudness.SFX_LUFS, "music_lufs": loudness.MUSIC_LUFS}}

    def render_sfx(self, preset: str, seed: int = 1, variants: int = 1, params: Optional[Dict[str, Any]] = None,
                   lufs: Optional[float] = None, out_dir: str = "sfx") -> Dict[str, Any]:
        if preset not in REGISTRY:
            raise ToolError(f"unknown preset {preset!r}; available: {', '.join(sorted(REGISTRY))}")
        out = self._dir(out_dir, "sfx")
        files = []
        for i in range(int(variants)):
            s = int(seed) + i
            try:
                x = make(preset, seed=s, lufs=lufs, **(params or {}))
            except (TypeError, ValueError) as e:
                raise ToolError(str(e)) from e
            p = write_wav(out / f"{preset}_seed{s}.wav", x)
            files.append({"path": self._rel(p), "seed": s, "seconds": round(len(x) / SR, 3),
                          "channels": 1 if x.ndim == 1 else int(x.shape[1]),
                          "peak_db": round(peak_db(x), 2), "lufs": round(loudness.lufs(x), 2)})
        return {"root": str(self.root), "files": files}

    def design_sfx(self, spec: Dict[str, Any], name: str = "design", seed: int = 1, variants: int = 1,
                   lufs: Optional[float] = None, out_dir: str = "design") -> Dict[str, Any]:
        out = self._dir(out_dir, "design")
        stem = "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_") or "design"
        files = []
        for i in range(int(variants)):
            s = int(seed) + i
            try:
                x = design(spec, seed=s)
            except DesignError as e:
                raise ToolError(f"spec: {e}") from e
            if lufs is not None:
                x = loudness.normalize(x, float(lufs), loop=bool(spec.get("loop", False)))
            p = write_wav(out / f"{stem}_seed{s}.wav", x)
            files.append({"path": self._rel(p), "seed": s, "seconds": round(len(x) / SR, 3),
                          "channels": 1 if x.ndim == 1 else int(x.shape[1]),
                          "peak_db": round(peak_db(x), 2), "lufs": round(loudness.lufs(x), 2)})
        return {"root": str(self.root), "files": files}

    def compose_song(self, style: str, seed: int = 1, bars: Optional[int] = None, bpm: Optional[float] = None,
                     key: Optional[str] = None, scale: Optional[str] = None, loop: bool = True,
                     stems: bool = True, midi: bool = True, lufs: Optional[float] = None,
                     vocal: Optional[str] = None, vocal_style: str = "folk", lang: Optional[int] = None,
                     out_dir: Optional[str] = None) -> Dict[str, Any]:
        if style not in STYLES:
            raise ToolError(f"unknown style {style!r}; available: {', '.join(STYLES)}")
        out = self._dir(out_dir, f"music/{style}_seed{int(seed)}")
        try:
            song = compose(style, seed=int(seed), bars=bars, bpm=bpm, key=key, scale=scale, vocal=vocal,
                           vocal_style=vocal_style, lang=lang)
        except (TypeError, ValueError) as e:
            raise ToolError(str(e)) from e
        info = song.export(out, loop=loop, stems=stems, lufs=lufs, midi=midi)
        files = [self._rel(out / "mix.wav"), self._rel(out / "song.json")]
        files += [self._rel(out / s["file"]) for s in info["stems"]]
        if midi:
            files.append(self._rel(out / "song.mid"))
        keys = ("style", "seed", "bpm", "bars", "beats_per_bar", "key", "scale", "loop", "loop_samples",
                "loop_seconds")
        return {"root": str(self.root), "song": {k: info.get(k) for k in keys}, "files": files}

    def speak(self, text: str = "", dur: float = 6.0, lang: int = 0, voice: str = "male", mood: str = "calm",
              seed: int = 1, muffle: float = 0.0, whisper: bool = False, out_dir: str = "voice") -> Dict[str, Any]:
        from . import voice as V
        out = self._dir(out_dir, "voice")
        try:
            if text.strip():
                x = V.speak(text, voice=voice, mood=mood, seed=int(seed), muffle=muffle, whisper=whisper)
            else:
                x = V.babble(seed=int(seed), dur=dur, lang=lang, voice=voice, mood=mood, muffle=muffle,
                             whisper=whisper)
        except ValueError as e:
            raise ToolError(str(e)) from e
        name = f"speech_{voice}_{mood}_seed{int(seed)}.wav"
        p = write_wav(out / name, x)
        return {"root": str(self.root), "files": [{"path": self._rel(p), "seconds": round(len(x) / SR, 3),
                                                   "lufs": round(loudness.lufs(x), 2)}]}

    def pack(self, engine: str, presets: Optional[List[str]] = None, styles: Optional[List[str]] = None,
             variants: int = 4, bars: Optional[int] = None, seed: int = 1, lufs: bool = True,
             out_dir: str = "pack") -> Dict[str, Any]:
        from .pack import build
        out = self._dir(out_dir, "pack")
        try:
            m = build(engine, out, presets=presets, variants=variants, styles=styles, bars=bars, seed=seed,
                      lufs=lufs)
        except ValueError as e:
            raise ToolError(str(e)) from e
        return {"root": str(self.root), "manifest": self._rel(out / "manifest.json"),
                "sfx": [s["preset"] for s in m["sfx"]], "music": [s["style"] for s in m["music"]],
                "files": sum(len(s["files"]) for s in m["sfx"]) + sum(2 + len(s["stems"]) for s in m["music"])}

    # ------------------------------------------------------------ JSON-RPC
    def handle(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Одно входящее сообщение -> ответ (None для уведомлений)."""
        mid = msg.get("id")
        method = msg.get("method")
        if mid is None:  # уведомление (notifications/initialized и т.п.) - ответа нет
            return None
        try:
            result = self._dispatch(method, msg.get("params") or {})
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": e.message}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: Optional[str], params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            want = params.get("protocolVersion")
            return {"protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "lostwave", "version": __version__},
                    "instructions": "Procedural horror game audio. Call list_presets, then render_sfx or "
                                    "compose_song. You cannot hear the result: report file paths and which "
                                    "ones the human should listen to. 'rope' is rope/cable friction, not a "
                                    "door creak."}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call(params.get("name"), params.get("arguments") or {})
        raise _RpcError(-32601, f"method not found: {method}")

    def _call(self, name: Optional[str], args: Dict[str, Any]) -> Dict[str, Any]:
        fn = {"list_presets": self.list_presets, "render_sfx": self.render_sfx,
              "compose_song": self.compose_song, "speak": self.speak, "pack": self.pack,
              "design_sfx": self.design_sfx}.get(name or "")
        if fn is None:
            raise _RpcError(-32602, f"unknown tool: {name}")
        try:
            data = fn(**args)
        except ToolError as e:
            return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
        except TypeError as e:  # лишние/неверные аргументы
            return {"content": [{"type": "text", "text": f"error: bad arguments: {e}"}], "isError": True}
        text = json.dumps(data, ensure_ascii=False, indent=1)
        return {"content": [{"type": "text", "text": text}], "structuredContent": data, "isError": False}


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def serve(root: Path, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    """Цикл stdio: читаем строки JSON-RPC, отвечаем по строке. Конец stdin - выход."""
    srv = Server(root)
    print(f"lostwave MCP server {__version__}, root {srv.root}", file=sys.stderr)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: Optional[Dict[str, Any]] = {"jsonrpc": "2.0", "id": None,
                                               "error": {"code": -32700, "message": "parse error"}}
        else:
            if isinstance(msg, list):  # пакет (batch) из старых версий протокола
                replies = [r for r in (srv.handle(m) for m in msg) if r is not None]
                reply = replies or None  # type: ignore[assignment]
            else:
                reply = srv.handle(msg)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")  # ASCII-JSON: не зависит от кодировки консоли
            stdout.flush()
