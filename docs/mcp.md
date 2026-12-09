# lostwave as an MCP server

`lostwave mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server over stdio, so an AI agent
(Claude Code, Claude Desktop, Cursor and other MCP clients) can render sounds directly. It is part of the normal
install: no extra dependencies.

```bash
pip install lostwave
lostwave mcp --out ./lostwave_out      # the agent's client starts this for you; it waits on stdin
```

## Tools

| Tool | What it does |
|---|---|
| `list_presets` | every SFX preset with parameters, defaults and a one-line description; music styles |
| `render_sfx` | `preset`, `seed`, `variants`, `params`, `lufs`, `out_dir` → WAV files with duration, peak and LUFS |
| `compose_song` | `style`, `seed`, `bars`, `bpm`, `key`, `scale`, `loop`, `stems`, `midi`, `lufs` → mix, stems, `song.json`, `song.mid` |
| `design_sfx` | `spec` (layers, see [design.md](design.md)), `name`, `seed`, `variants`, `lufs`, `out_dir` → WAV files; for sounds no preset covers |
| `pack` | `engine` (`ue5`/`godot`/`unity`), `presets`, `styles`, `variants`, `bars`, `seed`, `lufs` → engine pack + `manifest.json` |

Files are written **only inside the `--out` folder**; an `out_dir` that points outside it is rejected. Results
contain paths relative to that folder. The server cannot play audio, and neither can the agent: ask it to tell you
which files to listen to.

## Connect a client

Claude Code:

```bash
claude mcp add lostwave -- lostwave mcp --out /path/to/your/game/RawAudio
```

Claude Desktop, Cursor and other clients that use a JSON config (`mcpServers`):

```json
{
  "mcpServers": {
    "lostwave": {
      "command": "lostwave",
      "args": ["mcp", "--out", "/path/to/your/game/RawAudio"]
    }
  }
}
```

If `lostwave` is not on the client's `PATH`, use the full path to your Python and `["-m", "lostwave", "mcp", ...]`.

## Status

The server is tested in CI with raw JSON-RPC over stdio, and was checked by hand with the official MCP Python SDK
client (handshake, `tools/list`, `tools/call`, path-escape rejection). It has **not yet been tried inside Claude
Desktop or Cursor**; reports are welcome in the issues. Protocol versions answered: 2025-06-18, 2025-03-26,
2024-11-05.

For agents that prefer plain shell commands, see the [Claude skill](../integrations/claude-skill/SKILL.md) and
[`llms.txt`](../llms.txt).
