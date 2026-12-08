# Engine integrations

| Engine | Guide | Script | Tested in the engine |
|---|---|---|---|
| Unreal Engine 5 | [docs/ue5.md](../docs/ue5.md) | Blueprint / MetaSounds steps | **no** (standard workflow, not yet verified in the editor) |
| Godot 4.3+ | [docs/godot.md](../docs/godot.md) | [godot/lostwave_song.gd](godot/lostwave_song.gd) | **no** |
| Unity | [docs/unity.md](../docs/unity.md) | [unity/LostwaveSong.cs](unity/LostwaveSong.cs) | **no** |

All of them read `song.json` (written by `Song.export` and `lostwave pack`). Fixes from people who ran them are very
welcome.

## AI agents

- [claude-skill/SKILL.md](claude-skill/SKILL.md): a Claude skill (also readable by other agents) that maps requests
  like "door slam", "chase music" or "VHS found-footage bed" to presets, and tells the agent to report which files a
  human should listen to. Install for Claude Code: copy the folder to `~/.claude/skills/lostwave/`.
- [`llms.txt`](../llms.txt): compact API and preset reference for LLMs.
- [`AGENTS.md`](../AGENTS.md): rules for coding agents contributing to this repository.

