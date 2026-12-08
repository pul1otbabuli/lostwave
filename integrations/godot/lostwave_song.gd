# lostwave_song.gd - plays a lostwave song (mix or stems) in sync in Godot 4.3+.
# NOT TESTED IN GODOT by the lostwave authors: written from the Godot 4.3 docs. Please report issues.
#
# Usage: add an AudioStreamPlayer node, attach this script, set `song_dir` to the folder with song.json,
# e.g. "res://audio/music/dark_ambient" (the layout produced by `lostwave pack --engine godot`).
extends AudioStreamPlayer

@export_dir var song_dir: String = "res://audio/music/dark_ambient"
@export var use_stems: bool = true

var info: Dictionary = {}
var _index := {}          # stem name -> index in AudioStreamSynchronized


func _ready() -> void:
	info = JSON.parse_string(FileAccess.get_file_as_string(song_dir.path_join("song.json")))
	if info == null:
		push_error("lostwave: cannot read song.json in " + song_dir)
		return
	var loop_samples := int(info["loop_samples"])
	if use_stems and info.get("stems", []).size() > 0:
		var sync := AudioStreamSynchronized.new()   # all sub-streams start on the same sample
		var stems: Array = info["stems"]
		sync.stream_count = stems.size()
		for i in stems.size():
			var wav := _load_loop(stems[i]["file"], loop_samples)
			sync.set_sync_stream(i, wav)
			sync.set_sync_stream_volume(i, 0.0)
			_index[stems[i]["name"]] = i
		stream = sync
	else:
		stream = _load_loop(info.get("mix", "mix.wav"), loop_samples)
	play()


func _load_loop(rel: String, loop_samples: int) -> AudioStreamWAV:
	var wav: AudioStreamWAV = load(song_dir.path_join(rel))
	if info.get("loop", true):
		wav.loop_mode = AudioStreamWAV.LOOP_FORWARD
		wav.loop_begin = 0
		wav.loop_end = loop_samples        # exact loop length in samples from song.json
	return wav


## Turn a stem on/off (adaptive music): set_stem("drums", false)
func set_stem(stem_name: String, on: bool, volume_db: float = 0.0) -> void:
	if not _index.has(stem_name) or not (stream is AudioStreamSynchronized):
		return
	(stream as AudioStreamSynchronized).set_sync_stream_volume(_index[stem_name], volume_db if on else -80.0)


## Seconds per bar, for scheduling gameplay events on the music grid.
func bar_seconds() -> float:
	return float(info["beats_per_bar"]) * 60.0 / float(info["bpm"])


## Seconds until the next bar line (use with a Timer to switch stems on the bar).
func time_to_next_bar() -> float:
	var pos := get_playback_position() + AudioServer.get_time_since_last_mix() - AudioServer.get_output_latency()
	var bar := bar_seconds()
	return bar - fposmod(pos, bar)
