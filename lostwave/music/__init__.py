"""lostwave.music - процедурная музыка: теория, инструменты, секвенсор, стили.

    import lostwave as lw
    song = lw.compose("dark_ambient", seed=3, bars=16)
    mix, stems = song.render()          # бесшовная петля + стемы (сумма стемов == mix)
    song.export("out/ambient")          # mix.wav, stems/*.wav, song.json
    song.export("out/ambient", midi=True)   # + song.mid: ноты по дорожке на стем
"""
from . import compose as composer
from . import instruments, sequencer, smf, theory
from .compose import STYLE_DEFAULTS, STYLES, compose
from .instruments import DRUMS, INSTRUMENTS, play
from .sequencer import Note, Song, Track
from .smf import to_midi, write_midi
from .theory import SCALES, Scale, euclid, hz, midi, progression, voice_lead

__all__ = ["composer", "instruments", "sequencer", "smf", "theory", "compose", "STYLES", "STYLE_DEFAULTS",
           "INSTRUMENTS", "DRUMS", "play", "Note", "Track", "Song", "Scale", "SCALES", "euclid", "hz", "midi",
           "progression", "voice_lead", "to_midi", "write_midi"]
