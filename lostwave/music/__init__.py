"""lostwave.music - процедурная музыка: теория, инструменты, секвенсор, стили.

    import lostwave as lw
    song = lw.compose("dark_ambient", seed=3, bars=16)
    mix, stems = song.render()          # бесшовная петля + стемы (сумма стемов == mix)
    song.export("out/ambient")          # mix.wav, stems/*.wav, song.json
"""
from . import compose as composer
from . import instruments, sequencer, theory
from .compose import STYLE_DEFAULTS, STYLES, compose
from .instruments import DRUMS, INSTRUMENTS, play
from .sequencer import Note, Song, Track
from .theory import SCALES, Scale, euclid, hz, midi, progression, voice_lead

__all__ = ["composer", "instruments", "sequencer", "theory", "compose", "STYLES", "STYLE_DEFAULTS",
           "INSTRUMENTS", "DRUMS", "play", "Note", "Track", "Song", "Scale", "SCALES", "euclid", "hz", "midi",
           "progression", "voice_lead"]
