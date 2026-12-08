"""Пример: песня вручную через секвенсор (без генератора стилей).

Запуск из корня проекта:  python examples/song_by_hand.py
Результат: out/by_hand/mix.wav, stems/*.wav, song.json - бесшовная петля 4 такта.
"""
from lostwave.music import Song, euclid, voice_lead

song = Song(bpm=72, bars=4, beats_per_bar=4, seed=7, key="D", scale="phrygian", rt60=3.5)
sc = song.scale

pad = song.track("pad", "pad", gain_db=-4, reverb_send=0.5, range=(48, 72))
bass = song.track("bass", "sub", gain_db=-6, reverb_send=0.0)
box = song.track("box", "music_box", gain_db=-3, reverb_send=0.4, pan=0.2, humanize=0.3)
perc = song.track("perc", "drums", gain_db=-10, reverb_send=0.3)

prev = None
for bar, deg in enumerate([0, 1, 5, 0]):                 # i - bII - VI - i (фригийский)
    chord = voice_lead(prev, sc.chord(deg, "sus2", 3), 48, 72)
    prev = chord
    for p in chord:
        pad.add(bar * 4, 4, p, 0.6)
    bass.add(bar * 4, 4, sc.note(deg, 1), 0.8)
    for i, hit in enumerate(euclid(5, 8, bar)):          # эвклидов ритм, сдвиг по тактам
        if hit:
            box.add(bar * 4 + i / 2, 0.5, sc.note(deg + (0, 2, 4, 7)[i % 4], 5), 0.6)
    perc.add(bar * 4 + 3.5, 0.5, "rim", 0.5)

info = song.export("out/by_hand")
mix, stems = song.render()
print("loop_samples:", info["loop_samples"], "| stems:", ", ".join(stems))
