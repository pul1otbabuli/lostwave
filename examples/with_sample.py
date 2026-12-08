"""Пример: реальная запись + синтез. Ничего не скачивает - передайте путь к СВОЕМУ WAV (например, CC0).

Запуск из корня проекта:
    python examples/with_sample.py путь/к/записи.wav [путь/к/IR.wav]

Что делает:
  1. подмешивает запись тихим слоем под синтетическое трение верёвки (rope) -> out/sample/rope_layered.wav;
  2. гранулярно пересобирает запись в 6 вариантов -> out/sample/grain_01.wav ...;
  3. если указана IR (импульсная характеристика помещения) - кладёт звук в это помещение.
"""
import sys
from pathlib import Path

import lostwave as lw

if len(sys.argv) < 2:
    sys.exit("usage: python examples/with_sample.py recording.wav [room_ir.wav]")

out = Path("out/sample")
rec = lw.sample.load(sys.argv[1])
print(f"recording: {len(rec) / lw.SR:.2f} s, channels: {1 if rec.ndim == 1 else rec.shape[1]}")

dry = lw.make("rope", seed=3, room=0)                              # сухой синтез
layered = lw.sample.underlay(dry, rec, gain_db=-9, highpass=120)    # запись на 9 дБ тише синтеза
lw.write_wav(out / "rope_layered.wav", lw.normalize(lw.fade(layered, 0.005, 0.05), -3))

for i, v in enumerate(lw.sample.variants(rec, n=6, dur=2.0, grain=0.06, pitch_spread=3.0), 1):
    lw.write_wav(out / f"grain_{i:02d}.wav", v)

if len(sys.argv) > 2:
    ir = lw.sample.load_ir(sys.argv[2])
    wet = lw.sample.convolve(layered, ir, mix=0.35)
    lw.write_wav(out / "rope_in_room.wav", lw.normalize(lw.fade(wet, 0.005, 0.2), -3))

print("done ->", out)
