"""Пример: собрать СВОЙ звук из кирпичиков - «электрический разряд / искрит щиток».

Запуск из корня проекта:  python examples/custom_sound.py
"""
import numpy as np

import lostwave as lw
from lostwave import env, fx, osc
from lostwave.core import Canvas, n_of

rng = lw.core.rng_from(7)          # seed -> воспроизводимо
dur = 1.2

# 1) тело: FM-зуммер, питч «срывается» вниз
f = 900 * 2 ** (-1.5 * np.linspace(0, 1, n_of(dur)))
buzz = osc.fm(f, ratio=1.41, index=env.points([(0, 6), (dur, 0.5)], dur), dur=dur, rng=rng)

# 2) текстура: шум, прерываемый случайным гейтом (треск)
gate = (env.drift(dur, 40, rng) > 0.2).astype(float)
gate = fx.filt(gate, "lowpass", 800)
crackle = osc.noise(dur, "white", rng) * gate

# 3) щелчки-искры на холсте
c = Canvas(dur)
for t in np.sort(rng.uniform(0, dur * 0.8, 9)):
    spark = fx.filt(osc.noise(0.02, "white", rng) * env.perc(0.02, 0.0003, 0.004), "highpass", 3000)
    c.add(spark, t, rng.uniform(0.3, 1.0))

x = lw.mix(buzz * 0.5, crackle * 0.5, c.result()[: n_of(dur)])
x = fx.sat(x, 4.0)                              # грязь
x = fx.filt(x, "highpass", 200)
x = x * env.perc(dur, 0.002, 0.5)               # общая огибающая
x = fx.reverb(x, rt60=1.0, mix=0.2, seed=3)     # пространство
x = lw.normalize(lw.fade(x), -2)

lw.write_wav("out/custom_spark.wav", x)
print("out/custom_spark.wav", len(x) / lw.SR, "s")
