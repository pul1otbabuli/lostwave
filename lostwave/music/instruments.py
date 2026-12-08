"""Инструменты. Собраны только из кирпичиков lostwave (osc, env, fx) - никаких голых sin * exp(-t).

Единая сигнатура: ``inst(pitch, dur, vel, rng, **kw) -> np.ndarray`` (моно).
  * тональные: pitch - частота в Гц; ударные (``drums``): pitch - имя ('kick', 'snare', ...);
  * dur - длительность ноты в секундах (до снятия), vel - сила 0..1, rng - numpy Generator;
  * возвращается звук ВМЕСТЕ с хвостом релиза; начинается и заканчивается нулём (без щелчков).
"""
from __future__ import annotations

from typing import Callable, Dict, Union

import numpy as np

from .. import env, fx, osc
from ..core import SR, Seed, Signal, fade, n_of, rng_from, t_axis

Instrument = Callable[..., Signal]
INSTRUMENTS: Dict[str, Instrument] = {}
"""Тональные инструменты по имени + 'drums' (ударные по имени)."""
DRUMS: Dict[str, Instrument] = {}
"""Ударные по имени: f(dur, vel, rng, **kw)."""


def _reg(table: Dict[str, Instrument]):
    def deco(fn: Instrument) -> Instrument:
        table[fn.__name__] = fn
        return fn
    return deco


def _amp(vel: float) -> float:
    """Velocity -> громкость (слегка выпуклая кривая, как у живого исполнения)."""
    return float(np.clip(vel, 0.0, 1.0)) ** 1.4


def _end(x: Signal, fin: float = 0.002, fout: float = 0.03) -> Signal:
    """Гарантировать ноль в начале и в конце."""
    return fade(x, fin, min(fout, len(x) / SR / 3))


def _damper(total: float, dur: float, release: float) -> Signal:
    """Огибающая демпфера: 1 до снятия ноты, затем быстрый плавный спад за release."""
    t = t_axis(n_of(total))
    k = np.clip((t - dur) / max(release, 1e-3), 0.0, 1.0)
    return np.cos(k * np.pi / 2) ** 2


# ================================================================= тональные
@_reg(INSTRUMENTS)
def pad(freq: float, dur: float, vel: float = 0.7, rng: Seed = None, attack: float = 0.9,
        release: float = 2.0, voices: int = 6, detune: float = 14.0, bright: float = 0.45) -> Signal:
    """Пэд: детюн-пилы (voices, ±detune центов) + суб, фильтр раскрывается с атакой и «дышит» дрейфом."""
    r = rng_from(rng)
    total = dur + release
    n = n_of(total)
    wob = 1 + 0.0025 * env.drift(total, 0.3, r)
    saws = np.zeros(n)
    for c in np.linspace(-detune, detune, max(int(voices), 1)) + r.uniform(-3, 3, max(int(voices), 1)):
        saws += osc.saw(freq * 2 ** (c / 1200) * wob, total, r)
    saws /= max(int(voices), 1) ** 0.5
    sub = osc.tri(freq / 2 * wob, total, r) * 0.35
    e = env.adsr(total, a=min(attack, total / 3), d=0.6, s=0.85, r=min(release, total / 2))
    cut = freq * (1.5 + 7 * bright * vel) * (0.35 + 0.65 * e) * 2 ** (0.6 * env.drift(total, 0.25, r))
    x = fx.filt(saws + sub, "lowpass", np.minimum(cut, 9000), q=0.9, order=2, block=512)
    return _end(fx.sat(x * 0.6, 1.3) * e * _amp(vel))


@_reg(INSTRUMENTS)
def strings(freq: float, dur: float, vel: float = 0.7, rng: Seed = None, attack: float = 0.35,
            release: float = 0.8) -> Signal:
    """Струнные (секция): три пилы с отложенным вибрато, корпусные резонансы, шум смычка, медленная атака."""
    r = rng_from(rng)
    total = dur + release
    n = n_of(total)
    t = t_axis(n)
    vib_depth = 0.12 * np.clip((t - 0.25) / 0.6, 0, 1)  # полутона, вибрато вступает не сразу
    x = np.zeros(n)
    for _ in range(3):
        vib = env.lfo(total, r.uniform(4.8, 5.8), phase=r.random()) * vib_depth
        # 2**(x/12) через exp: то же число, но заметно быстрее на длинных нотах
        f = freq * np.exp((vib + r.uniform(-0.06, 0.06)) * (np.log(2) / 12)) * (1 + 0.002 * env.drift(total, 1.5, r))
        x += osc.saw(f, total, r)
    bow = fx.filt(osc.noise(total, "white", r), "bandpass", min(freq * 6, 9000), q=1.2) * 0.08
    e = env.adsr(total, a=min(attack, total / 3), d=0.3, s=0.9, r=min(release, total / 2), power=1.5)
    x = (x / 3 + bow) * e
    for fc, g in ((280, 4.0), (1150, 3.0), (2900, 2.5)):
        x = fx.filt(x, "peak", fc, q=1.4, gain_db=g)
    x = fx.filt(x, "lowpass", 2500 + 4000 * vel, order=2)
    x = fx.filt(x, "highpass", 90)
    return _end(x * 0.5 * _amp(vel))


VOWELS = {"aa": ((800, 1150, 2900), (1.0, 0.5, 0.25)),
          "oo": ((450, 800, 2830), (1.0, 0.35, 0.1)),
          "ee": ((350, 2000, 2800), (1.0, 0.3, 0.2))}
"""Форманты гласных: частоты F1-F3 и их громкости."""


@_reg(INSTRUMENTS)
def choir(freq: float, dur: float, vel: float = 0.6, rng: Seed = None, vowel: str = "aa",
          attack: float = 0.6, release: float = 1.4) -> Signal:
    """Хор «аа»: 4 голоса (пила с вибрато и джиттером + дыхание) через форманты гласной."""
    r = rng_from(rng)
    total = dur + release
    n = n_of(total)
    src = np.zeros(n)
    for _ in range(4):
        vib = env.lfo(total, r.uniform(4.5, 6.0), phase=r.random()) * 0.15
        jit = env.drift(total, 6.0, r) * 0.05
        src += osc.saw(freq * 2 ** ((vib + jit + r.uniform(-0.1, 0.1)) / 12), total, r)
    src = src / 4 + osc.noise(total, "white", r) * 0.12
    (f1, f2, f3), (g1, g2, g3) = VOWELS.get(vowel, VOWELS["aa"])
    move = 2 ** (0.05 * env.drift(total, 0.4, r))  # гласная чуть «плывёт»
    x = (fx.filt(src, "bandpass", f1 * move, q=6, block=512) * g1
         + fx.filt(src, "bandpass", f2 * move, q=9, block=512) * g2
         + fx.filt(src, "bandpass", f3, q=12) * g3)
    e = env.adsr(total, a=min(attack, total / 3), d=0.4, s=0.9, r=min(release, total / 2), power=1.5)
    return _end(fx.filt(x, "highpass", 120) * e * 2.0 * _amp(vel))


TINE_RATIOS = (1.0, 6.267, 17.547)
"""Моды консольной балки (язычок гребёнки музыкальной шкатулки): 1 : 6.27 : 17.55."""


@_reg(INSTRUMENTS)
def music_box(freq: float, dur: float, vel: float = 0.7, rng: Seed = None, detune_cents: float = 0.0,
              ring: float = 1.0) -> Signal:
    """Музыкальная шкатулка: модальная модель язычка гребёнки (негармоничные частичные 1 : 6.27 : 17.55),
    дублет основной моды (биения), щелчок штифта, резонанс корпуса. Слегка расстроена всегда;
    detune_cents - дополнительная расстройка (деградация). Звенит независимо от dur."""
    r = rng_from(rng)
    f = freq * 2 ** ((detune_cents + r.normal(0, 3.0)) / 1200)
    tau = float(np.clip(1.4 * (500 / f) ** 0.6, 0.25, 1.8)) * ring
    total = max(dur, 4.5 * tau) + 0.05
    beat = 1 + r.uniform(0.0008, 0.002)
    freqs = [f, f * beat, f * TINE_RATIOS[1] * (1 + r.normal(0, 0.004)), f * TINE_RATIOS[2]]
    taus = [tau, tau * 0.8, tau * 0.18, tau * 0.06]
    bright = 0.25 + 0.5 * vel
    amps = [0.7, 0.35, 0.45 * bright, 0.25 * bright]
    x = osc.modal(freqs, taus, amps, total, r)
    pin = fx.filt(osc.noise(0.006, "white", r) * env.perc(0.006, 0.0002, 0.0015), "highpass", 2500)
    x[: len(pin)] += pin * 0.25 * vel
    x = fx.filt(x, "peak", 650, q=1.0, gain_db=3.0)  # деревянный корпус
    x = fx.filt(x, "highpass", 180)
    return _end(x * _amp(vel), 0.0005, 0.1)


@_reg(INSTRUMENTS)
def felt_piano(freq: float, dur: float, vel: float = 0.6, rng: Seed = None, release: float = 0.45,
               felt: float = 0.7) -> Signal:
    """Фортепиано с фетром (приглушённое): аддитивная модель струны с инегармоничностью
    f_n = n·f0·sqrt(1 + B·n²), мягкий молоточек (felt 0..1 срезает верхние частичные), точка удара 1/8,
    две струны в унисон (биения), двухступенчатое затухание, высокие ноты гаснут быстрее, демпфер."""
    r = rng_from(rng)
    total = dur + release
    B = float(np.clip(1.2e-4 * (freq / 110) ** 1.6, 5e-5, 4e-3))
    base_tau = float(np.clip(3.5 * (220 / freq) ** 0.65, 0.35, 9.0))
    fc = (700 + 3000 * vel) * (1.6 - felt)
    freqs, taus, amps = [], [], []
    for k in range(1, 20):
        fk = k * freq * np.sqrt(1 + B * k * k)
        if fk > 12000:
            break
        a = np.exp(-fk / fc) / k ** 0.7 * abs(np.sin(np.pi * k / 8.2))
        if a < 1e-4:
            continue
        tk = base_tau / (1 + 0.45 * (k - 1))
        for det in (1.0, 1 + r.uniform(0.0002, 0.0007)):  # две струны в унисоне
            freqs += [fk * det, fk * det]
            taus += [tk * 0.22, tk * 1.4]  # быстрый «удар» + долгое «послезвучие»
            amps += [a * 0.55, a * 0.45]
    x = osc.modal(freqs, taus, amps, total, r) * _damper(total, dur, release)
    thump = fx.filt(osc.noise(0.05, "white", r) * env.perc(0.05, 0.0008, 0.012), "lowpass", 500, order=2)
    x[: len(thump)] += thump * 0.25 * vel
    x = fx.filt(x, "lowpass", 1800 + 5000 * vel * (1.2 - felt), order=1)
    return _end(x * 0.5 * _amp(vel), 0.0005, 0.05)


@_reg(INSTRUMENTS)
def pluck(freq: float, dur: float, vel: float = 0.7, rng: Seed = None, release: float = 0.25,
          bright: float = 0.6) -> Signal:
    """Щипок струны: гармонические моды (верхние гаснут быстрее), гребёнка точки щипка, шум медиатора."""
    r = rng_from(rng)
    total = dur + release
    tau0 = float(np.clip(1.2 * (220 / freq) ** 0.5, 0.15, 2.5))
    pos = r.uniform(0.12, 0.2)
    ks = np.arange(1, 25)
    ks = ks[ks * freq < 14000]
    amps = (1 / ks) * np.abs(np.sin(np.pi * ks * pos)) * np.exp(-ks * (1 - bright * vel) * 0.25)
    taus = tau0 / (1 + 0.9 * (ks - 1))
    x = osc.modal(ks * freq * (1 + r.normal(0, 0.0005, len(ks))), taus, amps, total, r)
    x *= _damper(total, dur, release)
    pick = fx.filt(osc.noise(0.004, "white", r), "highpass", 2000) * env.perc(0.004, 0.0002, 0.001)
    x[: len(pick)] += pick * 0.3 * vel
    return _end(x * _amp(vel), 0.0005, 0.03)


@_reg(INSTRUMENTS)
def bass(freq: float, dur: float, vel: float = 0.8, rng: Seed = None, release: float = 0.15,
         drive: float = 2.0) -> Signal:
    """Бас: пила + узкий пульс, фильтр с быстрой огибающей (щелчок атаки), насыщение, суб-треугольник."""
    r = rng_from(rng)
    total = dur + release
    t = t_axis(n_of(total))
    x = osc.saw(freq, total, r) * 0.6 + osc.square(freq * 1.003, total, 0.3, r) * 0.4
    cut = freq * (1.5 + 10 * vel * np.exp(-t / 0.09))
    x = fx.filt(x, "lowpass", np.minimum(cut, 8000), q=1.6, order=2)
    x = fx.sat(x, drive) * 0.7 + osc.tri(freq / 2, total, r) * 0.4
    e = env.adsr(total, a=0.004, d=0.15, s=0.75, r=min(release, total / 2))
    return _end(x * e * _amp(vel), 0.001, 0.02)


@_reg(INSTRUMENTS)
def sub(freq: float, dur: float, vel: float = 0.8, rng: Seed = None, release: float = 0.4) -> Signal:
    """Суб-бас: треугольник через мягкое насыщение (слышен и на маленьких динамиках), плавная атака."""
    r = rng_from(rng)
    total = dur + release
    x = osc.tri(freq * (1 + 0.002 * env.drift(total, 0.5, r)), total, r)
    x = fx.filt(fx.sat(x, 1.4), "lowpass", 400, order=2)
    e = env.adsr(total, a=0.03, d=0.2, s=0.9, r=min(release, total / 2))
    return _end(x * e * _amp(vel))


@_reg(INSTRUMENTS)
def stab(freq: float, dur: float, vel: float = 0.8, rng: Seed = None, release: float = 0.35) -> Signal:
    """Стаб: широкий детюн пил + пульс октавой ниже, очень быстрая огибающая фильтра, перегруз."""
    r = rng_from(rng)
    total = dur + release
    t = t_axis(n_of(total))
    x = np.zeros(n_of(total))
    for c in (-25, -9, 0, 11, 23):
        x += osc.saw(freq * 2 ** ((c + r.normal(0, 2)) / 1200), total, r)
    x = x / 5 + osc.square(freq / 2, total, 0.45, r) * 0.4
    cut = freq * (1.2 + 14 * vel * np.exp(-t / 0.05))
    x = fx.sat(fx.filt(x, "lowpass", np.minimum(cut, 10000), q=1.1, order=2), 2.5)
    e = env.perc(total, 0.003, 0.18 + 0.3 * min(dur, 1.0)) * _damper(total, dur, release)
    return _end(fx.dc_block(x) * e * _amp(vel), 0.001, 0.03)


# ================================================================= ударные
def _pitch_drop(f0: float, f1: float, bend: float, total: float) -> Signal:
    return f1 + (f0 - f1) * env.decay(total, bend)


@_reg(DRUMS)
def kick(dur: float = 0.5, vel: float = 0.9, rng: Seed = None, tune: float = 1.0) -> Signal:
    """Бочка: синус с падением высоты 150 -> 46 Гц, щелчок колотушки, насыщение."""
    r = rng_from(rng)
    total = 0.55
    body = osc.sine(_pitch_drop(150 * tune, 46 * tune, 0.03, total), total, r, phase=0.0)
    body *= env.perc(total, 0.001, 0.2)
    click = fx.filt(osc.noise(0.006, "white", r) * env.perc(0.006, 0.0002, 0.0015), "highpass", 2500)
    body[: len(click)] += click * 0.35
    return _end(fx.sat(body, 1.6) * _amp(vel), 0.0005, 0.05)


@_reg(DRUMS)
def snare(dur: float = 0.3, vel: float = 0.8, rng: Seed = None) -> Signal:
    """Малый: две моды мембраны + шум пружин (полоса 1.5-9 кГц), разные затухания."""
    r = rng_from(rng)
    total = 0.42
    body = osc.modal([r.uniform(175, 195), r.uniform(320, 345)], [0.07, 0.045], [0.8, 0.45], total, r)
    wires = fx.filt(osc.noise(total, "white", r), "bandpass", 4200, q=0.6)
    wires = fx.filt(wires, "highpass", 1500) * env.perc(total, 0.0008, 0.09 + 0.05 * vel)
    return _end(fx.sat(body * env.perc(total, 0.0005, 0.12) + wires * 1.2, 1.5) * _amp(vel), 0.0005, 0.05)


def _metal_hat(total: float, tau: float, vel: float, r: np.random.Generator) -> Signal:
    ratios = np.array([1.0, 1.483, 1.932, 2.546, 2.630, 3.897])
    x = np.zeros(n_of(total))
    base = r.uniform(320, 360)
    for k in ratios:
        x += osc.square(base * k * (1 + r.normal(0, 0.002)), total, 0.5, r)
    x = fx.filt(fx.filt(x, "bandpass", 9500, q=0.9), "highpass", 7000)
    x += fx.filt(osc.noise(total, "white", r), "highpass", 8000) * 0.4
    return _end(x * env.perc(total, 0.0005, tau) * 0.6 * _amp(vel), 0.0003, 0.02)


@_reg(DRUMS)
def hat_closed(dur: float = 0.1, vel: float = 0.6, rng: Seed = None) -> Signal:
    """Закрытый хэт: шесть негармоничных прямоугольников (металл) через полосу 7-12 кГц, короткий."""
    return _metal_hat(0.14, 0.025 + 0.015 * vel, vel, rng_from(rng))


@_reg(DRUMS)
def hat_open(dur: float = 0.5, vel: float = 0.6, rng: Seed = None) -> Signal:
    """Открытый хэт: тот же металл, длинное затухание."""
    return _metal_hat(0.9, 0.22, vel, rng_from(rng))


def _tom(f: float, vel: float, r: np.random.Generator) -> Signal:
    total = 0.9
    body = osc.sine(_pitch_drop(f * 1.6, f, 0.04, total), total, r) * env.perc(total, 0.001, 0.28)
    over = osc.modal([f * 1.59, f * 2.14], [0.12, 0.07], [0.25, 0.12], total, r)
    skin = fx.filt(osc.noise(0.05, "white", r), "lowpass", 1200) * env.perc(0.05, 0.0005, 0.01)
    x = body + over
    x[: len(skin)] += skin * 0.3
    return _end(fx.sat(x, 1.4) * _amp(vel), 0.0005, 0.08)


@_reg(DRUMS)
def tom_low(dur: float = 0.6, vel: float = 0.8, rng: Seed = None) -> Signal:
    """Низкий том (~90 Гц) с падением высоты и обертонами мембраны."""
    r = rng_from(rng)
    return _tom(r.uniform(85, 95), vel, r)


@_reg(DRUMS)
def tom_mid(dur: float = 0.5, vel: float = 0.8, rng: Seed = None) -> Signal:
    """Средний том (~140 Гц)."""
    r = rng_from(rng)
    return _tom(r.uniform(135, 150), vel, r)


@_reg(DRUMS)
def clang(dur: float = 1.5, vel: float = 0.7, rng: Seed = None) -> Signal:
    """Металлический лязг (труба/лист): негармоничные моды пластины + кольцевая модуляция + удар."""
    r = rng_from(rng)
    total = 1.8
    base = r.uniform(280, 520)
    ratios = np.array([1.0, 2.76, 5.40, 8.93, 13.34]) * (1 + r.normal(0, 0.01, 5))
    x = osc.modal(base * ratios, [0.9, 0.6, 0.35, 0.2, 0.12], [0.6, 0.5, 0.35, 0.25, 0.15], total, r)
    x = fx.ringmod(x, r.uniform(60, 140), mix=0.3)
    hit = fx.filt(osc.noise(0.03, "white", r) * env.perc(0.03, 0.0003, 0.006), "highpass", 1500)
    x[: len(hit)] += hit * 0.5
    return _end(fx.sat(x, 1.8) * _amp(vel), 0.0005, 0.3)


@_reg(DRUMS)
def rim(dur: float = 0.1, vel: float = 0.7, rng: Seed = None) -> Signal:
    """Римшот/клик: деревянно-металлический короткий щелчок."""
    r = rng_from(rng)
    total = 0.12
    x = osc.modal([r.uniform(1650, 1800), r.uniform(3700, 4100)], [0.018, 0.01], [0.7, 0.35], total, r)
    x += fx.filt(osc.noise(total, "white", r), "highpass", 2000) * env.perc(total, 0.0002, 0.004) * 0.6
    return _end(x * _amp(vel), 0.0002, 0.02)


@_reg(DRUMS)
def industrial_hit(dur: float = 0.8, vel: float = 0.9, rng: Seed = None) -> Signal:
    """Индустриальный удар: низкий бум + металл + шумовой взрыв, перегруз и биткраш."""
    r = rng_from(rng)
    total = 0.9
    boom = osc.sine(_pitch_drop(110, 42, 0.04, total), total, r) * env.perc(total, 0.001, 0.25)
    sw = 7000 * env.decay(total, 0.04) + 200
    blast = fx.filt(osc.noise(total, "white", r) * env.perc(total, 0.0005, 0.08), "lowpass", sw, order=2)
    metal = osc.modal(r.uniform(180, 260) * np.array([1.0, 2.32, 4.25, 6.63]), [0.4, 0.25, 0.15, 0.08],
                      [0.4, 0.3, 0.2, 0.1], total, r)
    x = fx.sat(boom + blast * 0.8 + metal * 0.5, 3.0)
    x = fx.bitcrush(x, bits=9, down=2)
    return _end(fx.filt(x, "lowpass", 9000) * _amp(vel), 0.0005, 0.1)


@_reg(DRUMS)
def riser(dur: float = 4.0, vel: float = 0.8, rng: Seed = None) -> Signal:
    """Райзер длиной dur: шум со свипом полосы 200 Гц -> 8 кГц + две пилы, ползущие вверх на октаву."""
    r = rng_from(rng)
    total = max(dur, 0.2)
    n = n_of(total)
    ramp = np.linspace(0, 1, n)
    sweep = 200 * 40 ** (ramp ** 1.5)
    x = fx.filt(osc.noise(total, "white", r), "bandpass", sweep, q=2.0)
    base = r.uniform(110, 160)
    for c in (-12, 9):
        x += fx.filt(osc.saw(base * 2 ** (ramp + c / 1200), total, r), "lowpass", sweep, order=2) * 0.25
    return _end(x * ramp ** 2.2 * _amp(vel), 0.01, 0.02)


VOICE_GAIN = 0.09
"""Громкость голоса относительно других инструментов (sing() отдаёт RMS гласных ~1)."""


@_reg(INSTRUMENTS)
def voice(freq: float, dur: float, vel: float = 0.7, rng: Seed = None, singer: str = "female",
          style: str = "folk", lang: int = 0, syl: Union[str, None] = None, vibrato: float = 0.5) -> Signal:
    """Голос (lostwave.voice.sing). В треке песни ноты поются целыми фразами (легато, портаменто, вдохи
    между фразами) - см. ``voice.phrase``; здесь - одна нота без начальной согласной.
    singer: female|male|child|old|creature; style: folk|classical|hum|chant; syl - слог («la»)."""
    from .. import voice as V
    x = V.sing([(0.0, dur, freq, vel, syl)], voice=singer, lang=lang, style=style, vibrato=vibrato,
               seed=rng_from(rng), peak=None)
    x = x[n_of(V.SING_LEAD):]
    return _end(x * VOICE_GAIN, fin=0.01, fout=0.05)


def _voice_phrase(notes, rng: Seed, singer: str = "female", style: str = "folk", lang: int = 0,
                  vibrato: float = 0.5, **_kw) -> Signal:
    """Фраза: notes = [(начало с от первой ноты, длительность с, Гц, сила, слог|None)]. Сигнал начинается
    за SING_LEAD до первой ноты."""
    from .. import voice as V
    return V.sing(notes, voice=singer, lang=lang, style=style, vibrato=vibrato, seed=rng_from(rng),
                  peak=None) * VOICE_GAIN


voice.phrase = _voice_phrase  # type: ignore[attr-defined]


@_reg(INSTRUMENTS)
def drums(pitch: Union[str, float], dur: float = 0.3, vel: float = 0.8, rng: Seed = None, **kw) -> Signal:
    """Ударная установка: pitch - имя ('kick', 'snare', 'hat_closed', 'hat_open', 'tom_low', 'tom_mid',
    'clang', 'rim', 'industrial_hit', 'riser')."""
    if not isinstance(pitch, str) or pitch not in DRUMS:
        raise ValueError(f"нет ударного {pitch!r}. Есть: {', '.join(DRUMS)}")
    return DRUMS[pitch](dur, vel, rng, **kw)


def get(name_or_fn: Union[str, Instrument]) -> Instrument:
    """Инструмент по имени (или сам callable)."""
    if callable(name_or_fn):
        return name_or_fn
    if name_or_fn in INSTRUMENTS:
        return INSTRUMENTS[name_or_fn]
    raise ValueError(f"нет инструмента {name_or_fn!r}. Есть: {', '.join(INSTRUMENTS)}")


def play(name: Union[str, Instrument], pitch: Union[str, float], dur: float = 1.0, vel: float = 0.8,
         rng: Seed = None, **kw) -> Signal:
    """Сыграть одну ноту: ``play('felt_piano', 'A3', 2.0)``.

    pitch: строка - имя ноты ('A3') или ударного ('kick'); число - частота в Гц.
    """
    from .theory import hz
    fn = get(name)
    if isinstance(pitch, str) and (fn is drums or pitch in DRUMS):
        return drums(pitch, dur, vel, rng, **kw)
    return fn(hz(pitch) if isinstance(pitch, str) else float(pitch), dur, vel, rng, **kw)
