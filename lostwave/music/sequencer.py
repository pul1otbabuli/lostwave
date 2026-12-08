"""Секвенсор: ноты -> треки -> песня; рендер стемов, общий реверб, бесшовные петли, экспорт для UE5.

Ключевые гарантии рендера (их проверяют тесты):
  * mix == сумма стемов (с точностью float): реверб - свёртка с ОДНОЙ IR для всех стемов
    (по линейности сумма «мокрых» = «мокрому» от суммы), мастер - только общий линейный множитель;
  * петля длиной ровно ``loop_samples`` сэмплов: хвосты нот и реверба заворачиваются на начало
    (как будто петля уже играла бесконечно), IIR-фильтры треков считаются в установившемся режиме,
    поэтому последний сэмпл стыкуется с первым без скачка;
  * у каждой ноты свой генератор случайных чисел из (seed песни, номер трека, номер ноты):
    правка одного трека не меняет звучание остальных.
"""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .. import fx
from ..core import SR, Canvas, Signal, db_to_lin, pan, periodic
from ..io import PathLike, write_wav
from ..sound import Sound
from .instruments import DRUMS, Instrument, get
from .theory import Scale, hz, midi

Pitch = Union[int, float, str]


@dataclass
class Note:
    """Нота. t и dur - в долях (beats) от начала песни; pitch - MIDI-номер, имя ноты ('A3') или имя
    ударного ('kick'); vel 0..1; kw - параметры инструмента (+ особые: 'pan', 'detune_cents');
    wrong=True - намеренная нота вне гаммы («неправильная»)."""

    t: float
    dur: float
    pitch: Pitch
    vel: float = 0.8
    kw: Dict[str, Any] = field(default_factory=dict)
    wrong: bool = False

    @property
    def is_drum(self) -> bool:
        return isinstance(self.pitch, str) and self.pitch in DRUMS

    @property
    def midi(self) -> Optional[float]:
        """MIDI-номер (None для ударных)."""
        return None if self.is_drum else midi(self.pitch)


@dataclass
class Track:
    """Трек = инструмент + ноты + обработка. Каждый трек рендерится в свой стем.

    gain_db - громкость; pan -1..1; reverb_send 0..1 - посыл в общий реверб;
    humanize 0..1 - микро-сдвиги времени (до ~±15 мс) и силы нот; hp/lp - срезы фильтров (Гц);
    range - заявленный диапазон высот (MIDI lo, hi) для проверок голосоведения.
    """

    name: str
    instrument: Union[str, Instrument]
    notes: List[Note] = field(default_factory=list)
    gain_db: float = 0.0
    pan: float = 0.0
    reverb_send: float = 0.2
    humanize: float = 0.0
    hp: Optional[float] = None
    lp: Optional[float] = None
    range: Optional[Tuple[float, float]] = None

    def add(self, t: float, dur: float, pitch: Pitch, vel: float = 0.8, wrong: bool = False, **kw) -> Track:
        """Добавить ноту (время и длительность в долях). Возвращает self для цепочек."""
        self.notes.append(Note(float(t), float(dur), pitch, float(vel), dict(kw), bool(wrong)))
        return self

    @property
    def tonal(self) -> bool:
        """True, если трек играет высоты (а не ударные)."""
        return any(not n.is_drum for n in self.notes) if self.notes else self.instrument != "drums"


class Song:
    """Песня: темп, размер, длина в тактах, тональность и треки.

    ``render(loop=True) -> (mix, stems)``; ``export(папка)`` пишет mix.wav, stems/*.wav, song.json.
    """

    def __init__(self, bpm: float = 60.0, bars: int = 8, beats_per_bar: int = 4, seed: int = 0,
                 key: str = "A", scale: str = "minor", swing: float = 0.0, rt60: float = 3.0,
                 damp: float = 4000.0, predelay: float = 0.03, ir: Optional[Signal] = None,
                 style: Optional[str] = None) -> None:
        if bpm <= 0 or bars < 1 or beats_per_bar < 1:
            raise ValueError("bpm > 0, bars >= 1, beats_per_bar >= 1")
        if seed is None:
            seed = int(np.random.default_rng().integers(1 << 31))
        if int(seed) < 0:
            raise ValueError("seed песни должен быть >= 0")
        self.bpm = float(bpm)
        self.bars = int(bars)
        self.beats_per_bar = int(beats_per_bar)
        self.seed = int(seed)
        self.scale = Scale(key, scale)
        self.swing = float(swing)
        self.rt60, self.damp, self.predelay = float(rt60), float(damp), float(predelay)
        self.ir = ir
        self.style = style
        self.tracks: List[Track] = []
        self.meta: Dict[str, Any] = {}

    # ------------------------------------------------------------ время
    @property
    def key(self) -> str:
        return self.scale.root

    @property
    def beats(self) -> int:
        """Всего долей в песне."""
        return self.bars * self.beats_per_bar

    @property
    def spb(self) -> float:
        """Секунд в доле."""
        return 60.0 / self.bpm

    @property
    def loop_samples(self) -> int:
        """Длина петли в сэмплах: round(bars * beats_per_bar * 60 / bpm * SR)."""
        return int(round(self.beats * self.spb * SR))

    def beat_to_sample(self, b: float) -> int:
        return int(round(b * self.spb * SR))

    def track(self, name: str, instrument: Union[str, Instrument], **kw) -> Track:
        """Создать трек, добавить в песню и вернуть его."""
        if any(t.name == name for t in self.tracks):
            raise ValueError(f"трек {name!r} уже есть")
        tr = Track(name, instrument, **kw)
        self.tracks.append(tr)
        return tr

    # ------------------------------------------------------------ рендер
    def _swing_shift(self, t: float) -> float:
        """Свинг: восьмые на слабой половине доли сдвигаются позже (swing=1 -> триольная восьмая)."""
        frac = t % 1.0
        return self.swing / 6.0 if abs(frac - 0.5) < 1e-6 else 0.0

    def _render_track(self, ti: int, tr: Track, loop: bool) -> Signal:
        fn: Instrument = get(tr.instrument)
        hrng = np.random.default_rng([self.seed, ti, 1_000_003])
        c = Canvas(self.loop_samples / SR + 1.0, stereo=True)
        if getattr(fn, "phrase", None) is not None:
            self._render_phrases(ti, tr, fn, hrng, c, loop)
            return self._finish_track(tr, c, loop)
        for ni, note in enumerate(tr.notes):
            kw = dict(note.kw)
            p = kw.pop("pan", tr.pan)
            det = kw.pop("detune_cents", 0.0)
            vel = float(np.clip(note.vel * (1 + hrng.normal(0, 0.08 * tr.humanize)), 0.05, 1.0))
            dt = float(np.clip(hrng.normal(0, 0.006 * tr.humanize), -0.015, 0.015))
            rng = np.random.default_rng([self.seed, ti, ni])
            dur_s = max(note.dur * self.spb, 0.01)
            if note.is_drum:
                x = DRUMS[note.pitch](dur_s, vel, rng, **kw)
            else:
                f = hz(midi(note.pitch) + det / 100.0)
                x = fn(f, dur_s, vel, rng, **kw)
            at = (note.t + self._swing_shift(note.t)) * self.spb + dt
            s = int(round(at * SR))
            s = s % self.loop_samples if loop else max(s, 0)
            c.add(pan(x, p), s / SR)
        return self._finish_track(tr, c, loop)

    PHRASE_GAP = 0.3
    """Пауза (с), после которой голос берёт новую фразу (с вдохом), а не тянет легато."""

    def _render_phrases(self, ti: int, tr: Track, fn: Instrument, hrng, c: Canvas, loop: bool) -> None:
        """Инструменты с fn.phrase (голос): ноты собираются во фразы и рендерятся целиком."""
        from ..voice import SING_LEAD
        ev = []
        for ni, note in enumerate(tr.notes):
            kw = dict(note.kw)
            p = kw.pop("pan", tr.pan)
            det = kw.pop("detune_cents", 0.0)
            vel = float(np.clip(note.vel * (1 + hrng.normal(0, 0.08 * tr.humanize)), 0.05, 1.0))
            dt = float(np.clip(hrng.normal(0, 0.006 * tr.humanize), -0.015, 0.015))
            if note.is_drum:
                continue
            at = (note.t + self._swing_shift(note.t)) * self.spb + dt
            ev.append((at, max(note.dur * self.spb, 0.01), hz(midi(note.pitch) + det / 100.0), vel, kw, p, ni))
        ev.sort(key=lambda e: e[0])
        groups: List[list] = []
        for e in ev:
            if groups and e[0] - (groups[-1][-1][0] + groups[-1][-1][1]) < self.PHRASE_GAP:
                groups[-1].append(e)
            else:
                groups.append([e])
        for g in groups:
            t0 = g[0][0]
            kw = {k: v for k, v in g[0][4].items() if k != "syl"}
            notes = [(e[0] - t0, e[1], e[2], e[3], e[4].get("syl")) for e in g]
            x = fn.phrase(notes, np.random.default_rng([self.seed, ti, g[0][6]]), **kw)
            s = int(round((t0 - SING_LEAD) * SR))
            if loop:
                s %= self.loop_samples
            elif s < 0:
                x, s = x[-s:], 0
            c.add(pan(x, g[0][5]), s / SR)

    def _finish_track(self, tr: Track, c: Canvas, loop: bool) -> Signal:
        y = c.result()
        if loop:
            y = _fold(y, self.loop_samples)
        for kind, f in (("highpass", tr.hp), ("lowpass", tr.lp)):
            if f:
                y = periodic(fx.filt, y, kind, f) if loop else fx.filt(y, kind, f)
        return y * db_to_lin(tr.gain_db)

    def _irs(self) -> List[Signal]:
        if self.ir is not None:
            return fx._ir_channels(self.ir, 2)
        return fx.make_ir(self.rt60, self.damp, self.predelay, 1.0, seed=self.seed, channels=2)

    def render(self, loop: bool = True, peak_db: float = -1.0,
               lufs: Optional[float] = None) -> Tuple[Signal, Dict[str, Signal]]:
        """Отрендерить -> (mix, {имя трека: стем}). Всё стерео (n, 2).

        loop=True: длина ровно loop_samples, хвосты завёрнуты на начало (бесшовная петля).
        loop=False: песня с естественным хвостом в конце.
        Микс нормализуется к peak_db; тот же множитель применяется ко всем стемам (сумма сохраняется).
        lufs - вместо пика привести микс к громкости (LUFS, например -18) с лимитером true peak -1 dBTP;
        огибающая лимитера одна на микс и все стемы (сумма сохраняется), для петли - циклическая.
        """
        if not self.tracks:
            raise ValueError("в песне нет треков")
        irs = self._irs()
        L = self.loop_samples
        ir_spec: Dict[int, np.ndarray] = {}  # спектр IR на каждый размер FFT - один раз на песню
        lock = threading.Lock()

        def one(ti: int, tr: Track) -> Signal:
            dry = self._render_track(ti, tr, loop)
            if tr.reverb_send <= 0:
                return dry
            n_out = len(dry) + max(len(i) for i in irs) - 1
            nfft = next_fast_len(n_out, real=True)
            with lock:
                if nfft not in ir_spec:
                    ir_spec[nfft] = np.stack([rfft(i, nfft) for i in irs])
            spec = ir_spec[nfft]
            wet = irfft(rfft(dry, nfft, axis=0) * spec.T, nfft, axis=0)[:n_out]
            if loop:
                wet = _fold(wet, L)
            return _pad(dry, len(wet)) + tr.reverb_send * wet

        # треки независимы (у каждого свой rng от seed и номера трека): считаем параллельно,
        # numpy/scipy отпускают GIL на больших массивах; результат не зависит от порядка
        workers = min(len(self.tracks), _threads())
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                rendered = list(ex.map(lambda a: one(*a), enumerate(self.tracks)))
        else:
            rendered = [one(ti, tr) for ti, tr in enumerate(self.tracks)]
        stems: Dict[str, Signal] = {tr.name: x for tr, x in zip(self.tracks, rendered)}
        n = L if loop else max(len(s) for s in stems.values())
        stems = {k: _pad(v, n) for k, v in stems.items()}
        mix = np.sum(np.stack(list(stems.values())), axis=0)
        peak = max(float(np.max(np.abs(mix))), max(float(np.max(np.abs(s))) for s in stems.values()))
        g = db_to_lin(peak_db) / peak if peak > 1e-9 else 1.0
        if not loop:  # короткий общий фейд конца (линейная операция - сумма сохраняется)
            k = min(n // 4, int(0.05 * SR))
            w = np.ones(n)
            w[n - k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
            g = g * w[:, None]
        if lufs is not None:
            from ..loudness import normalize_gain
            g = g * np.ones((n, 1))
            _, env_g = normalize_gain(mix * g, float(lufs), loop=loop)
            g = g * env_g[:, None]
        stems = {k: Sound(v * g) for k, v in stems.items()}
        mix = Sound(mix * g)
        self.meta["gain"] = float(np.max(g))
        return mix, stems

    # ------------------------------------------------------------ экспорт
    def to_midi(self) -> bytes:
        """Ноты песни как Standard MIDI File (байты); см. lostwave.music.smf."""
        from .smf import to_midi
        return to_midi(self)

    def info(self, loop: bool = True, stems: Sequence[str] = ()) -> Dict[str, Any]:
        """Описание песни для движка (song.json)."""
        return {
            "style": self.style, "seed": self.seed, "bpm": self.bpm, "bars": self.bars,
            "beats_per_bar": self.beats_per_bar, "loop": loop, "loop_samples": self.loop_samples,
            "loop_seconds": self.loop_samples / SR, "sample_rate": SR,
            "key": self.key, "scale": self.scale.mode, "swing": self.swing,
            "stems": [{"name": s, "file": f"stems/{s}.wav"} for s in stems],
            "tracks": [{"name": t.name, "instrument": t.instrument if isinstance(t.instrument, str)
                        else getattr(t.instrument, "__name__", "custom"), "gain_db": t.gain_db, "pan": t.pan,
                        "reverb_send": t.reverb_send, "notes": len(t.notes)} for t in self.tracks],
            **{k: v for k, v in self.meta.items() if k != "gain"},
        }

    def export(self, out_dir: PathLike, loop: bool = True, stems: bool = True, bits: int = 24,
               lufs: Optional[float] = None, midi: bool = False) -> Dict[str, Any]:
        """Записать mix.wav, stems/<трек>.wav (если stems) и song.json в out_dir. Возвращает song.json.
        lufs - громкость микса (LUFS), см. render. midi=True - ещё song.mid (дорожка на каждый стем)."""
        out = Path(out_dir)
        mix, st = self.render(loop=loop, lufs=lufs)
        write_wav(out / "mix.wav", mix, bits=bits)
        names: List[str] = []
        if stems:
            for name, x in st.items():
                write_wav(out / "stems" / f"{name}.wav", x, bits=bits)
                names.append(name)
        info = self.info(loop, names)
        info["mix"] = "mix.wav"
        info["length_samples"] = len(mix)
        if midi:
            from .smf import write_midi
            write_midi(self, out / "song.mid")
            info["midi"] = "song.mid"
        (out / "song.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return info


def _threads() -> int:
    """Сколько потоков на рендер треков: переменная окружения LOSTWAVE_THREADS (1 - без потоков),
    иначе число ядер, но не больше 8."""
    v = os.environ.get("LOSTWAVE_THREADS", "")
    if v.strip().isdigit() and int(v) > 0:
        return int(v)
    return min(os.cpu_count() or 1, 8)


def _fold(x: Signal, L: int) -> Signal:
    """Свернуть сигнал по модулю L (всё, что за концом петли, прибавляется к её началу)."""
    out = np.zeros((L,) + x.shape[1:])
    for s in range(0, len(x), L):
        seg = x[s: s + L]
        out[: len(seg)] += seg
    return out


def _pad(x: Signal, n: int) -> Signal:
    if len(x) >= n:
        return x[:n]
    out = np.zeros((n,) + x.shape[1:])
    out[: len(x)] = x
    return out

