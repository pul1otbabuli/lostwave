"""lostwave - процедурный звук для игр: от одиночных SFX до цельной атмосферной музыки.

    import lostwave as lw
    x = lw.make("rope", seed=3, material="wood")
    lw.write_wav("rope_03.wav", x)

    # 8 вариантов одного звука (для Random-ноды в UE5):
    lw.render_variants("footstep", "out/", n=8, surface="concrete")

    # музыка: бесшовная петля + стемы
    mix, stems = lw.compose("dark_ambient", seed=3, bars=16).render()

Синтез всегда идёт на 48 кГц (``lw.SR``); другую частоту файла даёт ``write_wav(..., sr=44100)``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from . import (
    core,
    designer,  # noqa: F401  (конструктор звука: lw.design, справка designer.HELP)
    env,
    fx,
    loudness,
    music,
    osc,
    presets,
    presets_analog,  # noqa: F401  (регистрирует аналоговые пресеты в REGISTRY)
    presets_game,  # noqa: F401  (интерфейс, игровые действия, джинглы)
    presets_nature,  # noqa: F401  (дождь, ветер, огонь, вода)
    presets_voice,  # noqa: F401  (пресеты голоса)
    sample,
    voice,
)
from .core import (
    SR,
    Canvas,
    Signal,
    fade,
    loopable,
    mix,
    normalize,
    pan,
    peak_db,
    periodic,
    rms_db,
    to_mono,
    to_stereo,
    trim_tail,
)
from .designer import design
from .io import PathLike, read_wav, write_wav
from .music import STYLES, Song, compose
from .presets import REGISTRY
from .sound import Sound, as_sound

__version__ = "0.4.0"

__all__ = ["core", "env", "fx", "osc", "presets", "sample", "music", "pack", "loudness", "voice", "make",
           "render_variants", "write_wav", "design", "LOOP_PRESETS",
           "read_wav", "REGISTRY", "STYLES", "compose", "Song", "Canvas", "mix", "pan", "normalize", "fade",
           "loopable", "periodic", "trim_tail", "to_mono", "to_stereo", "peak_db", "rms_db", "SR", "__version__",
           "Sound", "as_sound", "Signal"]


LOOP_PRESETS = ("drone", "ambience", "rain", "wind", "fire", "water")   # пресеты-петли (loop=True по умолчанию)


def make(name: str, seed: core.Seed = 0, lufs: Optional[float] = None, **params) -> Sound:
    """Сгенерировать пресет по имени -> Sound (это numpy-массив с .save/.play/.duration).
    Один seed (целое) - побитово один и тот же звук; seed=None - каждый раз новый вариант.
    lufs - привести к громкости (LUFS, например loudness.SFX_LUFS = -16) с лимитером true peak -1 dBTP;
    None - как раньше, нормализация по пику."""
    if name not in REGISTRY:
        raise KeyError(f"нет пресета '{name}'. Есть: {', '.join(sorted(REGISTRY))}")
    x = REGISTRY[name](seed=seed, **params)
    if lufs is not None:
        x = loudness.normalize(x, float(lufs), loop=name in LOOP_PRESETS and params.get("loop", True))
    return Sound(x)


def render_variants(name: str, out_dir: PathLike, n: int = 6, seed0: int = 1, bits: int = 24,
                    lufs: Optional[float] = None, **params) -> List[Path]:
    """Отрендерить n вариантов (seed0..seed0+n-1) в out_dir/name_01.wav ... Возвращает список путей."""
    out = []
    for i in range(int(n)):
        x = make(name, seed=seed0 + i, lufs=lufs, **params)
        out.append(write_wav(Path(out_dir) / f"{name}_{i + 1:02d}.wav", x, bits=bits))
    return out


from . import pack  # noqa: E402  (после make/__version__: pack импортирует их)
