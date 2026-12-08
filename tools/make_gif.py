"""GIF-превью для README (docs/demo/lostwave-preview.gif, до 5 МБ): прокручивающаяся спектрограмма настоящего
звука lostwave. Нужен ffmpeg в PATH.  Запуск из корня проекта:  python tools/make_gif.py

Первые PRE секунд звука только заполняют экран спектрограммой и в GIF не попадают.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import lostwave as lw
from lostwave.core import SR, Canvas

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "out" / "gif"
OUT = ROOT / "docs" / "demo" / "lostwave-preview.gif"
W, H, FPS_SPEC, PRE = 520, 200, 52, 10.0


def audio() -> np.ndarray:
    steps = Canvas(2.4)
    for i, surf in enumerate(["concrete", "wood", "metal", "gravel"]):
        steps.add(lw.to_stereo(lw.make("footstep", seed=10 + i, surface=surf)), 0.1 + i * 0.55)
    parts = [(lw.make("drone", seed=2, dur=8.0, loop=False), 7.0), (lw.make("rope", seed=3, material="metal"), 3.0),
             (steps.result(), 2.6), (lw.make("impact", seed=4, metal=0.4), 3.0), (lw.make("stinger", seed=2), 4.4)]
    c = Canvas(sum(d for _, d in parts), stereo=True)
    t = 0.0
    for x, d in parts:
        c.add(lw.fade(lw.normalize(lw.to_stereo(x)[: int(d * SR)], -3), 0.03, min(0.25, d / 4)), t)
        t += d
    return lw.normalize(c.result(), -1.0)


def main() -> None:
    ff = shutil.which("ffmpeg")
    if not ff:
        sys.exit("ffmpeg не найден в PATH")
    WORK.mkdir(parents=True, exist_ok=True)
    wav = lw.write_wav(WORK / "preview.wav", audio(), bits=16)
    graph = (f"[0:a]showspectrum=s={W}x{H}:slide=scroll:mode=combined:color=cool:scale=log:fscale=log:legend=0:"
             f"fps={FPS_SPEC},trim=start={PRE},setpts=PTS-STARTPTS,fps=8,split[a][b];"
             "[a]palettegen=max_colors=32:stats_mode=diff[p];"
             "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-filter_complex", graph, "-loop", "0", str(OUT)],
                   check=True)
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
