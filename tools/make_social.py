"""Социальная превью-картинка 1280x640 (docs/social-preview.png): название, слоган, настоящая спектрограмма.

Запуск из корня проекта:  python tools/make_social.py
Загрузить в GitHub: Settings -> General -> Social preview.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.signal import stft  # noqa: E402

import lostwave as lw  # noqa: E402
from lostwave.core import SR, to_mono  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "social-preview.png"
BG, INK, MUTED, AMBER = "#111213", "#e9e6df", "#9a9790", "#d9a441"
CMAP = LinearSegmentedColormap.from_list("lw_dark", [BG, "#0f4a96", "#257de0", "#84b9f3", "#e8f2fd"])
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def main() -> None:
    # настоящий звук библиотеки: шкатулка -> удар -> индустриальный пульс
    box, _ = lw.compose("music_box_lullaby", seed=1, bars=3).render()
    hit = lw.to_stereo(lw.make("stinger", seed=2))[: int(3.5 * SR)]
    ind, _ = lw.compose("industrial_pulse", seed=1, bars=2).render()
    x = np.concatenate([to_mono(box), to_mono(hit), to_mono(ind)])
    f, t, z = stft(x, SR, nperseg=2048, noverlap=1536, boundary=None, padded=False)
    db = 20 * np.log10(np.abs(z) + 1e-9)
    db -= db.max()
    keep = (f >= 30) & (f <= 16000)

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 0.46))
    ax.pcolormesh(t, f[keep], db[keep], cmap=CMAP, vmin=-75, vmax=0, shading="auto", rasterized=True)
    ax.set_yscale("log")
    ax.set_axis_off()
    lost = fig.text(0.06, 0.74, "lost", fontsize=96, fontweight="bold", color=INK, va="center")
    bb = lost.get_window_extent(renderer=fig.canvas.get_renderer())  # «wave» вплотную к «lost»
    fig.text(bb.x1 / fig.bbox.width - 0.004, 0.74, "wave", fontsize=96, fontweight="bold", color=AMBER, va="center")
    fig.text(0.062, 0.575, "Procedural horror & atmospheric game audio in pure Python",
             fontsize=25, color=INK, va="center")
    tagline = "SFX + generative music with stems and seamless loops  ·  no samples, no neural nets  ·  CC0 output"
    fig.text(0.062, 0.505, tagline, fontsize=15, color=MUTED, va="center")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor=BG)
    plt.close(fig)
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
