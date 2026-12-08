"""Сгенерировать PNG-превью для docs/: спектрограммы пресетов и музыкальных стилей с сеткой долей.

Запуск из корня проекта (нужен matplotlib):  python tools/make_docs.py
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

DOCS = Path(__file__).resolve().parents[1] / "docs"
SURFACE = "#ffffff"
INK = "#1f2328"
MUTED = "#6e7781"
GRID = "#d0d7de"
LINE = "#1b64be"
# однотонная последовательная шкала: тишина = фон, громко = тёмно-синий
CMAP = LinearSegmentedColormap.from_list(
    "lw_blue", [SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "figure.facecolor": SURFACE})


def spec_db(x: np.ndarray, nfft: int = 1024):
    # boundary=None: без нулевого дополнения краёв (иначе конец петли выглядит как щелчок)
    f, t, z = stft(to_mono(x), SR, nperseg=nfft, noverlap=nfft * 3 // 4, boundary=None, padded=False)
    db = 20 * np.log10(np.abs(z) + 1e-9)
    return f, t, db - db.max()


def draw_spec(ax, x, fmax=16000, log=True):
    f, t, db = spec_db(x)
    keep = (f >= 30) & (f <= fmax)
    ax.pcolormesh(t, f[keep], db[keep], cmap=CMAP, vmin=-80, vmax=0, shading="auto", rasterized=True)
    if log:
        ax.set_yscale("log")
        ax.set_yticks([100, 1000, 10000], ["100", "1k", "10k"])
    for s in ax.spines.values():
        s.set_visible(False)


def presets_grid():
    names = sorted(lw.REGISTRY)
    cols = 4
    rows = -(-len(names) // cols)  # все пресеты, сколько бы их ни было
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2 * rows), constrained_layout=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        x = lw.make(name, seed=1)
        draw_spec(ax, x)
        ax.set_title(f"{name}  ({len(x) / SR:.1f} s)", loc="left", fontsize=9)
        ax.tick_params(length=0)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle("SFX presets (seed=1): spectrograms, Hz on Y (log), seconds on X; scale 0..-80 dB",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.savefig(DOCS / "presets.png", dpi=80)
    plt.close(fig)


def onset_envelope(x: np.ndarray, hop: int = 256):
    """Спектральный поток (сумма положительных приращений спектра) - простой детектор онсетов."""
    f, t, z = stft(to_mono(x), SR, nperseg=1024, noverlap=1024 - hop, boundary=None, padded=False)
    mag = np.log1p(100 * np.abs(z))
    flux = np.maximum(np.diff(mag, axis=1), 0).sum(axis=0)
    flux = flux / (flux.max() + 1e-12)
    return t[1:], flux


def style_figure(style: str, bars_shown: int = 4):
    song = lw.compose(style, seed=1)
    mix, _ = song.render()
    spb = song.spb
    end = bars_shown * song.beats_per_bar * spb
    x = mix[: int(end * SR)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, height_ratios=[2.2, 1],
                                 constrained_layout=True)
    draw_spec(a1, x)
    t, flux = onset_envelope(x)
    a2.plot(t, flux, color=LINE, lw=1.2)
    for b in range(bars_shown * song.beats_per_bar + 1):
        bar_line = b % song.beats_per_bar == 0
        for ax in (a1, a2):
            ax.axvline(b * spb, color=INK if bar_line else GRID, lw=0.8 if bar_line else 0.6,
                       alpha=0.55 if bar_line else 0.9, zorder=3)
    a2.set_ylim(0, 1.05)
    a2.set_yticks([0, 1], ["0", "1"])
    a2.set_ylabel("onsets")
    a2.set_xlabel("seconds (lines: beats, dark lines: bar starts)")
    for s in a2.spines.values():
        s.set_visible(False)
    a1.set_title(f"{style}: {song.bpm:g} bpm, {song.beats_per_bar}/4, {song.key} {song.scale.mode}, "
                 f"first {bars_shown} of {song.bars} bars (seed=1)", loc="left", fontsize=10)
    fig.savefig(DOCS / f"style_{style}.png", dpi=80)
    plt.close(fig)


def main():
    DOCS.mkdir(exist_ok=True)
    presets_grid()
    for style in lw.STYLES:
        style_figure(style)
    for p in sorted(DOCS.glob("*.png")):
        print(f"{p.name:32s} {p.stat().st_size / 1024:6.0f} KB")


if __name__ == "__main__":
    main()
