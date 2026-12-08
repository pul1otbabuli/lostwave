"""Общие помощники тестов."""
import numpy as np


def seam_jump(x: np.ndarray) -> float:
    """Скачок на шве петли (последний -> первый сэмпл), по худшему каналу."""
    m = x if x.ndim == 2 else x[:, None]
    return float(np.abs(m[0] - m[-1]).max())


def typical_jump(x: np.ndarray, q: float = 99.0) -> float:
    """Типичный скачок между соседними сэмплами внутри сигнала (перцентиль q)."""
    m = x if x.ndim == 2 else x[:, None]
    return float(np.percentile(np.abs(np.diff(m, axis=0)).max(axis=1), q))


def edge_level(x: np.ndarray, ms: float = 2.0) -> tuple:
    """Максимальный |x| в первых и последних ms миллисекундах, относительно пика."""
    k = max(1, int(48000 * ms / 1000))
    a = np.abs(x)
    pk = float(a.max()) or 1.0
    return float(a[:k].max()) / pk, float(a[-k:].max()) / pk
