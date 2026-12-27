"""
The title screen's letters, drawn as strokes and not from a font: slanted like a racing game's,
the same on every computer, and in the big name each letter is a piece of road, with its edge
lines and a dashed middle line.

    road("RACE", 180)          # (h, w, 4) BGRA, a road shaped like the word
    plain("LIVE", 40, (255, 255, 255))
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import cv2
import numpy as np

SLANT = 0.2            # how far a letter leans, of its height
STROKE = 2.3           # a letter is 10 high (the middles of its strokes); this is a stroke's width
GAP = 1.5              # between two letters
SPACE = 4.0
SMOOTH = 3             # drawn this many times larger, then scaled down

# the middle of each letter's strokes, x to the right and y down, 10 high
LETTERS: Dict[str, List[List[Tuple[float, float]]]] = {
    "A": [[(0, 10), (0, 2), (1.6, 0), (4.4, 0), (6, 2), (6, 10)], [(0, 6), (6, 6)]],
    "C": [[(6, 1.6), (4.6, 0), (1.4, 0), (0, 1.6), (0, 8.4), (1.4, 10), (4.6, 10), (6, 8.4)]],
    "E": [[(5.6, 0), (0, 0), (0, 10), (5.6, 10)], [(0, 5), (4.8, 5)]],
    "G": [[(6, 1.6), (4.6, 0), (1.4, 0), (0, 1.6), (0, 8.4), (1.4, 10), (4.6, 10), (6, 8.4), (6, 5.4), (3.6, 5.4)]],
    "H": [[(0, 0), (0, 10)], [(6, 0), (6, 10)], [(0, 5), (6, 5)]],
    "I": [[(0, 0), (0, 10)]],
    "K": [[(0, 0), (0, 10)], [(6, 0), (0.6, 5.2)], [(2.4, 4), (6, 10)]],
    "L": [[(0, 0), (0, 10), (5.4, 10)]],
    "M": [[(0, 10), (0, 0), (3.9, 5.6), (7.8, 0), (7.8, 10)]],
    "N": [[(0, 10), (0, 0), (6, 10), (6, 0)]],
    "R": [[(0, 10), (0, 0), (4.6, 0), (6, 1.5), (6, 4.1), (4.6, 5.6), (0, 5.6)], [(2.9, 5.6), (6, 10)]],
    "S": [[(6, 1.6), (4.6, 0), (1.4, 0), (0, 1.5), (0, 3.6), (1.4, 5), (4.6, 5), (6, 6.4), (6, 8.5), (4.6, 10),
           (1.4, 10), (0, 8.4)]],
    "T": [[(0, 0), (6.4, 0)], [(3.2, 0), (3.2, 10)]],
    "V": [[(0, 0), (3.1, 10), (6.2, 0)]],
    "Z": [[(0, 0), (6, 0), (0, 10), (6, 10)]],
}


def strokes(text: str) -> Tuple[List[np.ndarray], float]:
    """The word's strokes side by side, not slanted yet, and its width (the letters are 10 high)."""
    out, x = [], 0.0
    for ch in text:
        if ch == " ":
            x += SPACE
            continue
        paths = [np.array(p, float) for p in LETTERS[ch]]
        out += [p + (x, 0.0) for p in paths]
        x += max(p[:, 0].max() for p in paths) + STROKE + GAP
    return out, x - STROKE - GAP


def _canvas(text: str, height: int, around: float):
    """Where the strokes go in a picture `height` px high (letters and `around` units on every side):
    the strokes in the enlarged picture's pixels, its size, and pixels per unit there."""
    paths, width = strokes(text)
    k = height * SMOOTH / (10 + 2 * around)
    w = int(np.ceil((width + 2 * around + 10 * SLANT) * k))
    placed = [np.c_[(p[:, 0] + around + (10 - p[:, 1]) * SLANT) * k, (p[:, 1] + around) * k] for p in paths]
    return placed, (height * SMOOTH, w), k


def _draw(mask: np.ndarray, paths, width_px: float) -> None:
    """Draw the strokes into the mask, width_px wide."""
    for p in paths:
        cv2.polylines(mask, [np.round(p * 16).astype(np.int32)], False, 255, max(1, round(width_px)), cv2.LINE_AA, 4)


def _dashes(path: np.ndarray, on: float, off: float) -> List[np.ndarray]:
    """Pieces of a stroke, `on` long and `off` apart, evenly from end to end."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(1, round((s[-1] + off) / (on + off)))
    step = (s[-1] + off) / n
    at = lambda q: np.stack([np.interp(q, s, path[:, j]) for j in (0, 1)], axis=1)
    return [at(np.linspace(a, a + step - off, 8)) for a in np.arange(n) * step]


def _small(bgra: np.ndarray, height: int) -> np.ndarray:
    """Scaled down with its edges' colour kept (colour times cover, then divided again)."""
    a = bgra[..., 3:].astype(np.float32) / 255
    w = max(1, round(bgra.shape[1] / SMOOTH))
    both = cv2.resize(np.dstack([bgra[..., :3] * a, a]), (w, height), interpolation=cv2.INTER_AREA)
    both[..., :3] /= np.maximum(both[..., 3:], 1e-4)
    both[..., 3] *= 255
    return np.clip(np.round(both), 0, 255).astype(np.uint8)


@lru_cache(maxsize=16)
def road(text: str, height: int, asphalt=(48, 34, 29), line=(255, 255, 255), dash=(63, 210, 255)) -> np.ndarray:
    """The word as a road (BGRA, `height` px high): asphalt between two edge lines, dashes in the middle."""
    paths, shape, k = _canvas(text, height, around=STROKE / 2 + 0.3)
    out = np.zeros(shape + (4,), np.uint8)
    for width, colour in ((STROKE + 0.5, line), (STROKE - 0.2, asphalt)):
        mask = np.zeros(shape, np.uint8)
        _draw(mask, paths, width * k)
        _paint(out, mask, colour)
    mask = np.zeros(shape, np.uint8)
    for p in paths:
        _draw(mask, _dashes(p, 1.15 * k, 0.85 * k), 0.26 * k)
    _paint(out, mask, dash)
    return _small(out, height)


@lru_cache(maxsize=64)
def plain(text: str, height: int, colour: Tuple[int, int, int], stroke: float = STROKE) -> np.ndarray:
    """The word in one colour (BGRA, `height` px high)."""
    paths, shape, k = _canvas(text, height, around=STROKE / 2)
    mask = np.zeros(shape, np.uint8)
    _draw(mask, paths, stroke * k)
    out = np.zeros(shape + (4,), np.uint8)
    out[..., :3] = colour
    out[..., 3] = mask
    return _small(out, height)


def _paint(out: np.ndarray, mask: np.ndarray, colour) -> None:
    """Lay a colour over the picture where the mask is."""
    a = (mask / 255.0)[..., None].astype(np.float32)
    out[..., :3] = np.round(out[..., :3] * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)
    out[..., 3] = np.maximum(out[..., 3], mask)
