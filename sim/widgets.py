"""
What the program's screens share (sim/picker_view.py, sim/photo_view.py): text in any language, buttons that rise under
the mouse, and pictures as surfaces.
"""

from __future__ import annotations

import os
import re
from typing import List

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from sim.look import (BUTTON_LIFT, BUTTON_LIGHT, BUTTON_LIGHT_ON, INK, LANE, PANEL_2, WHITE, brighten,  # noqa: E402
                      round_rect)
from sim.track import Track  # noqa: E402

_HEB = "\u0590-\u05ff"                      # Hebrew letters and vowel marks
_RUNS = re.compile(rf"[{_HEB}](?:[{_HEB}\s]*[{_HEB}])?|[^{_HEB}\s](?:[^{_HEB}]*[^{_HEB}\s])?|\s+")
_LETTERS = re.compile(r"[\u05d0-\u05ea\u05f0-\u05f4][\u0591-\u05c7]*|.", re.S)   # a letter and its marks


def _hebrew(text: str) -> bool:
    """Whether there is a Hebrew letter in the text."""
    return re.search(f"[{_HEB}]", text) is not None


def display(text: str) -> str:
    """The text in the order pygame should draw it (pygame draws left to right): each
    Hebrew run is reversed, keeping vowel marks with their letters, and when the text
    starts in Hebrew the runs themselves go right to left. English and numbers keep
    their order."""
    if not _hebrew(text):
        return text
    runs = [("".join(reversed(_LETTERS.findall(r))) if _hebrew(r) else r) for r in _RUNS.findall(text)]
    first = re.search(f"[{_HEB}A-Za-z]", text)
    return "".join(reversed(runs) if _hebrew(first.group()) else runs)


def to_surface(bgr: np.ndarray) -> pygame.Surface:
    """An OpenCV picture as a pygame surface."""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


def draw_text(screen, font, text, color, **where) -> pygame.Rect:
    """Draw a line of text where the keyword says (center=, topleft=, ...); the rectangle it takes."""
    label = font.render(display(text), True, color)
    rect = label.get_rect(**where)
    screen.blit(label, rect)
    return rect


def fit_text(font, text: str, width: int) -> str:
    """The text, cut with "..." to fit the width."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."


def draw_button(screen, layout, rect, label, on=False, key=None) -> None:
    """A button; the one under the mouse (its hover key) rises and gets brighter."""
    t = layout.buttons_hover.value(key) if key is not None else 0.0
    rect = rect.move(0, -round(BUTTON_LIFT * layout.u * t))
    color = brighten(LANE, BUTTON_LIGHT_ON * t) if on else brighten(PANEL_2, BUTTON_LIGHT * t)
    round_rect(screen, color, rect, round(8 * layout.u))
    draw_text(screen, layout.small, label, INK if on else WHITE, center=rect.center)


def track_facts(track: Track, warnings: List[str], road: bool = False) -> str:
    """A line about the track: its sheet, its lap, how wide its road is if asked for, and what to beware of."""
    w, h = track.sheet_cm
    line = f"{w:.0f} x {h:.0f} cm  ·  lap {track.length / 100:.1f} m"
    if road:
        line += f"  ·  road {np.median(track.widths):.0f} cm"
    return line + ("  ·  " + ", ".join(warnings) if warnings else "")
