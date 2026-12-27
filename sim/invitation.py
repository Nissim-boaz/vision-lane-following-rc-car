"""
The panel that brings a phone to the page (sim/phone.py): a code to scan, and the address to type. It slides in with the
title's choices, and stands first among the cards of the track screen, until a phone has the page open.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from sim.look import FONTS, LANE, MUTED, PANEL, WHITE, round_rect  # noqa: E402
from sim.widgets import to_surface  # noqa: E402

if TYPE_CHECKING:
    from sim.phone import Phone

NO_NETWORK = ""             # in place of the address: there is no network on which a phone reaches this computer
CODE_U = 150                # how large the code is (u); at least two pixels for each of its squares


@lru_cache(maxsize=4)
def invitation(url: str, u: float, size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
    """The panel for this address (NO_NETWORK: it says how to get one), u = 1 in a window 720 high. size: a card's, else as
    large as it needs. Shared, cached: do not draw on it."""
    pygame.font.init()
    m = round(12 * u)
    code = np.zeros((0, 0), np.uint8)
    if url:
        code = cv2.copyMakeBorder(cv2.QRCodeEncoder.create().encode(url), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        cell = max(2, round(CODE_U * u / len(code)))              # whole pixels, so that a phone reads it
        code = code.repeat(cell, axis=0).repeat(cell, axis=1)
    lead = ("on the same network, scan or type", url.removeprefix("http://")) if url \
        else ("turn on this computer's", "Mobile hotspot")
    texts = (("Drive from your phone", 18, True, WHITE), (lead[0], 14, False, MUTED), (lead[1], 15, True, LANE))
    lines = [pygame.font.SysFont(FONTS, round(high * u), bold=bold).render(text, True, color) for text, high, bold, color in texts]
    side = len(code)
    high = side + (m if side else 0) + sum(line.get_height() for line in lines)
    if size is None:
        size = (max(side, *(line.get_width() for line in lines)) + 2 * m, high + 2 * m)
    panel = pygame.Surface(size, pygame.SRCALPHA)
    round_rect(panel, PANEL, panel.get_rect(), round(12 * u))
    y = (size[1] - high) // 2
    if side:
        panel.blit(to_surface(cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)), ((size[0] - side) // 2, y))
        y += side + m
    for line in lines:
        panel.blit(line, ((size[0] - line.get_width()) // 2, y))
        y += line.get_height()
    return panel


def draw_invitation(screen: pygame.Surface, phone: "Phone", shown: float = 1.0) -> None:
    """The panel in the lower right corner, unless a phone has the page open. shown: 0 to 1 while it slides in from the right,
    as the title's plates do from the left."""
    if shown <= 0 or phone.connected:
        return
    panel, m = invitation(phone.url or NO_NETWORK, screen.get_height() / 720), round(screen.get_height() / 60)
    away = round((1 - shown) ** 3 * (panel.get_width() + m))
    screen.blit(panel, panel.get_rect(bottomright=(screen.get_width() - m + away, screen.get_height() - m)))
