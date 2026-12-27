"""
Drawing the title screen (sim/title.py holds its state): the start lights while its picture is
built, then the car on the mat at night (sim/title_scene.py), the game's name as a road, and a
slanted plate for each choice. The camera flies to what the selected choice is about: the car
itself for LIVE, the whole board for TRACKS.

The window (sim/broadcast.py) passes events to TitleView.handle() and draws with TitleView.render().
"""

from __future__ import annotations

import math
import os
import threading
import time
from functools import lru_cache
from typing import Callable, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from sim.lettering import SLANT, plain, road  # noqa: E402
from sim.look import CURB, FONTS, INK, LANE, MUTED, SUPERSAMPLE, WHITE  # noqa: E402
from sim.title import CHOICES, LIGHTS, Title  # noqa: E402

NIGHT = (10, 11, 17)        # behind the start lights, and wherever the scene is not there
LAMP_OFF, LAMP_ON = (52, 18, 20), (255, 44, 40)
FLY_S = 0.9                 # the camera's flight from one choice to the other
NAME_S = (0.10, 0.60)       # after the lights went out: the name is laid from left to right...
PLATES_S = (0.45, 0.35, 0.10)    # ...and the plates slide in: from when, how long, one after the other
FADE_S = 0.25               # the scene comes out of the dark
SLOW_S = 0.026              # a scene that takes longer is drawn smaller and scaled up
QUALITY = (1.0, 0.75, 0.55, 0.4)
SPARE = 1.35                # a smaller picture only if it is this much too slow a few times (a hiccup is not)


def _surface(bgra: np.ndarray) -> pygame.Surface:
    """A pygame surface of a BGRA picture, keeping its transparency."""
    h, w = bgra.shape[:2]
    out = pygame.image.frombuffer(np.ascontiguousarray(bgra).tobytes(), (w, h), "BGRA")
    return out.convert_alpha() if pygame.display.get_surface() is not None else out


@lru_cache(maxsize=16)
def _plate(size: Tuple[int, int], rgba: Tuple[int, ...]) -> pygame.Surface:
    """A plate that leans like the letters (shared, cached: do not draw on it)."""
    k, (w, h) = SUPERSAMPLE, size
    big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
    lean = SLANT * h * k
    pygame.draw.polygon(big, rgba, [(lean, 0), (w * k, 0), (w * k - lean, h * k), (0, h * k)])
    out = pygame.transform.smoothscale(big, size)
    return out.convert_alpha() if pygame.display.get_surface() is not None else out


@lru_cache(maxsize=16)
def _lamp(radius: int, on: bool) -> pygame.Surface:
    """A start light with its glow, three radii wide on every side (shared, cached)."""
    n = 6 * radius + 1
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) - 3 * radius
    d = np.hypot(x, y) / radius
    disc = np.clip((1 - d) * radius + 0.5, 0, 1)
    out = np.zeros((n, n, 4), np.float32)
    colour = np.array((LAMP_ON if on else LAMP_OFF)[::-1], np.float32)
    middle = np.clip(1.25 - 0.75 * np.hypot(x / radius + 0.25, y / radius + 0.3), 0.55, 1.25)[..., None]
    out[..., :3] = colour if not on else np.clip(colour * middle + 60 * np.maximum(middle - 0.95, 0), 0, 255)
    glow = 0.85 * np.exp(-(np.maximum(d - 0.9, 0) / 0.62) ** 2) if on else 0.0
    out[..., 3] = 255 * np.maximum(disc, glow * np.clip(3 - d, 0, 1))
    return _surface(np.clip(out, 0, 255).astype(np.uint8))


class SceneBuilder:
    """Builds the scene in the background. built goes from 0 to 1 also when it fails: the title screen
    then stands on plain night, and the menu works all the same."""

    def __init__(self, build: Callable):
        self.built = 0.0
        self.scene = None
        self._build = build
        self._thread = threading.Thread(target=self._run, name="title-scene", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        """The thread's work: build the scene."""
        try:
            self.scene = self._build(self._progress)
        except Exception as exc:                # noqa: BLE001  a picture is not worth a window that stays shut
            print(f"No picture behind the title: {exc}")
        self.built = 1.0

    def _progress(self, part: float) -> None:
        """Take the builder's report of how far it is (0 to 1)."""
        self.built = min(0.99, float(part))     # 1 only with the scene in place

    def wait(self, timeout_s: float = 10.0) -> None:
        """Wait until the scene is built, at most this long."""
        self._thread.join(timeout_s)


def _build_scene(progress):
    """The title's scene; imported here, in the builder's thread, when it is first needed."""
    from sim.title_scene import TitleScene
    return TitleScene(progress)


class TitleLayout:
    """Where everything goes in a window of the given size, and what a click hits."""

    def __init__(self, size: Tuple[int, int]):
        """Scale everything to the window (u = 1 at 1280x720) and draw the lettering once."""
        pygame.font.init()
        self.size = w, h = size
        u = self.u = min(h / 720, w / 1280)
        self.left = round(60 * u)
        top = round(h / 2 - 310 * u)            # the block of name and plates, in the middle of a tall window
        self.small_name = _surface(plain("THE AMAZING", max(8, round(60 * u)), WHITE[::-1]))
        self.big_name = _surface(road("RACE", max(16, round(212 * u))))
        self.small_at = (self.left + round(6 * u), top)
        self.big_at = (self.left - round(8 * u), top + round(66 * u))
        self.plates = [pygame.Rect(self.left, top + round((356 + 100 * i) * u), round(486 * u), round(84 * u))
                       for i in range(len(CHOICES))]
        self.names = [[_surface(plain(c.name, max(8, round(36 * u)), colour[::-1])) for colour in (WHITE, INK)] for c in CHOICES]
        self.about = pygame.font.SysFont(FONTS, round(19 * u), bold=True)
        self.small = pygame.font.SysFont(FONTS, round(17 * u))
        self.message_at = (self.left + round(4 * u), self.plates[-1].bottom + round(16 * u))
        self.hint_at = (self.left + round(4 * u), h - round(34 * u))

    def hit(self, pos: Tuple[int, int]) -> Optional[int]:
        """The choice whose plate is at pos (its slanted ends too)."""
        for i, r in enumerate(self.plates):
            lean = SLANT * (r.bottom - pos[1])
            if r.top <= pos[1] < r.bottom and r.left + lean <= pos[0] < r.right - SLANT * r.h + lean:
                return i
        return None


class TitleView:
    """The title screen in the window. build(progress) makes the scene behind it."""

    def __init__(self, title: Title, size: Tuple[int, int], build: Callable = _build_scene):
        self.title = title
        self.layout = TitleLayout(size)
        self.builder = SceneBuilder(build)
        self.over = float(title.selected)       # where the camera is: 0 at the car, 1 over the board
        self._lift = [0.0 for _ in CHOICES]     # how far each plate is out, 0 to 1
        self._t = 0.0
        self._quality, self._slow = 0, 0

    def resize(self, size: Tuple[int, int]) -> None:
        """A new window size: a new layout, and the scene at full quality again."""
        self.layout = TitleLayout(size)
        self._quality = self._slow = 0

    # --- events -------------------------------------------------------------------

    def handle(self, event) -> Optional[str]:
        """One pygame event; "quit" for ESC when nothing is being waited for."""
        title = self.title
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_UP, pygame.K_LEFT):
                title.move(-1)
            elif event.key in (pygame.K_DOWN, pygame.K_RIGHT, pygame.K_TAB):
                title.move(1)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                title.choose()
            elif event.key == pygame.K_ESCAPE:
                return "quit" if title.back() else None
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            i = self.layout.hit(event.pos) if title.run_s is not None else None
            if i is not None:
                title.select(i)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if i is not None:
                    title.choose()
                else:
                    title.go()                  # a click anywhere ends the start lights
        return None

    # --- drawing ------------------------------------------------------------------

    def render(self, screen: pygame.Surface, dt: float) -> None:
        """Move everything on by dt seconds and draw the window."""
        title, layout = self.title, self.layout
        dt = min(dt, 0.1)                       # after a hiccup nothing jumps
        self._t += dt
        title.update(dt, self.builder.built)
        step = dt / FLY_S
        self.over += max(-step, min(step, title.selected - self.over))
        for i in range(len(CHOICES)):
            on = 1.0 if i == title.selected else 0.0
            self._lift[i] += max(-dt / 0.12, min(dt / 0.12, on - self._lift[i]))
        run = title.run_s
        if run is None or self.builder.scene is None:
            screen.fill(NIGHT)
        else:
            self._scene(screen, run)
        if run is None or run < 0.35:
            self._lights(screen, title.lights, 0.0 if run is None else run / 0.35)
        if run is not None:
            self._name(screen, run)
            for i in range(len(CHOICES)):
                self._draw_plate(screen, i)
            self._lines(screen, run)

    def _scene(self, screen: pygame.Surface, run: float) -> None:
        """Draw the scene, fading in; run: seconds since the lights went out. When it is often too slow it is
        drawn smaller and scaled up, and stays so until the window is resized."""
        w, h = screen.get_size()
        q = QUALITY[self._quality]
        size = (max(64, round(w * q)), max(36, round(h * q)))
        began = time.perf_counter()
        picture = self.builder.scene.picture(size, run, run, self.over)
        took = time.perf_counter() - began
        self._slow = self._slow + 1 if took > SLOW_S * SPARE else max(0, self._slow - 1)
        if self._slow >= 6 and self._quality < len(QUALITY) - 1:
            self._quality, self._slow = self._quality + 1, 0
        if size != (w, h):
            picture = cv2.resize(picture, (w, h), interpolation=cv2.INTER_LINEAR)
        if run < FADE_S:
            picture = cv2.convertScaleAbs(picture, alpha=run / FADE_S)
        screen.blit(pygame.image.frombuffer(picture, (w, h), "BGR"), (0, 0))

    def _lights(self, screen: pygame.Surface, on: int, gone: float) -> None:
        """The five start lights in the middle; gone: 0 to 1 on their way out at the top."""
        u, (w, h) = self.layout.u, self.layout.size
        r, step = max(4, round(30 * u)), round(92 * u)
        box = pygame.Rect(0, 0, step * (LIGHTS - 1) + 4 * r, 4 * r)
        box.center = (w // 2, round(h * 0.45 - gone * gone * (h * 0.45 + 2 * r)))
        pygame.draw.rect(screen, INK, box, border_radius=2 * r)
        for i in range(LIGHTS):
            lamp = _lamp(r, i < on)
            screen.blit(lamp, lamp.get_rect(center=(box.left + 2 * r + i * step, box.centery)))

    def _name(self, screen: pygame.Surface, run: float) -> None:
        """The game's name, uncovered from left to right during NAME_S."""
        part = min(1.0, max(0.0, (run - NAME_S[0]) / (NAME_S[1] - NAME_S[0])))
        for picture, at in ((self.layout.small_name, self.layout.small_at), (self.layout.big_name, self.layout.big_at)):
            w, h = picture.get_size()
            screen.blit(picture, at, (0, 0, round(w * part), h))

    def shown(self, i: int) -> float:
        """How far plate i has slid in: 0 before it comes, 1 when it stands."""
        begin, long, later = PLATES_S
        return 0.0 if self.title.run_s is None else min(1.0, max(0.0, (self.title.run_s - begin - i * later) / long))

    def _draw_plate(self, screen: pygame.Surface, i: int) -> None:
        """The plate of choice i: it slides in from the left, stands out when selected, and LIVE has a beating
        red light and says when the car is being connected to."""
        x = self.shown(i)
        if x <= 0:
            return
        layout, u, on = self.layout, self.layout.u, i == self.title.selected
        lift = self._lift[i]
        r = layout.plates[i].move(round(14 * u * lift - (1 - x) ** 3 * (layout.plates[i].right + 20 * u)), 0)
        screen.blit(_plate(r.size, LANE + (255,) if on else INK + (205,)), r)
        name = layout.names[i][on]
        spot = name.get_rect(midleft=(r.left + round(34 * u), r.centery))
        screen.blit(name, spot)
        if CHOICES[i].key == "live":            # the red light of a camera that is on
            beat = 0.62 + 0.38 * math.cos(2 * math.pi * self._t / 1.3)
            ground = LANE if on else INK
            colour = tuple(round(g + (c - g) * beat) for g, c in zip(ground, CURB))
            pygame.draw.circle(screen, colour, (spot.right + round(20 * u), r.centery), round(8 * u))
        about = CHOICES[i].about
        if CHOICES[i].key == "live" and self.title.waiting:
            about = "Connecting to the car" + "." * (1 + int(self._t / 0.4) % 3)
        label = layout.about.render(about, True, INK if on else MUTED)
        screen.blit(label, label.get_rect(midleft=(r.left + round(246 * u), r.centery)))

    def _lines(self, screen: pygame.Surface, run: float) -> None:
        """Once the plates are in: the message under them, if any, and the line of keys at the bottom."""
        if run < PLATES_S[0] + PLATES_S[1]:
            return
        layout, title = self.layout, self.title
        if title.message:
            label = layout.about.render(title.message, True, LANE)
            box = label.get_rect(topleft=layout.message_at).inflate(round(16 * layout.u), round(8 * layout.u))
            screen.blit(_plate(box.size, INK + (225,)), box)
            screen.blit(label, layout.message_at)
        hint = "ESC stops waiting" if title.waiting else "Arrow keys choose, Enter opens, ESC quits"
        label = layout.small.render(hint, True, MUTED)
        screen.blit(label, label.get_rect(midleft=layout.hint_at))
