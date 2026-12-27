"""
The race broadcast window: the simulated camera fills the window, like a TV race
broadcast, with the lap chips, a mini map, a speed gauge and a steering wheel on top.

    python simulate.py                # opens on the track screen (sim/picker_view.py)
    python simulate.py --car          # the real car (sim/car_session.py)

All state and logic live in sim/session.py (or sim/car_session.py); this module only
turns keys and clicks into session actions and draws the session. A session without
a track (the real car) has no map; it shows the laps counted by the car's camera and
how good its battery is.
"""

from __future__ import annotations

import math
import os
import time
from functools import lru_cache
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from core import car_specs  # noqa: E402
from driver.lane import Confidence  # noqa: E402
from driver.overlay import FAR_DOT, YELLOW, draw_on, draw_road  # noqa: E402
from sim.phone import Phone  # noqa: E402
from sim.picker import TrackPicker  # noqa: E402
from sim.look import (ASPHALT, BASE_SIZE, BUTTON_LIFT, BUTTON_LIGHT, BUTTON_LIGHT_DARK, BUTTON_LIGHT_ON,  # noqa: E402
                      CURB, FONTS, INK, LANE, MIN_SIZE, MUTED, PANEL, PANEL_2, SUPERSAMPLE, WHITE, Hover,
                      brighten, display_scale, round_rect, stage_rect, window_size)
from sim.picker_view import PickerInput, PickerLayout, ask_json_file, ask_picture_file, render_picker  # noqa: E402
from sim.session import MENU_ITEMS, Action, Held, Session, with_main_menu  # noqa: E402
from sim.title import Title  # noqa: E402
from sim.title_view import TitleView  # noqa: E402

PICKER_FPS = 30
CHIP_ALPHA = 150          # the top chips are see-through
HOLD_S = 0.3              # a driving state stays on its chip at least this long: the lane's confidence
                          # changes from frame to frame, too fast to read
ANGLE_STEP = 5            # a turn's angle is shown in steps of this many degrees (same reason)
STATE_DOTS = {"good": (80, 200, 110), "warn": (255, 160, 30), "bad": CURB, "turn": (80, 160, 255)}
# where the speed gauge's arc can end (%): the real car drives at 5-7 %, which on a 0-100 arc
# looks like standing still
GAUGE_ENDS = (10, 15, 20, 30, 50, 70, 100)
# The battery icon's bars: how many of them for what the battery is worth (% of throttle more than the average one's,
# driver.speed.SpeedHold). Worked out from how fast the car drives, not from a voltage. In 12 drives of 2026-12-24 and
# 25 it went down from 3 bars to 0 before the car was charged, and after that from 4 (+0.6 to +0.9) to 1 (-0.9)
BATTERY_BARS = (-1.0, -0.4, 0.1, 0.45)
BATTERY_COLORS = (CURB, CURB, (255, 160, 30), (80, 200, 110), (80, 200, 110))        # with 0 ... 4 bars
MENU_HEAD, MENU_ROW, MENU_GAP, MENU_KEY_ROW = 70, 40, 8, 24      # the menu's heights (u)
MENU_ROWS = len(with_main_menu(MENU_ITEMS))      # the longest menu
TITLE_FPS = 60

KEYS: Dict[int, Action] = {
    pygame.K_m: Action.TOGGLE_MODE,
    pygame.K_r: Action.RESTART,
    pygame.K_t: Action.TRACKS,
    pygame.K_v: Action.TOGGLE_RECORD,
    pygame.K_p: Action.TOGGLE_PAUSE,
    pygame.K_ESCAPE: Action.TOGGLE_MENU,
    pygame.K_UP: Action.MENU_UP,
    pygame.K_DOWN: Action.MENU_DOWN,
    pygame.K_RETURN: Action.MENU_SELECT,
    pygame.K_KP_ENTER: Action.MENU_SELECT,
    pygame.K_SPACE: Action.EMERGENCY_STOP,
    pygame.K_b: Action.PUSH,
    pygame.K_c: Action.CALIBRATE,       # only with --measure-camera
    pygame.K_i: Action.TOGGLE_VIEW,     # "inset" (B is the bump)
}

# While the driver drives the real car its window is drawn at least this often. In between, a camera frame
# that already waits goes first: at 2560x1440 the drawing took 20 ms of the 40 from frame to frame, and the
# driver 35 (2026-12-24)
DRAW_MAX_GAP_S = 0.15


KEY_HELP = (
    ("SPACE", "stop now"),
    ("M", "auto / manual"),
    ("W / S", "faster / slower, reverse below 0"),
    ("A / D", "steer"),
    ("R", "restart"),
    ("T", "track screen"),
    ("V", "record"),
    ("I", "what the driver sees"),
    ("P", "pause"),
    ("B", "bump the car"),
    ("C", "measure the camera's angle"),
    ("ESC", "this menu"),
)


def key_help(session) -> List[Tuple[str, str]]:
    """The rows of KEY_HELP whose keys do something in this window: the track screen and the bump are the simulator's,
    and C is for a camera that was mounted anew (--measure-camera)."""
    works = {"T": session.has_track, "B": session.has_track, "C": getattr(session, "measure_camera", False)}
    return [(key, what) for key, what in KEY_HELP if works.get(key, True)]


def held_keys(pressed) -> Held:
    """The driving keys held down, from pygame.key.get_pressed()."""
    return Held(faster=bool(pressed[pygame.K_w]), slower=bool(pressed[pygame.K_s]),
                left=bool(pressed[pygame.K_a]), right=bool(pressed[pygame.K_d]))


class DriveState(NamedTuple):
    """What the driver is doing, for its chip. key says whether two states are the same one
    (a turn's angle may differ), color is a name in STATE_DOTS."""
    key: tuple
    text: str
    color: str


_LANE_STATES = {Confidence.BOTH_EDGES: ("Both edges", "good"), Confidence.DASHES: ("Dashed line", "good"),
                Confidence.ONE_EDGE: ("One edge", "warn"), Confidence.LOST: ("Road lost", "bad")}


def driving_state(confidence: Confidence, speed: float, turned_deg: Optional[float], corner_side: int,
                  uturn: bool) -> DriveState:
    """The state in plain words. Backing up comes first, then a corner turn (corner_side -1
    left, +1 right, 0 none; turned_deg None without turn_by_angle), then what the lane finder sees."""
    if speed < 0:
        return DriveState(("back",), "Backing up", "warn")
    if corner_side:
        side = "right" if corner_side > 0 else "left"
        text = f"{'U-turn' if uturn else 'Turning'} {side}"
        if turned_deg is not None:
            text += f" {ANGLE_STEP * round(max(0.0, turned_deg) / ANGLE_STEP)}\u00b0"
        return DriveState(("turn", corner_side, uturn), text, "turn")
    text, color = _LANE_STATES[confidence]
    return DriveState(("lane", confidence), text, color)


class StateHold:
    """Keeps a state on the chip for HOLD_S before another one replaces it, so it can be read."""

    def __init__(self) -> None:
        self.shown: Optional[DriveState] = None
        self._since = 0.0
        self._drives = True

    def update(self, state: DriveState, t: float, drives: bool = True) -> DriveState:
        """The state to show at time t (the frame's time; going back means a new race). Nothing is kept when
        the driver begins or stops to drive the car: with the video gone, t stands still."""
        over, self._drives = drives != self._drives, drives
        if (self.shown is None or over or t < self._since
                or (state.key != self.shown.key and t - self._since >= HOLD_S - 1e-9)):
            self._since = t
        elif state.key != self.shown.key:
            return self.shown
        self.shown = state
        return state


def _driver(session):
    """The session's driver: the race's in the simulator, its own on the real car."""
    return session.race.driver if session.has_track else session.driver


def _state(session) -> DriveState:
    """What the car does: the driver goes on deciding while its commands go nowhere (Manual, pause)."""
    result, controller = session.last.result, _driver(session).controller
    side = controller.corner_side if session.driver_drives else 0
    speed = 0.0 if session.paused or session.menu_open else session.wanted.speed
    return driving_state(result.confidence, speed, result.turned_deg, side, controller.in_uturn)


def gauge_end(speed: float, top: float) -> int:
    """Where the speed arc ends (%): the first round step that holds the driver's top speed and the
    speed now (manual driving may go faster than the driver does)."""
    most = max(abs(speed), top)
    return next((end for end in GAUGE_ENDS if most <= end + 1e-9), GAUGE_ENDS[-1])


def speed_line(speed: float, surface: str = "tiles", wheel: float = 50.0) -> str:
    """The speed as measured on the car (core/car_specs.py) for this command, on this surface."""
    return f"about {round(abs(car_specs.turn_speed_cm_s(speed, car_specs.steer_deg(wheel), surface=surface)))} cm/s"


def _surface(session) -> str:
    """What the car drives on: the track's surface; the real car's, as its parameters say (on_mat)."""
    if session.has_track:
        return session.race.track.surface
    return "mat" if session.params.on_mat else "tiles"


class Layout:
    """Where everything goes in a window of the given size, and what a click hits."""

    def __init__(self, size: Tuple[int, int]):
        """Place the buttons, map, gauges and menu for this size (u = 1 at a height of 720) and make the fonts."""
        pygame.font.init()
        self.size = w, h = size
        u = h / 720
        self.u = u
        m = round(12 * u)
        self.menu_button = pygame.Rect(m, m, round(44 * u), round(36 * u))
        self.mode_switch = pygame.Rect(self.menu_button.right + m, m, round(170 * u), round(36 * u))
        self.map_box = pygame.Rect(w - m - round(0.28 * w), m, round(0.28 * w), round(0.28 * w * 0.62))
        g = round(150 * u)
        self.speed_gauge = pygame.Rect(round(16 * u), h - round(16 * u) - g, g, g)
        self.faces: Dict[str, Tuple[object, pygame.Surface]] = {}     # the gauges as last drawn (_face)
        self.wheel_gauge = self.speed_gauge.move(g + round(16 * u), 0)
        # as tall as the menu's buttons and its list of keys (a fixed height cut the list off)
        pw = round(560 * u)
        ph = round((MENU_HEAD + MENU_ROWS * (MENU_ROW + MENU_GAP) + 20
                    + len(KEY_HELP) * MENU_KEY_ROW + 16) * u)
        self.menu_panel = pygame.Rect((w - pw) // 2, (h - ph) // 2, pw, ph)
        bh, gap = round(MENU_ROW * u), round(MENU_GAP * u)
        top = self.menu_panel.top + round(MENU_HEAD * u)
        self.menu_items: List[pygame.Rect] = [
            pygame.Rect(self.menu_panel.left + round(40 * u), top + i * (bh + gap), pw - round(80 * u), bh)
            for i in range(MENU_ROWS)]
        self.font = pygame.font.SysFont(FONTS, round(20 * u), bold=True)
        self.small = pygame.font.SysFont(FONTS, round(16 * u))
        self.big = pygame.font.SysFont(FONTS, round(40 * u), bold=True)
        self.value = pygame.font.SysFont(FONTS, round(38 * u), bold=True)     # the gauge numbers
        self.caption = pygame.font.SysFont(FONTS, round(15 * u), bold=True)   # SPEED, WHEEL n%
        self.unit = pygame.font.SysFont(FONTS, round(14 * u), bold=True)      # the gauge's cm/s and arc end
        self.state = StateHold()
        self._map: Optional[Tuple[object, pygame.Surface, float, np.ndarray]] = None
        self.hover = Hover()

    def hover_target(self, session: Session, pos: Tuple[int, int]):
        """What the mouse at pos is over: "menu", "mode", ("item", i) or None. Like
        click(), but changes nothing."""
        if session.menu_open:
            for i, rect in enumerate(self.menu_items[:len(session.menu_items)]):
                if rect.collidepoint(pos):
                    return ("item", i)
            return "menu" if self.menu_button.collidepoint(pos) else None
        if self.menu_button.collidepoint(pos):
            return "menu"
        return "mode" if self.mode_switch.collidepoint(pos) else None

    def update_hover(self, session: Session, pos: Optional[Tuple[int, int]], dt: float) -> None:
        """Move the hover animations dt seconds toward what is under the mouse (None:
        the mouse is outside the race)."""
        self.hover.update(self.hover_target(session, pos) if pos is not None else None, dt)

    def lifted(self, rect: pygame.Rect, key) -> Tuple[pygame.Rect, float]:
        """The rect raised by its hover, and the hover value."""
        t = self.hover.value(key)
        return rect.move(0, -round(BUTTON_LIFT * self.u * t)), t

    def click(self, session: Session, pos: Tuple[int, int]) -> Optional[Action]:
        """The action of a left click at pos, or None."""
        if session.menu_open:
            for i, rect in enumerate(self.menu_items[:len(session.menu_items)]):
                if rect.collidepoint(pos):
                    session.menu_index = i
                    return Action.MENU_SELECT
            return Action.TOGGLE_MENU if self.menu_button.collidepoint(pos) else None
        if self.menu_button.collidepoint(pos):
            return Action.TOGGLE_MENU
        if self.mode_switch.collidepoint(pos):
            return Action.TOGGLE_MODE
        return None

    def track_map(self, session: Session) -> Tuple[pygame.Surface, float, np.ndarray]:
        """The sheet of the current track from above, scaled into the map box (built
        once per race), its pixels per texture pixel, and the texture pixel at its corner."""
        if self._map is None or self._map[0] is not session.race:
            tex = session.race.camera.tex
            w_cm, h_cm = session.race.track.sheet_cm
            (x0, y0), (x1, y1) = np.round(tex.world_to_px(np.array([[0.0, 0.0], [w_cm, h_cm]]))).astype(int)
            sheet = tex.image[max(0, y0):y1, max(0, x0):x1]
            th, tw = sheet.shape[:2]
            scale = min(self.map_box.w / tw, self.map_box.h / th)
            small = cv2.resize(sheet, (max(1, round(tw * scale)), max(1, round(th * scale))),
                               interpolation=cv2.INTER_AREA)
            self._map = (session.race, _to_surface(small), scale, np.array([max(0, x0), max(0, y0)], float))
        return self._map[1], self._map[2], self._map[3]


def _to_surface(bgr: np.ndarray) -> pygame.Surface:
    """A pygame surface of an OpenCV (BGR) picture."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


def _chip(screen, font, text, center_x, top, u, fg=WHITE, bg=PANEL) -> pygame.Rect:
    """A see-through label centred at center_x with its top at top; returns its box."""
    label = font.render(text, True, fg)
    rect = label.get_rect()
    box = pygame.Rect(0, 0, rect.w + round(20 * u), rect.h + round(12 * u))
    box.midtop = (center_x, top)
    round_rect(screen, bg + (CHIP_ALPHA,), box, round(8 * u))        # the camera shows through
    screen.blit(label, label.get_rect(center=box.center))
    return box


def _clock_text(t: float, total: float) -> str:
    """The race clock, "m:ss.s / m:ss" (t and total in seconds)."""
    return f"{int(t // 60)}:{t % 60:04.1f} / {int(total // 60)}:{int(round(total)) % 60:02d}"


def _draw_camera(screen: pygame.Surface, session: Session) -> None:
    """Fill the window with the last frame and the driver's overlay, drawn at the window's size."""
    if session.last is None:
        screen.fill(ASPHALT)
        return
    frame = session.last.frame
    big = cv2.resize(frame, screen.get_size(), interpolation=cv2.INTER_LINEAR)
    w, h = screen.get_size()
    big = draw_on(big, session.last.result, scale=(w / frame.shape[1], h / frame.shape[0]))
    screen.blit(pygame.image.frombuffer(big, screen.get_size(), "BGR"), (0, 0))   # no copy: drawn now


def _top_texts(session, hold: Optional[StateHold] = None) -> List[str]:
    """The chips along the top: lap, best lap, exits, race clock and the driver's state (the
    real car: clock, video age, laps, the last and the best one's time, and state). The state
    is last; hold keeps it readable."""
    if session.has_track:
        best = session.best_lap
        texts = [f"Lap {session.race.laps + 1}", f"Best {best:.1f} s" if best is not None else "Best -",
                 f"Exits {session.exits}", _clock_text(session.clock, session.sim.race_seconds)]
    else:
        age = session.video_age
        texts = [f"{int(session.clock // 60)}:{session.clock % 60:04.1f}",
                 f"VIDEO {age:.2f} s" if age is not None else "VIDEO -"]
        laps = session.laps
        if laps is not None:
            texts.append(f"Laps {laps.laps}")
            texts += [f"{name} {took:.1f} s" for name, took in (("Last", laps.last_s), ("Best", laps.best_s))
                      if took is not None]
    if session.last is not None:
        state = _state(session)
        if hold is not None:
            state = hold.update(state, session.last.t, session.driver_drives)
        texts.append(state.text)
    return texts


def _state_chip(screen, layout: Layout, state: DriveState, top: int) -> pygame.Rect:
    """The state with its coloured dot, under the other chips. Its width is that of the
    longest state, so it does not move or breathe as the state changes."""
    u = layout.u
    box = pygame.Rect(0, 0, layout.font.size("Turning right 180\u00b0")[0] + round(44 * u),
                      layout.font.get_height() + round(12 * u))
    box.midtop = (screen.get_width() // 2, top)
    round_rect(screen, PANEL + (CHIP_ALPHA,), box, round(8 * u))
    label = layout.font.render(state.text, True, WHITE)
    r, space = round(7 * u), round(8 * u)
    left = box.centerx - (2 * r + space + label.get_width()) // 2
    pygame.draw.circle(screen, WHITE, (left + r, box.centery), r + max(1, round(u)))   # a ring: red on dark
    pygame.draw.circle(screen, STATE_DOTS[state.color], (left + r, box.centery), r)
    screen.blit(label, label.get_rect(midleft=(left + 2 * r + space, box.centery)))
    return box


def _draw_top(screen: pygame.Surface, session: Session, layout: Layout) -> List[pygame.Rect]:
    """Draw the menu button, the mode switch and the chips; returns the chips' boxes."""
    u = layout.u
    # menu button: three lines
    b, t = layout.lifted(layout.menu_button, "menu")
    round_rect(screen, brighten(PANEL, BUTTON_LIGHT_DARK * t), b, round(8 * u))
    for i in (-1, 0, 1):
        y = b.centery + i * round(8 * u)
        pygame.draw.line(screen, WHITE, (b.left + round(12 * u), y), (b.right - round(12 * u), y), max(2, round(3 * u)))
    # Auto / Manual switch
    s, t = layout.lifted(layout.mode_switch, "mode")
    round_rect(screen, brighten(PANEL_2, BUTTON_LIGHT * t), s, s.h // 2)
    halves = (pygame.Rect(s.left, s.top, s.w // 2, s.h), pygame.Rect(s.centerx, s.top, s.w - s.w // 2, s.h))
    for rect, name, mode in ((halves[0], "Auto", "auto"), (halves[1], "Manual", "manual")):
        on = session.mode == mode
        if on:
            on_rect = rect.inflate(-round(6 * u), -round(6 * u))
            round_rect(screen, LANE, on_rect, on_rect.h // 2)
        label = layout.font.render(name, True, INK if on else MUTED)
        screen.blit(label, label.get_rect(center=rect.center))
    texts = _top_texts(session, layout.state)
    state = layout.state.shown if session.last is not None else None
    if state is not None:
        texts = texts[:-1]          # the state has its own row: beside the others it ran into the map
    widths = [layout.font.size(t)[0] + round(20 * u) for t in texts]
    gap = round(8 * u)
    x = screen.get_width() / 2 - (sum(widths) + gap * (len(widths) - 1)) / 2
    boxes = []
    for text, width in zip(texts, widths):
        boxes.append(_chip(screen, layout.font, text, round(x + width / 2), round(12 * u), u))
        x += width + gap
    if state is not None:
        boxes.append(_state_chip(screen, layout, state, boxes[0].bottom + gap))
    if session.recording:
        label = layout.font.render("REC", True, WHITE)
        box = pygame.Rect(layout.mode_switch.right + round(12 * u), layout.mode_switch.top,
                          label.get_width() + round(42 * u), layout.mode_switch.h)
        round_rect(screen, PANEL + (CHIP_ALPHA,), box, round(8 * u))     # white on the sky was faint
        pygame.draw.circle(screen, CURB, (box.left + round(17 * u), box.centery), round(8 * u))
        screen.blit(label, label.get_rect(midleft=(box.left + round(31 * u), box.centery)))
    return boxes


def battery_bars(worth: Optional[float]) -> Optional[int]:
    """0 to 4 bars for what the battery is worth; None when it is not known yet."""
    return None if worth is None else sum(worth >= least for least in BATTERY_BARS)


def _draw_battery(screen: pygame.Surface, session, layout: Layout) -> pygame.Rect:
    """The battery icon in the top right corner, grey until the car drove a few seconds; returns its rect."""
    u, bars = layout.u, battery_bars(session.battery)
    box = pygame.Rect(0, layout.menu_button.top, round(70 * u), layout.menu_button.h)
    box.right = screen.get_width() - round(12 * u)

    def face(surf: pygame.Surface, k: float) -> None:
        """The battery with its bars, k times the window's size."""
        k *= u
        edge = WHITE if bars is not None else MUTED
        pygame.draw.rect(surf, PANEL + (CHIP_ALPHA,), surf.get_rect(), border_radius=round(8 * k))
        pygame.draw.rect(surf, edge, (round(12 * k), round(9 * k), round(42 * k), round(18 * k)), max(1, round(2 * k)),
                         border_radius=round(4 * k))
        pygame.draw.rect(surf, edge, (round(55 * k), round(14 * k), round(3 * k), round(8 * k)), border_radius=round(1 * k))
        for i in range(bars or 0):
            pygame.draw.rect(surf, BATTERY_COLORS[bars], (round((16 + 9 * i) * k), round(13 * k), round(7 * k), round(10 * k)))

    screen.blit(_face(layout, "battery", bars, box, face), box)
    return box


def _draw_map(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    """The mini map with the car and the trail of its last frames."""
    surf, scale, corner = layout.track_map(session)
    box = surf.get_rect(topright=layout.map_box.topright)
    screen.blit(surf, box)
    pygame.draw.rect(screen, WHITE, box, max(2, round(2 * layout.u)), border_radius=round(6 * layout.u))
    if not session.trail:
        return
    tex = session.race.camera.tex
    pts = (tex.world_to_px(np.array(session.trail)) - corner) * scale + np.array(box.topleft)
    if len(pts) >= 2:
        pygame.draw.lines(screen, LANE, False, [tuple(p) for p in pts], max(2, round(3 * layout.u)))
    pygame.draw.circle(screen, CURB, tuple(pts[-1]), round(6 * layout.u))
    pygame.draw.circle(screen, WHITE, tuple(pts[-1]), round(6 * layout.u), max(1, round(2 * layout.u)))


def _draw_view(screen: pygame.Surface, session, layout: Layout, top: int) -> Optional[pygame.Rect]:
    """The inset of what the driver sees from above: its bird's-eye picture with the road it
    believes in, its center line, the steering point (red) and the far point (blue). Right
    edge in line with the map, its top at top; returns its rect."""
    if session.last is None:
        return None
    u, result, eye = layout.u, session.last.result, _driver(session).birdseye
    h, w = result.bev.shape[:2]
    scale = min(layout.map_box.w / w, 250 * u / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    view = cv2.resize(result.bev, size, interpolation=cv2.INTER_LINEAR)     # first: then sharp lines
    center = result.lane.center_bev
    if result.road_bev is not None:
        draw_road(view, result.road_bev, scale)
        center = result.road_bev.center
    if len(center) >= 2:
        pts = np.round(center * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(view, [pts], False, YELLOW, max(2, round(2 * u)), cv2.LINE_AA)
    if result.confidence != Confidence.LOST:
        for point, color in ((result.lane.target_cm, (58, 54, 216)), (result.lane.far_point_cm, FAR_DOT)):
            if point is None:
                continue
            px = (round((w / 2 + point[0] * eye.px_per_cm) * scale),
                  round(float(eye.forward_cm_to_row(point[1])) * scale))
            cv2.circle(view, px, max(3, round(6 * u)), WHITE, -1, cv2.LINE_AA)
            cv2.circle(view, px, max(2, round(4 * u)), color, -1, cv2.LINE_AA)
    rect = pygame.Rect((0, 0), size)
    rect.topright = (layout.map_box.right, top)
    screen.blit(_to_surface(view), rect)
    pygame.draw.rect(screen, WHITE, rect, max(2, round(2 * u)))
    return rect


def _band(surf: pygame.Surface, center, r_out: float, r_in: float, a0: float, a1: float, color) -> None:
    """A thick arc as one filled polygon (degrees, 0 = right, counter-clockwise)."""
    ts = np.radians(np.linspace(a0, a1, max(8, int(abs(a1 - a0) / 2))))
    cx, cy = center
    outer = [(cx + r_out * math.cos(t), cy - r_out * math.sin(t)) for t in ts]
    inner = [(cx + r_in * math.cos(t), cy - r_in * math.sin(t)) for t in ts[::-1]]
    pygame.draw.polygon(surf, color, outer + inner)


def _smooth(rect: pygame.Rect, draw: Callable[[pygame.Surface, float], None], u: float = 1.0) -> pygame.Surface:
    """draw(surface, k) on a surface k times the rect's size, scaled down: smooth edges.
    A big window (u = 2 on a 200% screen) needs less of it: k = 4 at u = 1, 2 at u = 2."""
    k = max(2, round(SUPERSAMPLE / u))
    big = pygame.Surface((rect.w * k, rect.h * k), pygame.SRCALPHA)
    draw(big, k)
    return pygame.transform.smoothscale(big, rect.size)


def _face(layout: Layout, name: str, looks, rect: pygame.Rect, draw: Callable[[pygame.Surface, float], None]) -> pygame.Surface:
    """A gauge's face (_smooth), drawn again only when it looks different: it takes 2 ms in a big window."""
    if name not in layout.faces or layout.faces[name][0] != looks:
        layout.faces[name] = (looks, _smooth(rect, draw, layout.u))
    return layout.faces[name][1]


def _draw_gauges(screen: pygame.Surface, session: Session, layout: Layout) -> pygame.Rect:
    """The speed gauge and the steering wheel; returns the rect of the wheel's caption."""
    u = layout.u
    speed, wheel = float(session.wanted.speed), float(session.wanted.wheel)
    r = layout.speed_gauge.w / 2

    # speed: an arc over 270 degrees, filled from the lower left, red when reversing
    g = layout.speed_gauge
    end = gauge_end(speed, session.params.speed_max)
    frac = round(min(1.0, abs(speed) / end), 3)

    def speed_face(surf: pygame.Surface, k: float) -> None:
        """The speed gauge's disc and arc, k times the window's size."""
        c = (g.w * k / 2, g.h * k / 2)
        pygame.draw.circle(surf, PANEL, c, r * k)
        ro, ri = (r - 8 * u) * k, (r - 17 * u) * k      # near the rim: room for the cm/s line
        _band(surf, c, ro, ri, 225, -45, PANEL_2)
        if frac > 0:
            _band(surf, c, ro, ri, 225, 225 - 270 * frac, CURB if speed < 0 else LANE)

    screen.blit(_face(layout, "speed", (frac, speed < 0), g, speed_face), g)
    value = f"R {round(-speed)}%" if speed < 0 else f"{round(speed)}%"
    label = layout.value.render(value, True, WHITE)
    screen.blit(label, label.get_rect(center=(g.centerx, g.centery - round(4 * u))))
    cap = layout.unit.render(speed_line(speed, _surface(session), wheel), True, MUTED)
    screen.blit(cap, cap.get_rect(center=(g.centerx, g.centery + round(28 * u))))
    mark = layout.unit.render(str(end), True, MUTED)          # where the arc ends, in its gap
    screen.blit(mark, mark.get_rect(center=(g.centerx + round(26 * u), g.centery + round(53 * u))))

    # steering wheel, turned like the front wheels, raised so the caption fits under it
    g = layout.wheel_gauge
    angle = math.radians(round((wheel - 50) / 50 * 90))
    rw, ring, lift = r * 0.5, 7 * u, 12 * u

    def wheel_face(surf: pygame.Surface, k: float) -> None:
        """The steering wheel at its angle, k times the window's size."""
        cx, cy = g.w * k / 2, g.h * k / 2
        pygame.draw.circle(surf, PANEL, (cx, cy), r * k)
        wy = cy - lift * k
        pygame.draw.circle(surf, WHITE, (cx, wy), rw * k, max(1, round(ring * k)))

        def rot(dx: float, dy: float) -> Tuple[float, float]:
            """A point (dx, dy) from the wheel's middle, turned with the wheel."""
            return (cx + (dx * math.cos(angle) - dy * math.sin(angle)) * k,
                    wy + (dx * math.sin(angle) + dy * math.cos(angle)) * k)

        spoke = rw - ring / 2                       # the spokes end inside the ring
        for end in ((-spoke, 0), (spoke, 0), (0, spoke)):
            pygame.draw.line(surf, WHITE, rot(0, 0), rot(*end), max(1, round(ring * k)))
        pygame.draw.circle(surf, WHITE, rot(0, 0), ring * k)
        pygame.draw.circle(surf, CURB, rot(0, -rw), 5.5 * u * k)

    screen.blit(_face(layout, "wheel", angle, g, wheel_face), g)
    cap = layout.caption.render(f"WHEEL {round(wheel)}%", True, MUTED)
    rect = cap.get_rect(center=(g.centerx, g.centery + round(45 * u)))
    screen.blit(cap, rect)
    return rect


def _banner(screen: pygame.Surface, layout: Layout, text: str, color, y: int) -> None:
    """A large message across the middle at height y, in a smaller font when too wide."""
    label = layout.big.render(text, True, WHITE)
    if label.get_width() > screen.get_width() - round(80 * layout.u):      # a long calibration line
        label = layout.font.render(text, True, WHITE)
    box = label.get_rect(center=(screen.get_width() // 2, y)).inflate(round(40 * layout.u), round(16 * layout.u))
    round_rect(screen, color, box, round(10 * layout.u))
    screen.blit(label, label.get_rect(center=box.center))


def _draw_menu(screen: pygame.Surface, session: Session, layout: Layout) -> int:
    """Draw the menu over the dimmed window; returns the bottom of its last line."""
    u = layout.u
    dim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    dim.fill((0, 0, 0, 150))
    screen.blit(dim, (0, 0))
    rows = key_help(session)
    p = layout.menu_panel.copy()                       # without the rows that this menu does not have
    p.h -= (len(layout.menu_items) - len(session.menu_items)) * round((MENU_ROW + MENU_GAP) * u)
    p.h -= (len(KEY_HELP) - len(rows)) * round(MENU_KEY_ROW * u)
    round_rect(screen, PANEL, p, round(16 * u))
    title = layout.big.render("Paused", True, WHITE)
    screen.blit(title, title.get_rect(midtop=(p.centerx, p.top + round(14 * u))))
    for i, (rect, name) in enumerate(zip(layout.menu_items, session.menu_items)):
        on = i == session.menu_index
        rect, t = layout.lifted(rect, ("item", i))
        round_rect(screen, brighten(LANE, BUTTON_LIGHT_ON * t) if on else brighten(PANEL_2, BUTTON_LIGHT * t),
                   rect, round(10 * u))
        label = layout.font.render(name, True, INK if on else WHITE)
        screen.blit(label, label.get_rect(center=rect.center))
    y = layout.menu_items[len(session.menu_items) - 1].bottom + round(20 * u)
    for key, what in rows:
        screen.blit(layout.font.render(key, True, LANE), (p.left + round(40 * u), y))
        screen.blit(layout.small.render(what, True, MUTED), (p.left + round(150 * u), y + round(2 * u)))
        y += round(MENU_KEY_ROW * u)
    return y


def render(screen: pygame.Surface, session: Session, layout: Layout) -> None:
    """Draw the whole window for the session's current state."""
    _draw_camera(screen, session)
    _draw_top(screen, session, layout)
    view_top = layout.map_box.top
    if session.has_track:
        _draw_map(screen, session, layout)
        view_top += layout.track_map(session)[0].get_height() + round(12 * layout.u)
    elif session.params.speed_hold:                    # without it nothing says how good the battery is
        view_top = _draw_battery(screen, session, layout).bottom + round(12 * layout.u)
    if session.show_view:
        _draw_view(screen, session, layout, view_top)
    _draw_gauges(screen, session, layout)
    h = screen.get_height()
    left = session.seconds_to_put_back if session.has_track else None
    if left is not None:
        _banner(screen, layout, f"OFF TRACK  -{session.sim.off_track_penalty_laps:.2f}", CURB, h // 3)
        _banner(screen, layout, f"back on the road in {math.ceil(left - 1e-9):.0f} s", PANEL,
                h // 3 + round(80 * layout.u))          # 68 made the two boxes touch
    if not session.has_track and session.no_video:
        _banner(screen, layout, "NO VIDEO", CURB, h // 3)
    if session.paused:
        _banner(screen, layout, "PAUSED", PANEL, h // 2)
    notice = getattr(session, "notice", None)          # the car session's calibration lines
    if notice:
        _banner(screen, layout, notice, PANEL, 2 * h // 3)
    if session.has_track and session.race_over:
        best = session.best_lap
        text = f"Race over: {session.race.laps} laps, best {best:.1f} s" if best is not None \
            else f"Race over: {session.race.laps} laps"
        text += f", score {session.score:.2f}"
        _banner(screen, layout, text, PANEL, h // 2)
    if session.menu_open:
        _draw_menu(screen, session, layout)


@lru_cache(maxsize=1)
def _invitation(url: Optional[str], height: int) -> pygame.Surface:
    """The panel that brings a phone to the page: a code to scan, and the address to type. url None: how to get a network."""
    u = height / 720
    pygame.font.init()
    lead = ("on the same network, scan or type", url.removeprefix("http://")) if url else ("turn on this computer's", "Mobile hotspot")
    code = np.zeros((0, 0), np.uint8) if url is None else cv2.copyMakeBorder(cv2.QRCodeEncoder.create().encode(url), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    cell = max(2, round(150 * u / max(1, len(code))))            # whole pixels, so that a phone reads it
    code = code.repeat(cell, axis=0).repeat(cell, axis=1)
    side, m = len(code), round(12 * u)
    lines = [pygame.font.SysFont(FONTS, round(size * u), bold=bold).render(text, True, color) for text, size, bold, color in (
        ("Drive from your phone", 18, True, WHITE), (lead[0], 14, False, MUTED), (lead[1], 15, True, LANE))]
    width = max(side, *(line.get_width() for line in lines)) + 2 * m
    panel = pygame.Surface((width, side + sum(line.get_height() for line in lines) + 3 * m), pygame.SRCALPHA)
    round_rect(panel, PANEL, panel.get_rect(), round(10 * u))
    if url:
        panel.blit(_to_surface(cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)), ((width - side) // 2, m))
    y = side + 2 * m
    for line in lines:
        panel.blit(line, ((width - line.get_width()) // 2, y))
        y += line.get_height()
    return panel


def _draw_invitation(screen: pygame.Surface, phone: Optional[Phone]) -> None:
    """The panel for the phone in the lower right corner, while the page is served and no phone has it open."""
    if phone is not None and not phone.connected:
        panel, m = _invitation(phone.url, screen.get_height()), round(screen.get_height() / 60)
        screen.blit(panel, panel.get_rect(bottomright=(screen.get_width() - m, screen.get_height() - m)))


def _race_frame(screen: pygame.Surface, session, layout: Layout, events, stage: pygame.Rect, dt: float,
                may_skip: bool = False, phone: Optional[Phone] = None) -> bool:
    """One frame of the race: the events become session actions, then a tick and a draw.
    The race fills stage (16:9) and the rest of the window is plain bars; clicks and
    the mouse are moved into the stage's own coordinates. may_skip: nothing is drawn when the
    car's camera already has a newer frame. Returns whether it was drawn.

        for each event:
            closing the window: Quit
            a key: its action
            a left click inside the stage: what the layout finds there
            give the action to the session
        the phone's buttons, the same way
        tick the session with the held keys
        move the hover animations
        may_skip and a newer frame waits: draw nothing
        draw on the stage, with bars around it
    """
    for event in events:
        action = None
        if event.type == pygame.QUIT:
            action = Action.QUIT
        elif event.type == pygame.KEYDOWN:
            action = KEYS.get(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and stage.collidepoint(event.pos):
            action = layout.click(session, (event.pos[0] - stage.left, event.pos[1] - stage.top))
        if action is not None:
            session.handle(action)
    if phone is not None:
        phone.update(session)
    session.tick(held_keys(pygame.key.get_pressed()))
    mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None
    inside = mouse is not None and stage.collidepoint(mouse)
    layout.update_hover(session, (mouse[0] - stage.left, mouse[1] - stage.top) if inside else None, dt)
    if may_skip and session.frame_waiting:
        return False
    if stage.size != screen.get_size():
        screen.fill(ASPHALT)
    render(screen.subsurface(stage), session, layout)
    _draw_invitation(screen.subsurface(stage), phone)
    return True


def _open_window(size: Optional[Tuple[int, int]]) -> Tuple[pygame.Surface, Tuple[int, int]]:
    """Open the resizable window; returns it and its minimum size. With no size, the
    window is drawn at real pixels on a scaled screen (the size is worked out from
    the scale); an explicit size is used as given."""
    scale = display_scale() if size is None else 1.0          # before pygame.init
    pygame.init()
    if size is None:
        size = window_size(BASE_SIZE, scale, pygame.display.get_desktop_sizes()[0])
    minimum = (round(MIN_SIZE[0] * scale), round(MIN_SIZE[1] * scale))
    screen = pygame.display.set_mode(size, pygame.RESIZABLE)
    pygame.display.set_caption("FPV Race Sim")
    return screen, minimum


def _resized(event, minimum: Tuple[int, int]) -> Optional[pygame.Surface]:
    """The window after a resize event (at least the minimum size), or None if the
    event is not a resize."""
    if event.type == pygame.VIDEORESIZE:
        size = event.size
    elif event.type == pygame.WINDOWSIZECHANGED:
        size = (event.x, event.y)
    else:
        return None
    want = (max(size[0], minimum[0]), max(size[1], minimum[1]))
    screen = pygame.display.get_surface()
    if screen.get_size() != want:
        screen = pygame.display.set_mode(want, pygame.RESIZABLE)
    return screen


class Window:
    """The open window: its picture, the 16:9 stage a race fills and where everything goes on it."""

    def __init__(self, size: Optional[Tuple[int, int]]):
        """Open the window (size None: fitted to the screen) and lay out its stage."""
        self.screen, self.minimum = _open_window(size)
        self.stage = stage_rect(self.screen.get_size())
        self.layout = Layout(self.stage.size)

    def events(self) -> list:
        """The events that wait. After a resize the window has its new size already."""
        events = pygame.event.get()
        for event in events:
            new = _resized(event, self.minimum)
            if new is not None:
                self.screen = new
                if stage_rect(new.get_size()) != self.stage:
                    self.stage = stage_rect(new.get_size())
                    self.layout = Layout(self.stage.size)
        return events


def _drive(window: Window, session, max_frames: Optional[int] = None, phone: Optional[Phone] = None) -> None:
    """Run the session in the window until Quit, Main menu or max_frames, and close it. One with
    wait_frame (the car's) is driven on as soon as a frame arrives: a loop on a clock left each frame
    waiting for its next tick. While the driver drives, the next frame also goes before the
    drawing (DRAW_MAX_GAP_S)."""
    try:
        clock = pygame.time.Clock()
        frames, drawn = 0, -math.inf
        while not (session.quit or session.want_title) and (max_frames is None or frames < max_frames):
            events = window.events()
            may_skip = (hasattr(session, "wait_frame") and session.driver_drives
                        and time.monotonic() - drawn < DRAW_MAX_GAP_S)
            if _race_frame(window.screen, session, window.layout, events, window.stage, clock.get_time() / 1000, may_skip,
                           phone):
                pygame.display.flip()
                drawn = time.monotonic()
            if hasattr(session, "wait_frame"):
                session.wait_frame(1.0 / session.fps)
                clock.tick()                         # only measures the time
            else:
                clock.tick(session.fps)
            frames += 1
    finally:
        session.close()


def run_window(session: Session, size: Optional[Tuple[int, int]] = None, max_frames: Optional[int] = None,
               phone: Optional[Phone] = None) -> None:
    """Open the window and run the session in real time until Quit (or max_frames). phone: the page that shows it too.
    No title and no track screen: this is the window of the real car (--car)."""
    try:
        _drive(Window(size), session, max_frames, phone)
    finally:
        session.close()                              # also when no window opened (closing twice is safe)
        pygame.quit()


def run_app(make_session: Callable[[str], Session], picker: TrackPicker, session: Optional[Session] = None,
            size: Optional[Tuple[int, int]] = None, max_frames: Optional[int] = None,
            ask_file: Callable[[], Optional[str]] = ask_json_file, title: Optional[Title] = None,
            build_scene: Optional[Callable] = None,
            ask_photo: Callable[[], Optional[str]] = ask_picture_file,
            phone: Optional[Phone] = None) -> Optional[Session]:
    """The program's window. With a title it opens on the title screen, whose TRACKS goes on to the
    track screen and whose LIVE drives the real car; ESC on the track screen and Main menu in both
    menus come back to it. Without one: the track screen while there is no race (or the race asked
    for it with T / Tracks), and the race otherwise. Choosing a track closes the old race
    and starts make_session(name). Runs until Quit (or max_frames); returns the last race.
    phone: the page that shows the race, or the real car, on a phone.

        each frame:
            Quit was chosen in the race: stop
            a new window size: new layouts
            on the title screen:
                ESC or closing: stop
                the car's first picture arrived: drive it (its own loop) until Quit or Main menu
                TRACKS chosen: leave the title
            else, no race or the race asked for the track screen:
                "back": to the race, else to the title, else stop
                a track chosen: close the old race and start the new one; a failure is said on the screen
                else draw the track screen
            else:
                one frame of the race; Main menu: close it and show the title
        at the end, close the race, the title and pygame
    """
    try:
        window = Window(size)
        picker_layout = PickerLayout(window.screen.get_size())
        picker_input = PickerInput(picker, picker_layout, ask_file, ask_photo)
        view = None
        if title is not None:
            view = TitleView(title, window.screen.get_size(), *([build_scene] if build_scene is not None else []))
        at_title = title is not None and session is None
        pygame.key.start_text_input()
        clock = pygame.time.Clock()
        frames, done = 0, False
        while not done and (max_frames is None or frames < max_frames):
            if session is not None and session.quit:
                break
            events = window.events()
            # a new window size: the track screen keeps its scroll
            if window.screen.get_size() != picker_layout.size:
                scroll, picker_layout = picker_layout.scroll, PickerLayout(window.screen.get_size())
                picker_layout.scroll = scroll
                picker_layout.scroll_by(0, len(picker.cards))
                picker_input.layout = picker_layout
                if view is not None:
                    view.resize(window.screen.get_size())
            dt = clock.get_time() / 1000
            # --- the title screen, and from it the real car
            if at_title:
                for event in events:
                    if event.type == pygame.QUIT or view.handle(event) == "quit":
                        done = True
                car = None if done else title.poll_car()
                if car is not None:
                    car.menu_items = with_main_menu(car.menu_items)
                    try:
                        _drive(window, car, phone=phone)
                    except OSError as exc:
                        if not car.want_title:
                            raise
                        title.message = f"The recording could not be finished: {exc}"    # a full disk; the car was stopped before
                    finally:
                        title.live.close()               # its camera; the car was stopped before
                    done = car.quit
                    clock.tick()                         # the drive is not time that passed on the title
                    continue
                if title.chosen is not None:
                    title.chosen, at_title = None, False
                view.render(window.screen, dt)
                if phone is not None:
                    phone.update(None)
                _draw_invitation(window.screen, phone)
                fps = TITLE_FPS
            # --- the track screen
            elif session is None or session.want_tracks:
                if phone is not None:
                    phone.update(None)
                for event in events:
                    if event.type == pygame.QUIT:
                        done = True
                    elif picker_input.handle(event) == "back":
                        if session is not None:
                            session.want_tracks = False
                        elif title is not None:
                            at_title = True
                        else:
                            done = True
                if picker.chosen is not None:
                    name, picker.chosen = picker.chosen, None
                    show_view = session is not None and session.show_view
                    if session is not None:
                        session.close()
                    session = None
                    try:
                        session = make_session(name)
                        session.show_view = show_view      # the inset stays as it was
                        if title is not None:
                            session.menu_items = with_main_menu(session.menu_items)
                    except (ValueError, OSError) as exc:  # e.g. a saved file changed on disk
                        picker.message = f"Could not start this track: {exc}"
                else:
                    picker.work()                          # a photo's road is looked for between two frames
                    mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else None
                    picker_layout.update_hover(picker, mouse, dt)
                    render_picker(window.screen, picker, picker_layout)
                fps = PICKER_FPS
            # --- the race
            else:
                _race_frame(window.screen, session, window.layout, events, window.stage, dt, phone=phone)
                fps = session.fps
                if session.want_title:
                    session.close()
                    session, at_title = None, True
            pygame.display.flip()
            clock.tick(fps)
            frames += 1
    finally:
        if session is not None:
            session.close()
        if title is not None:
            title.close()
        pygame.quit()
    return session
