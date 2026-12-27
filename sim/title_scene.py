"""
The title screen's moving picture: the real car at night on the real pink mat, under the
floodlights of the race's stadium, seen by a camera that flies around it.

There are two places for the camera, one for each choice of the menu, and it flies from one to
the other: close to the car (LIVE), and high over the board (TRACKS).

Nothing here drives or decides: the car follows the middle of the road. The floor is the
simulator's own picture of the mat (sim/draw.py) with the night's light laid on it once, so that a
frame only has to be seen from another place: a floor seen by a camera is a quick warp (0.7 ms at
1280x720 on the development laptop), and the car is a small model (sim/car_model.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from core import car_specs
from sim import backdrop
from sim.backdrop import Stadium
from sim.car_model import LAMPS, draw_car
from sim.draw import render_texture
from sim.track import load_track

TRACK = "real_mat"
PPC = 12.0                      # the floor's picture, pixels per cm
MIPS = 6
FOCAL = 1.22                    # of the window's height: about 73 degrees across a 16:9 window
STRAIGHT_CM_S, TURN_CM_S = 44.0, 25.0   # faster than the real car (about 20): from this near, its speed looks slow
SWING_CM = 9.0                  # the camera follows the car's turns this much later: in a turn one sees its side
MID_AXLES_CM = car_specs.WHEELBASE_CM / 2

# the night: everything is BGR
POOL = np.array([1.02, 1.0, 1.03], np.float32)      # the floodlights' light on the mat...
DARK = np.array([0.13, 0.085, 0.08], np.float32)    # ...and what is left of it far outside them
SKY_TOP, SKY_LOW = (30, 13, 8), (92, 44, 48)
STAND_LIGHT = np.array([0.50, 0.40, 0.40], np.float32)
BLUE = np.array([255, 78, 26], np.float32)          # the LEDs under the car and in its headlights


@dataclass(frozen=True)
class Shot:
    """A place for the camera: where it stands, what it looks at, and where in the window that is."""
    place: np.ndarray
    target: np.ndarray
    at: Tuple[float, float]         # shares of the window's width and height

    def mixed(self, other: "Shot", part: float) -> "Shot":
        """The shot between this one (part = 0) and the other (part = 1)."""
        mix = lambda a, b: a + (b - a) * part
        return Shot(mix(self.place, other.place), mix(self.target, other.target),
                    (mix(self.at[0], other.at[0]), mix(self.at[1], other.at[1])))


def ease(x: float) -> float:
    """0 to 1, slow at both ends."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def camera_matrix(shot: Shot, size: Tuple[int, int]) -> np.ndarray:
    """The 3x4 matrix of a camera that stands upright: (x, y, z, 1) cm -> (u*w, v*w, w) pixels.
    World: x to the right and y down on the board, z up (as in sim/track.py)."""
    w, h = size
    ahead = shot.target - shot.place
    ahead = ahead / np.linalg.norm(ahead)
    right = np.array([-ahead[1], ahead[0], 0.0]) / math.hypot(ahead[0], ahead[1])
    up = np.array([0.0, 0.0, 1.0]) - ahead[2] * ahead
    up /= np.linalg.norm(up)
    f = FOCAL * h
    lens = np.array([[f, 0, shot.at[0] * w], [0, f, shot.at[1] * h], [0, 0, 1.0]])
    turn = np.stack([right, -up, ahead])
    return lens @ np.c_[turn, -turn @ shot.place]


class Way:
    """The car's lap: along the middle of the road, slower in the turns."""

    def __init__(self, track, step_cm: float = 0.5):
        """Work out the whole lap once, every step_cm: the smoothed middle of the road, the car's and the
        camera's headings, the bend, and the time at each place by a speed that drops in the turns."""
        n = max(8, round(track.length / step_cm))
        s = np.arange(n) * (track.length / n)
        pts = np.array([track.pose_at(q)[:2] for q in s])
        pts = np.stack([_ring_smooth(pts[:, j], 2.0 / step_cm) for j in (0, 1)], axis=1)
        d = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        lap_turn = 2 * math.pi * round((heading[-1] - heading[0]) / (2 * math.pi))
        # the camera's own heading: the car's of the last SWING_CM (a lap before and after make it a ring)
        long = np.r_[heading - lap_turn, heading]
        k = np.exp(-np.arange(int(5 * SWING_CM / step_cm)) * step_cm / SWING_CM)
        late = np.convolve(long, k / k.sum())[n:2 * n]
        bend = np.gradient(np.r_[heading[-2:] - lap_turn, heading, heading[:2] + lap_turn])[2:-2] / (track.length / n)
        bend = _ring_smooth(bend, 2.0 / step_cm)
        speed = TURN_CM_S + (STRAIGHT_CM_S - TURN_CM_S) * np.exp(-(np.abs(bend) * 22.0) ** 2)
        speed = _ring_smooth(speed, 8.0 / step_cm)
        self.length, self.lap_turn = track.length, lap_turn
        self._t = np.r_[0.0, np.cumsum((track.length / n) / speed)]
        self.lap_s = float(self._t[-1])
        self._s = np.r_[s, track.length]
        close = lambda a, turn=0.0: np.r_[a, a[0] + turn]
        self._x, self._y = close(pts[:, 0]), close(pts[:, 1])
        self._heading, self._late = close(heading, lap_turn), close(late, lap_turn)
        self._bend = close(bend)
        self._start_t = float(np.interp(track.start_cm % track.length, self._s, self._t))

    def at(self, t: float) -> Tuple[float, float, float, float, float, float]:
        """(x, y, heading, the camera's later heading, front-wheel angle in degrees, cm driven) after t
        seconds of driving from the start line."""
        laps, rest = divmod(t + self._start_t, self.lap_s)
        s = float(np.interp(rest, self._t, self._s))
        q = lambda a: float(np.interp(s, self._s, a))
        steer = math.degrees(math.atan(car_specs.WHEELBASE_CM * q(self._bend)))
        return (q(self._x), q(self._y), q(self._heading) + laps * self.lap_turn, q(self._late) + laps * self.lap_turn,
                steer, laps * self.length + s)


def _ring_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing (sigma in samples) of values around a closed loop."""
    n = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    return np.convolve(np.r_[a[-n:], a, a[:n]], k / k.sum(), "valid")


class TitleScene:
    """picture(size, t, driven_s, over) draws the scene of a moment. progress(part) is called while it is built
    (0 to 1), which takes about a second: the title screen does that in the background."""

    def __init__(self, progress: Callable[[float], None] = lambda part: None):
        """Make everything that does not change from frame to frame: the car's lap, the floor at night, the
        stadium and the car's light on the floor."""
        track = load_track(TRACK)
        self.board = np.array([track.sheet_cm[0] / 2, track.sheet_cm[1] / 2, 0.0])
        self.way = Way(track)
        progress(0.2)
        texture = render_texture(track, ppc=PPC)
        progress(0.5)
        self.origin = np.array(texture.origin_cm)
        self._mips = self._night_floor(texture.image, track.sheet_cm)
        progress(0.7)
        self._strip = _night_stadium()
        progress(0.95)
        self._glow, self._shade, self._patch = _car_light()
        self._grade: Optional[Tuple[Tuple[int, int], np.ndarray]] = None
        self._row: Optional[Tuple[int, np.ndarray]] = None
        progress(1.0)

    def _night_floor(self, day: np.ndarray, sheet_cm) -> List[np.ndarray]:
        """The floor's picture in the pool of the floodlights, and its smaller copies for what is far."""
        h, w = day.shape[:2]
        x = (np.arange(w, dtype=np.float32) / PPC + self.origin[0] - sheet_cm[0] / 2) / (0.78 * sheet_cm[0])
        y = (np.arange(h, dtype=np.float32) / PPC + self.origin[1] - sheet_cm[1] / 2) / (0.86 * sheet_cm[1])
        pool = np.exp(-1.15 * (x[None, :] ** 2 + y[:, None] ** 2))[..., None]
        night = np.clip(day * (DARK + (POOL - DARK) * pool), 0, 255).astype(np.uint8)
        mips = [night]
        for _ in range(MIPS - 1):
            mips.append(cv2.pyrDown(mips[-1]))
        return mips

    # --- the camera -----------------------------------------------------------------

    def shots(self, t: float, driven_s: float) -> Tuple[Shot, Shot]:
        """The camera at the car and the one over the board, t seconds after the picture began."""
        x, y, _, late, _, _ = self.way.at(driven_s)
        arrive = ease(t / 2.2)                      # it begins close to the wheels and moves back
        around = late + math.radians(34 + 16 * math.sin(2 * math.pi * t / 23))
        far, up = 9.0 + 7.5 * arrive, 2.6 + (3.6 + 1.0 * math.sin(2 * math.pi * t / 17)) * arrive
        near = Shot(np.array([x + far * math.cos(around), y + far * math.sin(around), up]),
                    np.array([x, y, 1.9]), (0.68, 0.60))
        sway = 10 * math.sin(2 * math.pi * t / 29)
        high = Shot(self.board + (sway, 84.0, 92.0), self.board + (0.0, 3.0, 0.0), (0.70, 0.60))
        return near, high

    # --- one frame ---------------------------------------------------------------------

    def picture(self, size: Tuple[int, int], t: float, driven_s: float, over: float = 0.0) -> np.ndarray:
        """The scene (BGR, size (w, h)) t seconds after it began, the car having driven for driven_s;
        over: 0 at the car, 1 over the board."""
        near, high = self.shots(t, driven_s)
        shot = near.mixed(high, ease(over))
        matrix = camera_matrix(shot, size)
        out = np.empty((size[1], size[0], 3), np.uint8)
        x, y, heading, _, steer, driven = self.way.at(driven_s)
        first = self._floor(out, matrix)
        self._sky(out, shot, size, first, t)
        self._light_floor(out, matrix, x, y, heading)
        box = draw_car(out, matrix, shot.place, x, y, heading, steer_deg=steer, travelled_cm=driven)
        if box is not None:
            self._flares(out, matrix, shot.place, x, y, heading)
        return cv2.multiply(out, self._grading(size), dst=out, scale=1 / 255)

    def _floor(self, out: np.ndarray, matrix: np.ndarray) -> int:
        """Warp the floor in, each band of rows from the copy whose pixels are about as large as the
        screen's (the far lines would flicker else). Returns the first row below the horizon."""
        h, w = out.shape[:2]
        to_floor = np.linalg.inv(matrix[:, [0, 1, 3]])
        to_texture = np.array([[PPC, 0, -self.origin[0] * PPC], [0, PPC, -self.origin[1] * PPC], [0, 0, 1.0]]) @ to_floor
        rows = np.arange(h, dtype=float)
        middle, beside = (to_texture @ np.stack([np.full(h, c), rows, np.ones(h)]) for c in (w / 2, w / 2 + 1))
        below = middle[2] * np.sign(middle[2, -1]) > 1e-9
        first = min(h - 2, int(np.argmax(below)) + 1)
        p = middle[:2, first:] / middle[2, first:]
        down = np.linalg.norm(np.gradient(p, axis=1), axis=0)
        across = np.linalg.norm(beside[:2, first:] / beside[2, first:] - p, axis=0)
        level = np.clip(np.floor(np.log2(np.maximum(np.sqrt(down * across), 1.0)) + 0.35), 0, MIPS - 1).astype(int)
        edges = np.r_[0, np.flatnonzero(np.diff(level)) + 1, len(level)]
        for a, b in zip(edges[:-1], edges[1:]):
            k, r = 0.5 ** level[a], first + int(a)
            warp = np.diag([k, k, 1.0]) @ to_texture @ np.array([[1, 0, 0], [0, 1, r], [0, 0, 1.0]])
            image = self._mips[level[a]]
            cv2.warpPerspective(image, warp, (w, int(b - a)), dst=out[r:first + int(b)],
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=tuple(float(v) for v in image[0, 0]))
        return first

    def _sky(self, out: np.ndarray, shot: Shot, size: Tuple[int, int], first: int, t: float) -> None:
        """The stadium above the horizon, standing on it."""
        if first <= 0:
            return
        w, h = size
        strip = self._strip[int(t / backdrop.CROWD_PERIOD_S) % len(self._strip)]
        rows, around = strip.shape[0], strip.shape[1]
        f = FOCAL * h
        look = math.atan2(shot.target[1] - shot.place[1], shot.target[0] - shot.place[0])
        turn = np.arctan((np.arange(w, dtype=np.float32) - shot.at[0] * w) / f) + look
        cols = (turn / (2 * math.pi) * around) % around
        scale = around / (2 * math.pi * f)              # strip pixels per screen pixel
        ys = rows - 1 - (first - 1 - np.arange(first, dtype=np.float32)) * scale
        map_x = np.broadcast_to(cols.astype(np.float32), (first, w))
        map_y = np.broadcast_to(np.maximum(ys, 0)[:, None], (first, w))
        out[:first] = cv2.remap(strip, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_WRAP)

    def _light_floor(self, out: np.ndarray, matrix: np.ndarray, x: float, y: float, heading: float) -> None:
        """The car's shadow, its blue light on the floor and its headlights' beams."""
        h, w = out.shape[:2]
        (back, left), ppc = self._patch
        ph, pw = self._shade.shape[:2]
        c, s = math.cos(heading), math.sin(heading)
        # the patch's pixel (forward, side) -> world cm -> the screen
        place = np.array([[c / ppc, -s / ppc, x + c * back - s * left], [s / ppc, c / ppc, y + s * back + c * left], [0, 0, 1.0]])
        warp = matrix[:, [0, 1, 3]] @ place
        corners = (warp @ np.array([[0, pw, pw, 0], [0, 0, ph, ph], [1, 1, 1, 1.0]])).T
        seen = []                                       # the part of it before the camera, which may stand in the beam
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            if a[2] > 0.5:
                seen.append(a)
            if (a[2] > 0.5) != (b[2] > 0.5):
                seen.append(a + (0.5 - a[2]) / (b[2] - a[2]) * (b - a))
        if not seen:
            return
        px = np.array(seen).T
        px = px[:2] / px[2]
        x0, y0 = np.maximum(np.floor(px.min(axis=1)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(px.max(axis=1)).astype(int) + 1, (w, h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        warp = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ warp
        part, size = out[y0:y1, x0:x1], (int(x1 - x0), int(y1 - y0))
        shade = cv2.warpPerspective(self._shade, warp, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        glow = cv2.warpPerspective(self._glow, warp, size, flags=cv2.INTER_LINEAR)
        cv2.multiply(part, shade, dst=part, scale=1 / 255)
        cv2.add(part, glow, dst=part)

    def _flares(self, out: np.ndarray, matrix: np.ndarray, eye: np.ndarray, x: float, y: float, heading: float) -> None:
        """A small star of light on each lamp that looks at the camera."""
        c, s = math.cos(heading), math.sin(heading)
        for forward, side, up in LAMPS:
            p = np.array([x + c * forward - s * side, y + s * forward + c * side, up])
            to_eye = (eye - p) / np.linalg.norm(eye - p)
            facing = (to_eye[0] * c + to_eye[1] * s) * (1 if forward > 0 else -1)
            if facing <= 0.05:
                continue
            q = matrix @ np.r_[p, 1.0]
            if q[2] <= 0:
                continue
            size = FOCAL * out.shape[0] / q[2]                  # pixels per cm there
            colour = (255, 170, 120) if forward > 0 else (30, 20, 235)
            _add_star(out, q[0] / q[2], q[1] / q[2], (1.5 if forward > 0 else 0.7) * size, colour, 0.9 * facing)

    def _grading(self, size: Tuple[int, int]) -> np.ndarray:
        """Darker towards the corners, and on the left, where the title and the menu stand."""
        if self._grade is None or self._grade[0] != size:
            w, h = size
            x, y = np.linspace(0, 1, w, dtype=np.float32)[None, :], np.linspace(-1, 1, h, dtype=np.float32)[:, None]
            left = 0.42 + 0.58 * np.clip((x - 0.10) / 0.48, 0, 1) ** 1.4
            corner = 1 - 0.42 * np.clip((x * 2 - 1.25) ** 2 * 0.55 + y ** 2 * 0.62, 0, 1) ** 1.5
            grade = np.round(255 * left * corner).astype(np.uint8)
            self._grade = (size, cv2.merge([grade, grade, grade]))
        return self._grade[1]


def _add_star(out: np.ndarray, u: float, v: float, radius: float, colour, strength: float) -> None:
    """Add a soft round light to the picture."""
    r = int(math.ceil(radius))
    x0, y0, x1, y1 = max(0, int(u) - r), max(0, int(v) - r), min(out.shape[1], int(u) + r + 1), min(out.shape[0], int(v) + r + 1)
    if r < 2 or x1 <= x0 or y1 <= y0:
        return
    d2 = ((np.arange(x0, x1, dtype=np.float32) - u) ** 2)[None, :] + ((np.arange(y0, y1, dtype=np.float32) - v) ** 2)[:, None]
    light = strength * (0.75 * np.exp(-d2 / (0.16 * radius) ** 2) + 0.35 * np.exp(-d2 / (0.42 * radius) ** 2))
    part = out[y0:y1, x0:x1]
    cv2.add(part, np.clip(light[..., None] * np.array(colour, np.float32), 0, 255).astype(np.uint8), dst=part)


def _car_light():
    """What the car does to the floor's light, as pictures in its own cm (forward to the right, its right
    side down): the blue it adds, the shadow under it, and (their corner in cm, pixels per cm)."""
    ppc, back, ahead, side = 10.0, -9.0, 26.0, 11.0
    f = np.arange(round((ahead - back) * ppc), dtype=np.float32) / ppc + back
    s = np.arange(round(2 * side * ppc), dtype=np.float32) / ppc - side
    f, s = np.meshgrid(f, s)
    out = np.hypot(np.maximum(np.abs(f - 0.2) - 2.4, 0), np.maximum(np.abs(s) - 1.0, 0))      # cm from the car's middle part
    under = 0.95 * np.exp(-(out / 1.5) ** 2) + 0.28 * np.exp(-(out / 4.2) ** 2)
    beams = np.zeros_like(f)
    nose = 2.9
    for lamp in (-1.0, 1.0):
        d = np.maximum(f - nose, 0.01)
        beams += np.where(f > nose, np.exp(-((s - lamp - 0.02 * lamp * d) / (0.45 + 0.17 * d)) ** 2) * np.exp(-d / 8.5), 0)
    edge = np.clip(np.minimum(np.minimum(f - back, ahead - f), side - np.abs(s)) / 2.5, 0, 1)      # nothing at the patch's edge
    glow = (under * edge)[..., None] * BLUE + (0.85 * beams * edge)[..., None] * np.array([235, 165, 120], np.float32)
    shade = 1 - 0.88 * np.exp(-(out / 0.9) ** 2)
    shade = np.round(255 * shade).astype(np.uint8)
    return np.clip(glow, 0, 255).astype(np.uint8), cv2.merge([shade] * 3), ((back, -side), ppc)


def _night_stadium(width: int = 3840, rows: int = 288) -> List[np.ndarray]:
    """The race's stadium (sim/backdrop.py) at night with its floodlights on, once for each picture of
    its crowd."""
    day = Stadium(width, rows)
    down = np.linspace(0, 1, rows, dtype=np.float32)[:, None, None]
    sky = np.array(SKY_TOP, np.float32) * (1 - down) + np.array(SKY_LOW, np.float32) * down
    sky = np.repeat(sky, width, axis=1)
    rng = np.random.default_rng(3)
    for _ in range(260):
        r, c, light = int(rng.uniform(0, 0.62 * rows)), int(rng.integers(width)), rng.uniform(40, 170)
        sky[r, c] += light
    lamps = cv2.inRange(day.bases[0], tuple(v - 2 for v in backdrop.LIGHTS), tuple(min(255, v + 2) for v in backdrop.LIGHTS))
    lamps = lamps.astype(np.float32) / 255 * (np.arange(rows) < 0.55 * rows)[:, None]
    glow = 5.0 * _blur_ring(lamps, 4) + 22.0 * _blur_ring(lamps, 16) + 60.0 * _blur_ring(lamps, 55)
    glow = glow[..., None] * np.array([255, 232, 214], np.float32) * 0.55 + lamps[..., None] * 255
    out, open_sky = [], day.sky_only[..., None]
    for base in day.bases:
        night = open_sky * sky + (1 - open_sky) * base * STAND_LIGHT
        flash = np.zeros((rows, width), np.float32)     # the crowd's cameras
        crowd = np.argwhere((base[..., 0] == 150) & (base[..., 1] == 185) & (base[..., 2] == 225))
        for r, c in crowd[rng.integers(len(crowd), size=26)] if len(crowd) else ():
            flash[r, c] = 1.0
        flash = (18 * _blur_ring(flash, 1.6) + 40 * _blur_ring(flash, 5))[..., None] * 200
        out.append(np.clip(night + glow + flash, 0, 255).astype(np.uint8))
    return out


def _blur_ring(a: np.ndarray, sigma: float) -> np.ndarray:
    """A blur that goes on around the strip's ends."""
    n = int(3 * sigma) + 1
    wide = np.concatenate([a[:, -n:], a, a[:, :n]], axis=1)
    return cv2.GaussianBlur(wide, (0, 0), sigma)[:, n:-n]
