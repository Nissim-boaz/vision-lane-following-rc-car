"""
The real toy car as a small 3D model, drawn with OpenCV polygons: the hero of the title screen.

The car is an amber die-cast SUV, 6.2 x 3.0 cm, with the black FPV camera box on its roof (sizes
measured on the car; the rest read off photos with a ruler, 2026-12-26). No 3D engine: the body is
one loft of cross-sections, its windows, grille and lamps are flat pieces laid on that surface, and
the box, lens, wheels and antenna are simple solids. The mesh is made once; a frame only lights,
projects and fills it. The order of the parts is a fixed logic (which side of a part the eye is on),
so no z-buffer is needed.

Car coordinates: (forward, right, up) in cm, from the floor point under the middle between the
axles. The eye and the lights are brought into these coordinates, so the mesh never moves.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

# --- measured and read off the photos (cm) ---------------------------------------------------
FRONT, REAR = 3.0, -3.2              # bumpers: 6.2 long, the rear one 1.3 behind the rear axle
AXLE = 1.9                           # half of the 3.8 wheelbase
WHEEL_R, WHEEL_W = 0.6, 0.5
WHEEL_MID = 1.17                     # a wheel's middle: the outer faces stay just inside the 3.0 body
ARCH_R = 0.72
BOX_F, BOX_R, BOX_Z = (-1.8, 1.2), 1.15, (2.4, 3.9)   # the camera box: its top is the car's 3.9 height
BOX_CUT = 0.16                       # its chamfered edges
LENS_Z, LENS_R, LENS_F = 3.1, 0.58, 2.0               # lens centre 3.1 up, 3.9 ahead of the rear axle
NOSE_BULGE, TAIL_BULGE = 0.09, 0.06  # how far the middle of each bumper bows out

# (forward, right, up) of the lamps: the two headlamps (forward > 0), then the two tail lamps
LAMPS: Tuple[Tuple[float, float, float], ...] = (
    (2.93, -0.98, 1.12), (2.93, 0.98, 1.12), (-3.2, -1.02, 1.42), (-3.2, 1.02, 1.42))

# --- materials: BGR, ambient, diffuse, highlight strength, highlight sharpness, rim ---------
_MATERIALS = {
    "paint": ((28, 170, 242), 0.52, 0.56, 0.45, 24, 0.40),
    "glass": ((28, 22, 21), 0.80, 0.30, 0.90, 90, 0.35),
    "trim": ((24, 22, 22), 0.75, 0.55, 0.18, 20, 0.25),
    "box": ((55, 53, 53), 0.62, 0.90, 0.16, 16, 0.40),
    "seam": ((22, 21, 21), 0.80, 0.30, 0.0, 1, 0.0),
    "letter": ((165, 200, 214), 0.70, 0.45, 0.15, 20, 0.0),
    "tyre": ((30, 29, 29), 0.70, 0.70, 0.08, 10, 0.25),
    "silver": ((196, 192, 188), 0.55, 0.55, 0.80, 25, 0.2),
    "gap": ((52, 48, 46), 0.80, 0.30, 0.0, 1, 0.0),
    "tail": ((34, 28, 135), 0.80, 0.50, 0.70, 60, 0.3),
    "head": ((120, 105, 92), 0.75, 0.45, 1.00, 50, 0.3),
    "seamy": ((20, 105, 160), 0.60, 0.50, 0.0, 1, 0.0),       # the doors' gaps in the paint
    "green": ((70, 190, 60), 1.0, 0.0, 0.0, 1, 0.0),
}
_NAMES = list(_MATERIALS)
_BASE = np.array([_MATERIALS[n][0] for n in _NAMES], np.float32)
_COEF = np.array([_MATERIALS[n][1:] for n in _NAMES], np.float32)
GLOW_BGR = (255, 70, 45)             # the car's blue LEDs
BODY_SLACK = 0.12
NEAR_CM = 0.2                        # faces nearer the eye's plane than this are left out


class _Faces(NamedTuple):
    """Flat polygons of one vertex count: corners (n, k, 3), outward normals (n, 3), materials (n,)."""
    verts: np.ndarray
    normals: np.ndarray
    mats: np.ndarray


def _faces(polys, mat: str, outward=None) -> _Faces:
    """Polygons with normals from their corners, turned to the side of `outward` (a direction,
    or one per polygon)."""
    v = np.asarray(polys, float)
    k = v.shape[1]
    n = np.cross(v[:, k // 2] - v[:, 0], v[:, (3 * k) // 4] - v[:, k // 4])
    if outward is not None:
        n = np.where((np.sum(n * np.asarray(outward, float), axis=1) < 0)[:, None], -n, n)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    return _Faces(v, n, np.full(len(v), _NAMES.index(mat)))


def _join(parts: List[_Faces]) -> _Faces:
    """Several sets as one, kept in order; corners are repeated up to the largest corner count, so
    that one frame projects and lights them in one go."""
    k = max(p.verts.shape[1] for p in parts)
    parts = [p if p.verts.shape[1] == k else
             p._replace(verts=p.verts[:, np.minimum(np.arange(k), p.verts.shape[1] - 1)]) for p in parts]
    return _Faces(*(np.concatenate(c) for c in zip(*parts)))


# --- the body's shape --------------------------------------------------------------------------

def _smooth_profile(points, width: float = 0.22):
    """A function of the forward place through these (forward, value) points, its kinks rounded
    over `width` cm so the light does not break into bands."""
    f, v = np.array(points, float).T
    grid = np.arange(REAR - 0.5, FRONT + 0.5, 0.01)
    n = max(1, int(width / 0.01))
    values = np.convolve(np.pad(np.interp(grid, f, v), n, mode="edge"), np.ones(n) / n, "same")[n:-n]
    return lambda u: np.interp(u, grid, values)


_top = _smooth_profile([(-3.2, 1.55), (-3.05, 1.82), (-2.75, 2.08), (-2.35, 2.36), (-1.8, 2.46), (-0.4, 2.48),
                        (0.3, 2.40), (0.62, 2.27), (1.45, 1.70), (2.1, 1.66), (2.6, 1.55), (2.85, 1.44),
                        (3.0, 1.27)])
_belt = _smooth_profile([(-3.2, 1.40), (-2.6, 1.56), (0.8, 1.50), (1.8, 1.47), (2.6, 1.30), (3.0, 1.08)], 0.5)
_half = _smooth_profile([(-3.2, 1.08), (-3.08, 1.30), (-2.75, 1.45), (-1.9, 1.52), (-0.9, 1.43), (0.8, 1.43),
                         (1.9, 1.52), (2.45, 1.45), (2.75, 1.30), (2.9, 1.15), (3.0, 0.92)], 0.24)


def _sill(u: np.ndarray) -> np.ndarray:
    """The body's lower edge: flat, tucked up at the bumpers and arched over the wheels."""
    z = np.interp(u, [-3.2, -3.0, -2.6, 2.7, 3.0], [0.68, 0.52, 0.42, 0.42, 0.55])
    for axle in (-AXLE, AXLE):
        d2 = ARCH_R ** 2 - (u - axle) ** 2
        z = np.where(d2 > 0, np.maximum(z, WHEEL_R + np.sqrt(np.maximum(d2, 0))), z)
    return z


def _spline(points: np.ndarray, per: int) -> np.ndarray:
    """Catmull-Rom through points (..., m, 2) along the m axis, `per` steps a segment."""
    p = np.concatenate([points[..., :1, :], points, points[..., -1:, :]], axis=-2)
    p0, p1, p2, p3 = (p[..., i:p.shape[-2] - 3 + i, :] for i in range(4))
    out = []
    for t in np.arange(per) / per:
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    mid = np.stack(out, axis=-2).reshape(points.shape[:-2] + (-1, 2))
    return np.concatenate([mid, points[..., -1:, :]], axis=-2)


def _ring(u: np.ndarray) -> np.ndarray:
    """The right half of the cross-sections at u (n,): (n, m, 2) of (right, up), from the middle
    of the underside round to the middle of the top. Where the roofline rises over the belt the
    upper points become the cabin, narrower at its top; on the bonnet they lie almost flat."""
    zb, hw = _sill(u), _half(u)
    zt = _top(u)
    belt = np.minimum(_belt(u), zt - 0.06)
    cabin = np.clip((zt - belt - 0.1) / 0.6, 0, 1)
    roof = (hw - 0.34) * (1 - cabin) + np.minimum(1.12, hw - 0.2) * cabin    # half width at the roof's edge
    mid = np.maximum(zb + 0.22, 0.95)
    mid = np.minimum(mid, belt - 0.1)
    shoulder = hw - 0.13
    side = zt - 0.14 * cabin - 0.04
    pts = [(np.zeros_like(u), zb), (hw - 0.3, zb), (hw - 0.04, zb + 0.07), (hw, mid),
           (hw - 0.03, np.maximum(belt - 0.16, mid)), (shoulder, belt),
           (shoulder * 0.5 + roof * 0.5 + 0.02, belt * 0.5 + side * 0.5),
           (roof, side), (roof - 0.2, zt - 0.02), (roof * 0.45, zt + 0.02), (np.zeros_like(u), zt + 0.03)]
    return np.stack([np.stack(p, axis=-1) for p in pts], axis=-2)


def _stations() -> np.ndarray:
    """Where the loft is cut: every 0.2 cm, closer at the arches and the rounded ends, wider along
    the straight middle of the flanks (each cut costs 30 polygons a frame)."""
    arches = [a + ARCH_R * math.cos(t) for a in (-AXLE, AXLE) for t in np.linspace(0, math.pi, 9)]
    u = np.concatenate([np.arange(REAR, -1.2, 0.2), np.arange(-1.2, 0.3, 0.3), np.arange(0.3, FRONT, 0.2),
                        arches, [REAR + 0.05, FRONT - 0.05, FRONT]])
    u = np.unique(np.round(u, 3))
    return u[np.concatenate([[True], np.diff(u) > 0.05])]


def _cap(half: np.ndarray, u: float, way: int, bulge: float) -> _Faces:
    """The closed end of the loft at u, a grid over (right, up) as wide at each height as the last
    cross-section, bowed out in the middle so the light slides over it."""
    rows = half[2:]                             # the section's own points, so no gap opens at its outline
    z, width = rows[:, 1], rows[:, 0]
    across = np.linspace(-1, 1, 7)
    grid = np.stack([u + way * bulge * (1 - across ** 2) * np.ones((len(z), 1)), across * width[:, None],
                     z[:, None] * np.ones_like(across)], axis=-1)
    quads = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    cap = _faces(quads, "paint", (way, 0, 0))
    # lit as if it leaned back a little: square to the road the nose came out a dark patch under the bonnet
    normals = cap.normals + (0, 0, 0.45)
    return cap._replace(normals=normals / np.linalg.norm(normals, axis=1)[:, None])


def _body() -> _Faces:
    """The painted body: the loft through the cross-sections and its closed ends."""
    u = _stations()
    # two spans between control points, one where the section is nearly straight (under the windows, the crown)
    half = np.delete(_spline(_ring(u), 2), [11, 13, 19], axis=1)       # (stations, m, 2)
    full = np.concatenate([half, half[:, -2:0:-1] * (-1, 1)], axis=1)  # all the way round
    pts = np.concatenate([np.broadcast_to(u[:, None, None], full.shape[:2] + (1,)), full], axis=2)
    nxt = np.roll(pts, -1, axis=1)
    quads = np.stack([pts[:-1], pts[1:], nxt[1:], nxt[:-1]], axis=2)
    # The underside (the first two spans of the ring, on both sides) is left out: the camera never gets under
    # the car, and where the sill arches over a wheel those faces would stand like walls in front of it
    under = 4
    quads = quads[:, under:full.shape[1] - under].reshape(-1, 4, 3)
    normals = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    # one sign for all: the winding is the same everywhere; the top middle of the roof must look up
    probe = np.argmax(quads[:, :, 2].sum(1) - np.abs(quads[:, :, 0]).sum(1) * 0.01)
    normals *= np.sign(normals[probe, 2]) or 1.0
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-9)[:, None]
    loft = _Faces(quads, normals, np.full(len(quads), _NAMES.index("paint")))
    caps = [_cap(half[0], u[0], -1, TAIL_BULGE), _cap(half[-1], u[-1], 1, NOSE_BULGE)]
    return _join([loft] + caps)


# --- pieces laid on the body -------------------------------------------------------------------

def _section(u: float) -> np.ndarray:
    """One finely cut cross-section (right half) at the forward place u."""
    return _spline(_ring(np.array([u], float)), 4)[0]


def _on_side(u: float, z: float, side: int, lift: float = 0.035) -> Tuple[float, float, float]:
    """The point of the body's flank at (forward, up)."""
    ring = _section(u)
    start = int(np.argmin(np.abs(ring[:, 0] - _half(u)) + (ring[:, 1] < _sill(u) + 0.1)))
    flank = ring[start:-8]                  # from the widest point up to the roof's edge
    y = np.interp(z, flank[:, 1], flank[:, 0]) if z > flank[0, 1] else np.interp(z, ring[4:9, 1], ring[4:9, 0])
    return u, side * (y + lift), z


def _on_top(u: float, r: float, lift: float = 0.045) -> Tuple[float, float, float]:
    """The point of the body's upper surface at (forward, right)."""
    ring = _section(u)
    upper = ring[20:]                       # from the shoulder to the middle of the top
    return u, r, float(np.interp(abs(r), upper[::-1, 0], upper[::-1, 1])) + lift


def _on_end(r: float, z: float, front: bool, lift: float = 0.03) -> Tuple[float, float, float]:
    """The point of the nose or the tail at (right, up): where the body is still |r| wide."""
    u = np.linspace(FRONT, 2.0, 60) if front else np.linspace(REAR, -2.2, 60)
    hw = _half(u)
    reach = float(np.interp(abs(r), hw, u))
    if abs(r) < hw[0]:                       # on the bowed end itself
        bow = (NOSE_BULGE if front else -TAIL_BULGE) * (1 - (r / hw[0]) ** 2)
        reach += bow
    return reach + (lift if front else -lift), r, z


def _strip(place, us, low, high, rows: int, mat: str, outward) -> _Faces:
    """A patch between the curves low(u) and high(u), cut into small quads that follow the body."""
    grid = [[place(u, a + (b - a) * t) for t in np.linspace(0, 1, rows + 1)]
            for u, a, b in ((u, low(u), high(u)) for u in us)]
    g = np.array(grid)
    quads = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    return _faces(quads, mat, outward)


def _line(points: np.ndarray, width: float, mat: str, outward) -> _Faces:
    """A thin band of `width` along the points, lying on the surface that looks towards outward.
    The bands take that direction as their normal: a sliver's own corners give a poor one, and a
    stroke of the far flank then showed through the bonnet."""
    a = np.asarray(points, float)
    normal = np.asarray(outward, float) / np.linalg.norm(outward)
    w = np.cross(a[1:] - a[:-1], normal)
    w *= width / 2 / np.maximum(np.linalg.norm(w, axis=1), 1e-9)[:, None]
    quads = np.stack([a[:-1] - w, a[1:] - w, a[1:] + w, a[:-1] + w], axis=1)
    return _faces(quads, mat, normal)._replace(normals=np.tile(normal, (len(quads), 1)))


def _script() -> List[List[Tuple[float, float]]]:
    """A flowing hand in (along, up) from 0 to 1: a large C, then small loops with the tall strokes of
    "f", "t", "b" and "l" where the word has them."""
    capital = [(0.10 + 0.05 * math.cos(a), 0.45 + 0.55 * math.sin(a)) for a in np.linspace(0.8, 5.4, 12)]
    run = [capital[-1]]
    tall = {3: 0.85, 4: 0.7, 7: 0.9, 8: 0.8}           # the letters that stand up, by their place
    for i in range(10):
        x0 = 0.16 + 0.084 * i
        top = tall.get(i, 0.36)
        for t in np.linspace(1 / 6, 1, 6):
            lean = math.sin(2 * math.pi * t)
            run.append((x0 + 0.084 * t - 0.028 * lean, 0.04 + top * math.sin(math.pi * t) ** 2))
    return [capital, run, [(0.42, 0.42), (0.54, 0.46)]]


_SCRIPT = _script()


def _side_pieces(side: int) -> List[_Faces]:
    """Windows, the dark stripe with its script, door gaps, handles and arch trims of one flank."""
    out = (0.0, float(side), 0.25)

    def flank(u, z):
        """A point on this flank."""
        return _on_side(u, z, side)

    def roofline(u):
        """The highest a window may reach at u."""
        return min(2.24, float(_top(u)) - 0.2)

    parts = []
    # (rear end, front end, how far the rear edge leans) of the three windows; pillars stay yellow between
    for u0, u1, lean in ((-2.42, -1.56, 0.42), (-1.40, -0.36, 0.0), (-0.20, 1.22, 0.0)):
        us = np.linspace(u0, u1, 8)

        def high(u, u0=u0, lean=lean):
            """A window's upper edge, sloped at its rear end by the lean."""
            top = roofline(u)
            if lean and u < u0 + lean:
                top = min(top, 1.62 + (top - 1.62) * (0.25 + 0.75 * (u - u0) / lean))
            return max(top, 1.6)

        parts.append(_strip(flank, us, lambda u: 1.58, high, 2, "glass", out))
    stripe = np.linspace(-1.17, 1.17, 13)
    parts.append(_strip(flank, stripe, lambda u: 0.60, lambda u: 0.70, 1, "trim", out))
    # the "Comfortable" script over the stripe, read from the car's rear on the right and from its nose on the left
    for stroke in _SCRIPT:
        pts = [flank((-0.9 + 1.8 * x + 0.05 * z) * side, 0.74 + 0.30 * z) for x, z in stroke]
        parts.append(_line(pts, 0.032, "trim", out))
    for u in (-1.48, -0.28, 1.12):
        zs = np.linspace(0.76, 1.55, 6)
        parts.append(_line([flank(u - 0.04 * (z - 1), z) for z in zs], 0.032, "seamy", out))
    for u in (-0.95, 0.2):
        parts.append(_line([flank(v, 1.38) for v in np.linspace(u, u + 0.34, 3)], 0.08, "seamy", out))
    for axle in (-AXLE, AXLE):
        arc = [flank(axle + (ARCH_R + 0.03) * math.cos(a), WHEEL_R + (ARCH_R + 0.03) * math.sin(a))
               for a in np.linspace(-0.05, math.pi + 0.05, 18)]
        a = np.array(arc)
        radial = a - (axle, 0, WHEEL_R)
        radial[:, 1] = 0
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        quads = np.stack([a[:-1] - 0.03 * radial[:-1], a[1:] - 0.03 * radial[1:],
                          a[1:] + 0.04 * radial[1:], a[:-1] + 0.04 * radial[:-1]], axis=1)
        parts.append(_faces(quads, "trim", out))
    return parts


def _screen_pieces() -> List[_Faces]:
    """The windscreen and the rear window."""
    def width(u):
        """Half the glass's width at u."""
        return float(_spline(_ring(np.array([u])), 1)[0, 7, 0]) - 0.13

    parts = []
    for u0, u1, look in ((0.50, 1.40, (0.5, 0, 1)), (-2.95, -2.34, (-0.7, 0, 1))):
        us = np.linspace(u0, u1, 7)
        parts.append(_strip(_on_top, us, lambda u: -width(u), width, 6, "glass", look))
    return parts


def _end_pieces() -> List[_Faces]:
    """The grille and intakes, the head and tail lamps, the plate and the badge."""
    def nose(r, z):
        """A point on the nose."""
        return _on_end(r, z, True)

    def nose_over(r, z):
        """A point a little farther out than the nose, for what lies on the dark pieces."""
        return _on_end(r, z, True, 0.075)

    def tail(r, z):
        """A point on the tail."""
        return _on_end(r, z, False)

    ahead, back = (1, 0, 0.08), (-1, 0, 0.08)      # nearly level: from straight above they are not seen
    parts = [_strip(nose, np.linspace(-0.68, 0.68, 9), lambda r: 0.55 + 0.04 * abs(r), lambda r: 0.93, 2,
                    "trim", ahead)]
    for s in (-1, 1):
        rs = np.linspace(0.78, 1.28, 7) * s
        parts.append(_strip(nose, rs, lambda r: 0.59, lambda r: 0.90 + 0.06 * (abs(r) - 0.78), 2, "trim", ahead))
        parts.append(_line([nose_over(r * s, 0.80) for r in np.linspace(0.86, 1.08, 3)], 0.07,
                           "silver", ahead))
        # headlamps: an almond that sweeps back and up towards the corner
        rs = np.linspace(0.60, 1.30, 10) * s

        def mid(r):
            """The height of the headlamp's middle line at r."""
            return 1.07 + 0.14 * (abs(r) - 0.6) / 0.7

        def open_(r):
            """Half the headlamp's height at r."""
            return 0.035 + 0.135 * max(0.0, math.sin(math.pi * (abs(r) - 0.6) / 0.7)) ** 0.6

        parts.append(_strip(nose, rs, lambda r: mid(r) - open_(r) - 0.025, lambda r: mid(r) + open_(r) + 0.025, 1,
                            "trim", ahead))
        parts.append(_strip(nose_over, rs[1:-1], lambda r: mid(r) - open_(r) + 0.035,
                            lambda r: mid(r) + open_(r) - 0.02, 2, "head", ahead))
        rs = np.linspace(0.70, 1.34, 7) * s
        parts.append(_strip(tail, rs, lambda r: 1.30, lambda r: 1.52 + 0.08 * (abs(r) - 0.7), 2, "tail", back))
    for z in (0.67, 0.80):                       # the grille's mesh
        parts.append(_line([nose_over(r, z) for r in np.linspace(-0.62, 0.62, 7)], 0.018, "gap", ahead))
    for r in np.linspace(-0.45, 0.45, 7):
        parts.append(_line([nose_over(r, z) for z in (0.57, 0.91)], 0.018, "gap", ahead))
    parts.append(_strip(tail, np.linspace(-0.55, 0.55, 5), lambda r: 0.98, lambda r: 1.28, 1, "silver", back))
    parts.append(_strip(tail, np.linspace(-1.1, 1.1, 9), lambda r: 0.70, lambda r: 0.94, 1, "trim", back))
    badge = [_on_top(2.62 + 0.08 * math.cos(a), 0.09 * math.sin(a), 0.05) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
    parts.append(_faces(np.array(badge)[[[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]]], "silver", (0, 0, 1)))
    for r in (-0.62, 0.62):                      # the bonnet's two creases
        parts.append(_line([_on_top(u, r * (1.0 - 0.18 * (u - 1.5)), 0.03) for u in np.linspace(1.55, 2.82, 9)],
                           0.028, "seamy", (0, 0, 1)))
    return parts


# --- solids --------------------------------------------------------------------------------

def _camera_box() -> _Faces:
    """A box with chamfered edges and corners, as its 26 flat faces."""
    lo = np.array([BOX_F[0], -BOX_R, BOX_Z[0]])
    hi = np.array([BOX_F[1], BOX_R, BOX_Z[1]])
    mid, half = (lo + hi) / 2, (hi - lo) / 2

    def corner(signs, axis):
        """The corner's point that lies on the main face across `axis`."""
        p = mid + signs * (half - BOX_CUT)
        p[axis] = mid[axis] + signs[axis] * half[axis]
        return p

    polys, looks = [], []
    cycle = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for s in (-1, 1):
            face = []
            for sa, sb in cycle:
                signs = np.zeros(3)
                signs[[axis, a, b]] = s, sa, sb
                face.append(corner(signs, axis))
            polys.append(face)
            looks.append(np.eye(3)[axis] * s)
        for sa, sb in cycle:                    # the edges that run along this axis
            ends = []
            for s in (-1, 1):
                signs = np.zeros(3)
                signs[[axis, a, b]] = s, sa, sb
                ends.append((corner(signs, a), corner(signs, b)))
            polys.append([ends[0][0], ends[1][0], ends[1][1], ends[0][1]])
            looks.append(np.eye(3)[a] * sa + np.eye(3)[b] * sb)
    for k in range(8):
        signs = np.array([1 if k & bit else -1 for bit in (1, 2, 4)], float)
        tri = [corner(signs, i) for i in range(3)]
        polys.append(tri + tri[-1:])
        looks.append(signs)
    return _faces(np.array(polys), "box", np.array(looks))


def _lid(x: float, y: float, lift: float) -> Tuple[float, float, float]:
    """A point of the lettering: x to the car's right and y forward from the lettering's foot
    (read with the nose up, as on the car)."""
    return 0.02 + y, x, BOX_Z[1] + lift


def _letters() -> List[_Faces]:
    """"FPV CAR" over "HD720" and the six slots of the lid (places read off the top photo)."""
    def quads(polys, mat, lift):
        """Four-cornered pieces given on the lid, as faces `lift` cm above it."""
        return _faces(np.array([[_lid(x, y, lift) for x, y in p] for p in polys]), mat, (0, 0, 1))

    def strokes(lines, width, mat, lift):
        """Lines on the lid as bands of this width."""
        polys = []
        for pts in lines:
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                d = math.hypot(bx - ax, by - ay)
                dx, dy = (bx - ax) / d * width / 2, (by - ay) / d * width / 2
                polys.append([(ax - dx - dy, ay - dy + dx), (bx + dx - dy, by + dy + dx),
                              (bx + dx + dy, by + dy - dx), (ax - dx + dy, ay - dy - dx)])
        return quads(polys, mat, lift)

    big = [[(-0.80, 0.34), (-0.80, 0.82), (-0.44, 0.82)], [(-0.78, 0.61), (-0.52, 0.61)],          # F
           [(-0.28, 0.34), (-0.28, 0.82), (0.08, 0.82), (0.08, 0.57), (-0.28, 0.57)],               # P
           [(0.16, 0.82), (0.46, 0.28), (0.80, 0.82)]]                                             # V
    small = [[(-0.02, 0.45), (-0.15, 0.45), (-0.15, 0.26), (-0.02, 0.26)],                          # C
             [(0.04, 0.26), (0.11, 0.45), (0.18, 0.26)], [(0.07, 0.33), (0.15, 0.33)],              # A
             [(0.24, 0.26), (0.24, 0.45), (0.34, 0.45), (0.34, 0.36), (0.24, 0.36), (0.35, 0.26)]]  # R
    digits = []
    x, w, lo, hi, md = -0.70, 0.085, 0.09, 0.21, 0.15
    for glyph in ("H", "D", "7", "2", "0"):
        a, b = x, x + w
        digits += {"H": [[(a, lo), (a, hi)], [(b, lo), (b, hi)], [(a, md), (b, md)]],
                   "D": [[(a, lo), (a, hi), (b, md + 0.03), (b, md - 0.03), (a, lo)]],
                   "7": [[(a, hi), (b, hi), (a + 0.02, lo)]],
                   "2": [[(a, hi), (b, hi), (b, md), (a, lo), (b, lo)]],
                   "0": [[(a, lo), (a, hi), (b, hi), (b, lo), (a, lo)]]}[glyph]
        x += 0.14
    slots = []
    for k in range(6):
        y = -0.14 - 0.245 * k
        slots.append([(-0.66, y), (0.62, y), (0.62, y - 0.095), (-0.66, y - 0.095)])
    glint = [[(0.40, -1.375), (0.60, -1.375), (0.60, -1.425), (0.40, -1.425)]]
    return [strokes(big, 0.12, "letter", 0.012), strokes(small, 0.045, "letter", 0.012),
            quads([[(-0.76, 0.04), (-0.02, 0.04), (-0.02, 0.26), (-0.76, 0.26)]], "letter", 0.010),
            strokes(digits, 0.030, "seam", 0.018), quads(slots, "seam", 0.010), quads(glint, "green", 0.016)]


def _box_seams() -> List[_Faces]:
    """The gap between the lid and the box, round its four sides."""
    f0, f1, r = BOX_F[0] - 0.008, BOX_F[1] + 0.008, BOX_R + 0.008
    z, c = 3.5, BOX_CUT
    loops = [([(f0 + c, -r, z), (f1 - c, -r, z)], (0, -1, 0)), ([(f0 + c, r, z), (f1 - c, r, z)], (0, 1, 0)),
             ([(f0, -r + c, z), (f0, r - c, z)], (-1, 0, 0)), ([(f1, -r + c, z), (f1, r - c, z)], (1, 0, 0))]
    return [_line(pts, 0.05, "seam", look) for pts, look in loops]


def _circle(radius: float, n: int) -> np.ndarray:
    """n points around a circle about (0, 0)."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], axis=1) * radius


def _tube(f0: float, f1: float, radius: float, mat: str, n: int = 24) -> _Faces:
    """The wall of a cylinder lying along the forward axis, at the lens."""
    c = _circle(radius, n)
    ring = np.stack([np.zeros(n), c[:, 0], c[:, 1] + LENS_Z], axis=1)
    a, b = ring + (f0, 0, 0), ring + (f1, 0, 0)
    quads = np.stack([a, np.roll(a, -1, 0), np.roll(b, -1, 0), b], axis=1)
    return _faces(quads, mat, quads.mean(1) - (0, 0, LENS_Z) - quads.mean(1) * (1, 0, 0))


def _disc(f: float, radius: float, mat: str, right: float = 0.0, up: float = 0.0, n: int = 24) -> _Faces:
    """A flat disc facing forward at f, at the lens's height, moved by right and up (cm)."""
    c = _circle(radius, n)
    ring = np.stack([np.full(n, f), c[:, 0] + right, c[:, 1] + LENS_Z + up], axis=1)
    return _faces(ring[None], mat, (1, 0, 0))


def _lens() -> _Faces:
    """The lens barrel and its face, in the order they are drawn."""
    return _join([_tube(BOX_F[1], LENS_F - 0.09, LENS_R, "box"), _tube(LENS_F - 0.09, LENS_F, LENS_R * 1.05, "trim"),
                  _disc(LENS_F, LENS_R * 1.05, "box"), _disc(LENS_F + 0.004, 0.47, "seam"),
                  _disc(LENS_F + 0.008, 0.37, "glass"), _disc(LENS_F + 0.012, 0.20, "seam"),
                  _disc(LENS_F + 0.016, 0.07, "silver", -0.14, 0.13, 10)])


def _mirror(side: int) -> _Faces:
    """A wing mirror: a flattened ball on a short arm."""
    lat = np.linspace(-math.pi / 2, math.pi / 2, 6)
    lon = np.linspace(0, 2 * math.pi, 13)
    a, b = np.meshgrid(lat, lon, indexing="ij")
    p = np.stack([0.13 * np.cos(a) * np.cos(b) + 1.02, 0.24 * np.cos(a) * np.sin(b) + side * 1.55,
                  0.14 * np.sin(a) + 1.70], axis=-1)
    quads = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    ball = _faces(quads, "paint", quads.mean(1) - (1.02, side * 1.55, 1.70))
    arm = _line([(1.05, side * 1.22, 1.6), (1.02, side * 1.45, 1.68)], 0.16, "paint", (0, 0, 1))
    return _join([arm, ball])


def _chassis() -> _Faces:
    """The dark floor pan between the wheels: what is seen under the sills and into the arches."""
    f, r, z = (-2.75, 2.65), 0.86, (0.34, 1.25)
    p = np.array([(a, b, c) for a in f for b in (-r, r) for c in z])
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (1, 3, 7, 5)]
    looks = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1)]
    return _faces(p[np.array(idx)], "gap", np.array(looks))


def _well(axle: float, side: int) -> _Faces:
    """The dark inside of a wheel arch, behind the wheel."""
    a = np.linspace(-0.35, math.pi + 0.35, 14)
    ring = np.stack([axle + ARCH_R * 1.04 * np.cos(a), np.full(len(a), side * 0.9),
                     WHEEL_R + ARCH_R * 1.04 * np.sin(a)], axis=1)
    return _faces(ring[None], "seam", (0, side, 0))


def _wheel(side: int) -> Tuple[_Faces, int]:
    """A wheel around its own middle, its outer face towards `side`: the tyre's tread, then the
    face's layers (tyre, silver rim, the gaps between ten spokes, the hub). Also how many of the
    faces look the same however the wheel has rolled."""
    def ring(radius, lateral, n=20, turn=0.0):
        """A circle around the wheel's axle, `lateral` cm out from its middle."""
        a = np.linspace(0, 2 * math.pi, n, endpoint=False) + turn
        return np.stack([np.cos(a) * radius, np.full(n, side * lateral), np.sin(a) * radius], axis=1)

    half = WHEEL_W / 2
    rows = [ring(WHEEL_R * 0.90, -half), ring(WHEEL_R, -half + 0.07), ring(WHEEL_R, half - 0.07),
            ring(WHEEL_R * 0.90, half)]
    bands = []
    for a, b in zip(rows[:-1], rows[1:]):
        quads = np.stack([a, np.roll(a, -1, 0), np.roll(b, -1, 0), b], axis=1)
        bands.append(_faces(quads, "tyre", quads.mean(1) * (1, 0, 1)))
    out = (0, side, 0)
    gaps = []
    for k in range(10):
        a = 2 * math.pi * k / 10
        width = 0.20 if k % 2 else 0.14
        pts = [(0.13, a - 0.12), (0.37, a - width), (0.37, a + width), (0.13, a + 0.12)]
        gaps.append([(r * math.cos(t), side * (half + 0.012), r * math.sin(t)) for r, t in pts])
    layers = [bands, [_faces(ring(WHEEL_R * 0.90, half)[None], "tyre", out)],
            [_faces(ring(0.44, half + 0.006)[None], "silver", out)],
            [_faces(np.array(gaps), "gap", out)],
            [_faces(ring(0.13, half + 0.02)[None], "silver", out)],
            [_faces(ring(0.055, half + 0.028)[None], "gap", out)]]
    # the tread is a convex drum, so its back-face culled quads never overlap: no sorting needed
    return _join([f for layer in layers for f in layer]), sum(len(f.verts) for layer in layers[:2] for f in layer)


def _axle_wheel(axle: float, side: int) -> Tuple[_Faces, int, int]:
    """The dark of an arch and the wheel in it, as one set of faces, the wheel still around its own
    middle; and where in the set the wheel begins and where the faces that show its roll begin."""
    wheel, still = _wheel(side)
    well = _well(axle, side)
    return _join([well, wheel]), len(well.verts), len(well.verts) + still


def _wire() -> List[Tuple[np.ndarray, float, Tuple[int, int, int]]]:
    """The antenna: its thick foot, the black wire leaning back and a thin shine along it, as
    (points, radius, colour)."""
    base = np.array([[-1.55, -0.42, 3.9], [-1.62, -0.44, 4.45], [-1.95, -0.47, 5.1], [-2.55, -0.50, 5.75]])
    pts = _spline(base[:, [0, 2]], 4)
    wire = np.stack([pts[:, 0], np.interp(pts[:, 1], base[:, 2], base[:, 1]), pts[:, 1]], axis=1)
    foot = np.array([[-1.55, -0.42, 3.88], [-1.56, -0.42, 4.14]])
    return [(foot, 0.13, (34, 32, 32)), (wire, 0.075, (26, 24, 24)), (wire + (0.02, 0, 0.03), 0.016, (120, 105, 100))]


class _Mesh(NamedTuple):
    body: _Faces
    decals: _Faces
    box: _Faces
    lens: _Faces
    mirrors: Dict[int, _Faces]
    chassis: _Faces
    wheels: Dict[Tuple[int, int], Tuple[_Faces, int, int]]     # with the arch's dark: (faces, wheel from, rolls from)
    wire: List[Tuple[np.ndarray, float, Tuple[int, int, int]]]


def _single(mesh):
    """The mesh's numbers in single precision: a frame runs through them about a third faster."""
    if isinstance(mesh, _Faces):
        return _Faces(mesh.verts.astype(np.float32), mesh.normals.astype(np.float32), mesh.mats)
    if isinstance(mesh, dict):
        return {k: _single(v) for k, v in mesh.items()}
    if isinstance(mesh, (tuple, list)):
        return type(mesh)(_single(v) for v in mesh)
    return mesh


@lru_cache(maxsize=1)
def _mesh() -> _Mesh:
    """All the car's parts, made once."""
    decals = _join(_side_pieces(-1) + _side_pieces(1) + _screen_pieces() + _end_pieces())
    mesh = _Mesh(body=_body(), decals=decals, box=_join([_camera_box()] + _box_seams() + _letters()), lens=_lens(),
                 mirrors={s: _mirror(s) for s in (-1, 1)}, chassis=_chassis(),
                 wheels={(a, s): _axle_wheel(a * AXLE, s) for a in (-1, 1) for s in (-1, 1)}, wire=_wire())
    return _Mesh(*(_single(part) for part in mesh))


# --- a frame ----------------------------------------------------------------------------------

class _View(NamedTuple):
    """One frame's camera and lights, in car coordinates."""
    project: np.ndarray       # 3x4, car point -> (u w, v w, w)
    eye: np.ndarray
    lamp: np.ndarray          # towards the floodlight
    light: float
    glow: float


def _view(matrix: np.ndarray, eye: np.ndarray, x: float, y: float, heading: float, light: float,
          glow: float) -> _View:
    """The camera, the eye and the floodlight's direction, taken into the coordinates of the car at (x, y, heading)."""
    c, s = math.cos(heading), math.sin(heading)
    to_world = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    turn = to_world[:3, :3]
    local_eye = turn.T @ (np.asarray(eye, float) - (x, y, 0))
    # the floodlight stands behind the camera, above and to its left
    d = np.array([local_eye[0], local_eye[1], 0.0])
    d /= max(np.linalg.norm(d), 1e-9)
    screen_right = np.array([d[1], -d[0], 0.0])          # the car's frame is left-handed, as the board's
    lamp = 0.45 * d - 0.6 * screen_right + np.array([0, 0, 0.78])
    single = np.float32
    return _View((np.asarray(matrix, float) @ to_world).astype(single), local_eye.astype(single),
                 (lamp / np.linalg.norm(lamp)).astype(single), light, glow)


def _project(view: _View, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Car points to picture points and their depth w; a point nearer than NEAR_CM comes out as NaN."""
    p = points @ view.project[:, :3].T + view.project[:, 3]
    w = p[..., 2]
    return p[..., :2] / np.where(w > NEAR_CM, w, np.nan)[..., None], w


def _colors(view: _View, faces: _Faces, centre: np.ndarray) -> np.ndarray:
    """A colour for each face: ambient and floodlight, a tight highlight, a cool rim light; the
    glass mirrors the night sky and the headlamps shine blue."""
    n, mats = faces.normals, faces.mats
    v = view.eye - centre
    v /= np.linalg.norm(v, axis=1)[:, None]
    ambient, diffuse, spec, sharp, rim = _COEF[mats].T
    facing = np.minimum(np.maximum((n * v).sum(axis=1), 0), 1)
    h = v + view.lamp
    h /= np.linalg.norm(h, axis=1)[:, None]
    lit = ambient + diffuse * np.maximum(n @ view.lamp, 0) + 0.10 * n[:, 2]
    color = _BASE[mats] * (lit * view.light)[:, None]
    shine = spec * np.minimum(np.maximum((n * h).sum(axis=1), 0), 1) ** sharp * view.light
    color += shine[:, None] * np.array([205, 232, 245], np.float32)
    # the rim: an edge seen at a grazing angle catches the pink and blue of the night around it
    color += (rim * (1 - facing) ** 3 * view.light)[:, None] * np.array([205, 150, 185], np.float32)
    glass = mats == _NAMES.index("glass")
    if glass.any():
        mirror = 2 * facing[glass, None] * n[glass] - v[glass]
        sky = np.clip(mirror[:, 2], 0, 1)
        streak = np.exp(-(((centre[glass, 0] * 0.55 + centre[glass, 2] + mirror[:, 2] * 1.2) % 2.3 - 1.1) / 0.22) ** 2)
        color[glass] += (sky ** 1.5)[:, None] * np.array([58, 38, 28], np.float32) + (streak * 38)[:, None]
    head = mats == _NAMES.index("head")
    if view.glow > 0 and head.any():
        k = min(1.0, view.glow)
        color[head] = color[head] * (1 - 0.85 * k) + np.array([255, 190, 150], np.float32) * 0.85 * k
    return np.minimum(np.maximum(color, 0), 255)


class _Item(NamedTuple):
    """Faces ready to be filled, in order: picture points (n, k, 2) and their colours."""
    points: np.ndarray
    colors: np.ndarray


def _prepare(view: _View, faces: _Faces, sort: bool = False, slack: float = 0.0) -> Optional[_Item]:
    """The faces that look at the eye, projected and coloured (farthest first when sorted). slack
    also keeps faces that look away by about that many radians: a sorted surface covers them
    where they are hidden, and without them a curved, nearly edge-on patch shows pinholes."""
    centre = faces.verts.sum(axis=1) / faces.verts.shape[1]
    away = view.eye - centre
    seen = (away * faces.normals).sum(axis=1) > -slack * np.sqrt((away * away).sum(axis=1))
    if not seen.any():
        return None
    part = _Faces(faces.verts[seen], faces.normals[seen], faces.mats[seen])
    centre = centre[seen]
    points, w = _project(view, part.verts)
    near = (w > NEAR_CM).all(axis=1)
    if not near.any():
        return None
    colors = _colors(view, part, centre)
    order = np.flatnonzero(near)
    if sort:
        order = order[np.argsort(-w[order].sum(axis=1), kind="stable")]
    return _Item(points[order], colors[order])


def _antenna(view: _View) -> List[Tuple[np.ndarray, float, Tuple[float, float, float]]]:
    """The antenna as (picture segment, width in pixels, colour)."""
    out = []
    # the focal length in pixels, from the rows of the matrix
    focal = np.linalg.norm(np.cross(view.project[0, :3], view.project[2, :3]))
    for line, radius, color in _mesh().wire:
        p, w = _project(view, line)
        if not (w > NEAR_CM).all():
            continue
        for a, b, depth in zip(p[:-1], p[1:], w[:-1]):
            out.append((np.stack([a, b]), 2 * radius * focal / depth, tuple(v * view.light for v in color)))
    return out


def _wheel_item(view: _View, axle: int, side: int, steer: float, spin: float) -> Optional[_Item]:
    """One wheel with the dark of its arch behind it, rolled by the travel (all four) and turned by
    the steering (the front two)."""
    faces, first, rolls = _mesh().wheels[(axle, side)]
    cs, ss = math.cos(spin), math.sin(spin)
    cd, sd = math.cos(steer if axle > 0 else 0), math.sin(steer if axle > 0 else 0)
    # roll: the top of a wheel moves forward; steering then turns it towards the right for +
    roll = np.array([[cs, 0, ss], [0, 1, 0], [-ss, 0, cs]], np.float32)
    yaw = np.array([[cd, -sd, 0], [sd, cd, 0], [0, 0, 1]], np.float32)
    centre = np.array([axle * AXLE, side * WHEEL_MID, WHEEL_R], np.float32)
    verts, normals = faces.verts.copy(), faces.normals.copy()
    for part, turn in ((slice(first, rolls), yaw), (slice(rolls, None), yaw @ roll)):
        verts[part] = faces.verts[part] @ turn.T + centre
        normals[part] = faces.normals[part] @ turn.T
    return _prepare(view, _Faces(verts, normals, faces.mats))


def _car_items(view: _View, steer: float, spin: float) -> list:
    """Everything of the car in the order it is drawn. Parts that a flat plane separates are
    ordered by the side of that plane the eye is on."""
    mesh = _mesh()
    f, r, up = view.eye
    lower: list = []
    mirrors_near = []
    for side in (-1, 1):
        (mirrors_near if r * side > 1.4 else lower).append(_prepare(view, mesh.mirrors[side]))
    # the far side's wheels, the floor pan, the near side's wheels; on each side the farther one first
    wheels = sorted(((a, s) for a in (-1, 1) for s in (-1, 1)),
                    key=lambda k: (r * k[1] > 0.9, -math.hypot(f - k[0] * AXLE, r - k[1] * WHEEL_MID)))
    far = sum(1 for _, side in wheels if r * side <= 0.9)
    for i, (axle, side) in enumerate(wheels):
        if i == far:
            lower.append(_prepare(view, mesh.chassis))
        lower.append(_wheel_item(view, axle, side, steer, spin))
    if far == len(wheels):
        lower.append(_prepare(view, mesh.chassis))
    lower += [_prepare(view, mesh.body, sort=True, slack=BODY_SLACK), _prepare(view, mesh.decals)] + mirrors_near

    box, lens = [_prepare(view, mesh.box)], [_prepare(view, mesh.lens)]
    box = box + lens if f > BOX_F[1] else lens + box
    wire = _antenna(view)
    box = box + wire if up > BOX_Z[1] else wire + box
    return lower + box if up > BOX_Z[0] else box + lower


def _footprint(view: _View, grow: float) -> Optional[np.ndarray]:
    """The car's rounded outline on the floor, `grow` cm wider all round."""
    f0, f1, r, c = REAR - grow, FRONT + grow, 1.5 + grow, 0.7 + grow * 0.6
    pts = []
    for cf, cr, a0 in ((f1 - c, r - c, 0), (f0 + c, r - c, 90), (f0 + c, c - r, 180), (f1 - c, c - r, 270)):
        for a in np.radians(np.arange(a0, a0 + 91, 30)):
            pts.append((cf + c * math.cos(a), cr + c * math.sin(a), 0.0))
    p, w = _project(view, np.array(pts))
    return p if (w > NEAR_CM).all() else None


def _floor(image: np.ndarray, view: _View) -> Optional[Tuple[int, int, int, int]]:
    """The car's soft shadow and the blue light under it, on the floor; returns the box it changed.
    Both are blurred anyway, so they are worked at a sixth of the size."""
    outline, wide = _footprint(view, 0.0), _footprint(view, 0.55)
    if outline is None or wide is None:
        return None
    px_per_cm = float(np.ptp(outline, axis=0).max()) / 6.5
    margin = 1.2 * px_per_cm + 6
    box = _clip_box(wide.min(0) - margin, wide.max(0) + margin, image.shape)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    roi = image[y0:y1, x0:x1]
    size = (max(1, (x1 - x0) // 6), max(1, (y1 - y0) // 6))
    scale = np.array([size[0] / (x1 - x0), size[1] / (y1 - y0)])

    def soft(points, blur):
        """A blurred mask of the outline, at the small size."""
        mask = np.zeros(size[::-1], np.uint8)
        cv2.fillConvexPoly(mask, np.round((points - (x0, y0)) * scale * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        k = max(3, int(blur * scale[0]) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        # fades to nothing at the box's edge, so no straight cut shows
        mask[[0, -1], :] = 0
        mask[:, [0, -1]] = 0
        return mask

    def full(small):
        """A small mask at the box's size."""
        return cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)

    if view.glow > 0:
        under = cv2.merge([cv2.convertScaleAbs(soft(wide, px_per_cm * 1.5), alpha=0.75 * c * min(view.glow, 1.5) / 255)
                           for c in GLOW_BGR])
        cv2.add(roi, full(under), dst=roi)
    keep = cv2.convertScaleAbs(soft(outline, px_per_cm * 0.9), alpha=-0.72, beta=255)
    cv2.multiply(roi, cv2.cvtColor(full(keep), cv2.COLOR_GRAY2BGR), dst=roi, scale=1 / 255)
    return box


@lru_cache(maxsize=1)
def _bloom() -> np.ndarray:
    """A round glow, 1 in the middle and 0 at the rim."""
    a = np.linspace(-1, 1, 64, dtype=np.float32)
    return np.maximum(1 - np.hypot(a[None, :], a[:, None]), 0) ** 2


def _halos(image: np.ndarray, view: _View) -> List[Tuple[int, int, int, int]]:
    """A blue bloom on each headlamp that looks at the eye; returns the boxes it changed."""
    boxes = []
    for lamp in LAMPS[:2]:
        to_eye = view.eye - lamp
        facing = (to_eye[0] + 0.5 * np.sign(lamp[1]) * to_eye[1]) / np.linalg.norm(to_eye)
        p, w = _project(view, np.array([lamp, (lamp[0], lamp[1], lamp[2] + 0.75)]))
        if facing <= 0.05 or not (w > NEAR_CM).all():
            continue
        radius = float(np.linalg.norm(p[1] - p[0]))
        box = _clip_box(p[0] - radius, p[0] + radius, image.shape)
        if box is None or radius < 1:
            continue
        x0, y0, x1, y1 = box
        move = np.array([[radius / 32, 0, p[0][0] - radius - x0], [0, radius / 32, p[0][1] - radius - y0]])
        fall = cv2.warpAffine(_bloom(), move, (x1 - x0, y1 - y0))
        k = min(view.glow, 1.5) * min(1.0, facing * 1.6)
        add = cv2.merge([cv2.convertScaleAbs(fall, alpha=c * k) for c in GLOW_BGR])
        cv2.add(image[y0:y1, x0:x1], add, dst=image[y0:y1, x0:x1])
        boxes.append(box)
    return boxes


def _clip_box(lo: np.ndarray, hi: np.ndarray, shape) -> Optional[Tuple[int, int, int, int]]:
    """The pixel box (x0, y0, x1, y1, ends excluded) from lo to hi inside the picture, None when empty."""
    x0, y0 = max(0, int(math.floor(lo[0]))), max(0, int(math.floor(lo[1])))
    x1, y1 = min(shape[1], int(math.ceil(hi[0])) + 1), min(shape[0], int(math.ceil(hi[1])) + 1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _fill(image: np.ndarray, items: list, box: Tuple[int, int, int, int]) -> None:
    """Fill the items into a patch two or three times the size, with its coverage as a fourth
    channel, and scale it down onto the picture: smooth edges and no seams between neighbours."""
    x0, y0, x1, y1 = box
    ss = 2 if max(x1 - x0, y1 - y0) > 220 else 3
    patch = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss, 4), np.uint8)
    # a picture pixel's centre is at a whole number; its ss small pixels lie around it
    offset = np.array([0.5 - x0, 0.5 - y0])

    def fixed(points):
        """Picture points as patch pixels in OpenCV's fixed point (1/16)."""
        return np.round(((points + offset) * ss - 0.5) * 16).astype(np.int32)

    fill = cv2.fillConvexPoly
    for item in items:
        if item is None:
            continue
        if isinstance(item, _Item):
            colors = np.full((len(item.colors), 4), 255, np.uint8)
            colors[:, :3] = item.colors
            for poly, color in zip(fixed(item.points), colors.tolist()):
                fill(patch, poly, color, cv2.LINE_8, 4)
        else:
            segment, width, (b, g, r) = item
            a, c = fixed(segment).tolist()
            cv2.line(patch, a, c, (b, g, r, 255), max(1, int(round(width * ss))), cv2.LINE_8, 4)
    small = cv2.resize(patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    roi = image[y0:y1, x0:x1]
    rest = cv2.cvtColor(cv2.bitwise_not(cv2.extractChannel(small, 3)), cv2.COLOR_GRAY2BGR)
    cv2.multiply(roi, rest, dst=roi, scale=1 / 255)
    cv2.add(roi, cv2.cvtColor(small, cv2.COLOR_BGRA2BGR), dst=roi)


def draw_car(image: np.ndarray, matrix: np.ndarray, eye: np.ndarray, x: float, y: float, heading: float,
             steer_deg: float = 0.0, travelled_cm: float = 0.0, light: float = 1.0,
             glow: float = 1.0) -> Optional[Tuple[int, int, int, int]]:
    """Draw the car into image (BGR uint8, in place) as the camera sees it.

    matrix (3x4) takes a world point (X, Y, Z, 1) to (u w, v w, w), w > 0 in front; eye is the
    camera's place in world cm (x right, y down the board, z up). (x, y) is the floor point under
    the middle between the axles. steer_deg turns the front wheels (+ right), travelled_cm rolls
    the wheels, light scales the light on the car and glow the blue LEDs (0: off).

    Returns the box (x0, y0, x1, y1), ends excluded, that holds every changed pixel, or None when
    nothing of the car is in the picture."""
    view = _view(matrix, eye, x, y, heading, light, glow)
    bounds = np.array([(a, b, c) for a in (REAR, FRONT + 0.2) for b in (-1.85, 1.85) for c in (0.0, 3.95)])
    w = _project(view, bounds)[1]
    if not (w > NEAR_CM).any():
        return None
    items = _car_items(view, math.radians(steer_deg), travelled_cm / WHEEL_R)
    drawn = [i.points.reshape(-1, 2) if isinstance(i, _Item) else i[0] for i in items if i is not None]
    car = None
    if drawn:
        pts = np.concatenate(drawn)
        car = _clip_box(pts.min(0) - 3, pts.max(0) + 3, image.shape)
    boxes = [_floor(image, view)]
    if car is not None:
        _fill(image, items, car)
        boxes.append(car)
    if glow > 0:
        boxes += _halos(image, view)
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    lo, hi = np.min(boxes, axis=0), np.max(boxes, axis=0)
    return int(lo[0]), int(lo[1]), int(hi[2]), int(hi[3])
