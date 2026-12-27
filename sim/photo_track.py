"""
A track from a phone's picture of a real board, taken from above: where the board lies in the picture, the board as
seen from straight above, the road drawn on it, and that road as a Track.

    picture = read_picture("board.jpg")
    corners = find_board(picture)                   # None: the picture is the board (whole_picture)
    flat = straighten(picture, corners)
    road = find_road(flat)                          # or PhotoError, whose message is for the user
    track = to_track(road, guess_size(road), "my board")
    floor = floor_picture(flat, road, track.sheet_cm)

The road is the closed way between two lines. A line is what is darker (or lighter) than the paper on both its sides,
and a road without lines ends where its colour does, so no colour of a pen or a paper is written down here. What no
pen has drawn (a toy car that stands on the road) hides the lines, and they are carried on behind it.

A Road is in shares of the board, not in cm: a picture does not say how large the board is, only its shape.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np

from sim import draw
from sim.track import Track

MAX_PX = 1600               # a picture is read at most this long: the thinnest line is still 2 px wide


class PhotoError(ValueError):
    """A picture no track can be made of; the message is shown to the user as it is."""


# ---- the picture and the board in it --------------------------------------------------------

def read_picture(path: Union[str, Path]) -> np.ndarray:
    """The picture (BGR) as the phone held it, at most MAX_PX on its long side."""
    try:
        data = np.fromfile(str(path), np.uint8)             # cv2.imread cannot open a Hebrew path on Windows
        picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None      # turned by its EXIF
    except (OSError, cv2.error):
        picture = None
    if picture is None:
        raise PhotoError("This file cannot be read as a picture. Use a JPG or PNG; a HEIC picture (iPhone) must be "
                         "saved as JPG first.")
    k = MAX_PX / max(picture.shape[:2])
    if k >= 1:
        return picture
    size = (max(1, round(picture.shape[1] * k)), max(1, round(picture.shape[0] * k)))
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA)


def whole_picture(picture: np.ndarray) -> np.ndarray:
    """The corners of a picture that is cropped to its board."""
    h, w = picture.shape[:2]
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5


SEARCH_PX = 640             # the board is looked for on a picture this long...
CLEAN_PX = (9, 15)          # ...cleaned of the lines drawn on it and of tile joints up to this wide: 15 px for thick
                            # lines seen from near, 9 for a mat whose road leaves only a thin strip at its edge
STEP_PX = 5                 # the colours this far to both sides of a line are compared
STEP = 2.5                  # ...and differ by at least this (Lab) at a board's side
SUPPORT = 0.7               # ...along this part of every side (122 simulated pictures: 0.82-1 for the board, up to
                            # 0.61 for four lines of the drawing)
EDGE = 6                    # least difference (0-255) of paper and floor for a point of the board's edge
# In shares of the board's long side: how far from its first guess a side is looked for, and how wide a strip of
# paper inside it and of floor outside it are compared. On a 100 cm board the outer line is drawn 1.4-3 cm from the
# edge, and blurred it is as grey as a floor, but only for 1 cm.
EDGE_REACH, EDGE_PAPER, EDGE_FLOOR = 0.025, 0.012, 0.02
EDGE_LINE = 0.016
CORNER = 0.12               # ...also in the last part of each side: a dark road's outline has round corners
SIDES = 26                  # lines tried as the board's sides


def _lab(picture: np.ndarray) -> np.ndarray:
    """The picture in Lab colours, where equal distances look equally different to the eye."""
    return cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def _straight_edges(clean: np.ndarray) -> np.ndarray:
    """The straight edges in the picture as lines (x, y, dx, dy), those with the most edge first.

        find the short straight pieces of edge in each colour channel
        until SIDES lines are found:
            try the longest pieces: which line through one of them has the most pieces on it?
            take that line, and its pieces out of the search
    """
    finder = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, quant=1.0)
    found = [finder.detect(clean[:, :, c].copy())[0] for c in range(3)]       # pink and wood differ in blue only
    found = [f.reshape(-1, 4) for f in found if f is not None]
    if not found:
        return np.empty((0, 4))
    ends = np.vstack(found).astype(float).reshape(-1, 2, 2)
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    ends, length = ends[length > 10], length[length > 10]
    lines = []
    while len(ends) and len(lines) < SIDES:
        best = None
        for i in np.argsort(-length)[:8]:                   # the line with the most pieces on it
            p, d = ends[i, 0], (ends[i, 1] - ends[i, 0]) / length[i]
            for _ in range(2):
                off = np.abs((ends - p) @ np.array([-d[1], d[0]])).max(axis=1)
                on = off < 3.5
                if not on.any():
                    break
                vx, vy, x, y = cv2.fitLine(ends[on].reshape(-1, 2).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                p, d = np.array([x, y], float), np.array([vx, vy], float)
            if on.any() and (best is None or length[on].sum() > best[0]):
                best = (length[on].sum(), np.r_[p, d], on)
        if best is None:
            break
        lines.append(best[1])
        ends, length = ends[~best[2]], length[~best[2]]
    return np.array(lines)


def _without_lines(small: np.ndarray, px: int) -> np.ndarray:
    """The picture without lines up to px wide, dark or light. Closing and opening keep a straight edge where it is,
    also when a line is drawn close to it (a median pulled the board's side onto its outer line)."""
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
    clean = cv2.morphologyEx(cv2.morphologyEx(small, cv2.MORPH_CLOSE, window), cv2.MORPH_OPEN, window)
    return cv2.medianBlur(clean, 5)


def find_board(picture: np.ndarray) -> Optional[np.ndarray]:
    """The board's corners (4, 2) in px, clockwise in the picture from the top left one; None when the picture
    is the board itself or no board stands out from the floor."""
    k = SEARCH_PX / max(picture.shape[:2])
    small = cv2.resize(picture, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    found = [_best_quad(clean, _straight_edges(clean)) for clean in (_without_lines(small, px) for px in CLEAN_PX)]
    for _, quad in sorted((f for f in found if f is not None), key=lambda f: -f[0]):
        quad = _on_edges(picture, (quad + 0.5) / k - 0.5)
        if quad is not None:
            return _top_left_first(quad).astype(np.float32)
    return None


def _best_quad(clean: np.ndarray, lines: np.ndarray) -> Optional[Tuple[float, np.ndarray]]:
    """The four lines with a change of colour all along the sides between them.

        for each line, all along it: does the colour change across it there?
        for every two pairs of nearly parallel lines, one pair crossing the other:
            corners = where they cross; they must lie in the picture and go around enough of it
            support = the share of each side along which the colour changes
            at least three corners must be seen on both their sides
        the best one has much support on every side, and is large
    """
    n = len(lines)
    if n < 4:
        return None
    h, w = clean.shape[:2]
    lab = _lab(clean)
    p, d = lines[:, :2], lines[:, 2:]
    normal = np.c_[-d[:, 1], d[:, 0]]
    # where line i meets line j, as the way along line i
    den = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    gap = p[None] - p[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        meet = (gap[..., 0] * d[None, :, 1] - gap[..., 1] * d[None, :, 0]) / den
    meet[np.abs(den) < math.sin(math.radians(40))] = np.nan
    # the change of colour across each line, summed along it
    reach = int(math.hypot(w, h)) + 2
    t = np.arange(-reach, reach + 1)
    at = p[:, None] + d[:, None] * t[None, :, None]
    side = [_look_up(lab, at + s * STEP_PX * normal[:, None]) for s in (1, -1)]
    inside = ((at >= 0) & (at < [w, h])).all(axis=2)
    step = (np.linalg.norm(side[0] - side[1], axis=2) > STEP) & inside
    total = np.c_[np.zeros(n), np.cumsum(step, axis=1)]

    i, j = np.triu_indices(n, 1)
    alike = np.abs(den[i, j]) < math.sin(math.radians(35))          # opposite sides are nearly parallel
    i, j = i[alike], j[alike]
    a, c = np.triu_indices(len(i), 1)
    a, b, c, e = i[a], j[a], i[c], j[c]                             # a opposite b, c opposite e
    ways = np.stack([meet[a, c], meet[a, e], meet[b, c], meet[b, e], meet[c, a], meet[c, b], meet[e, a], meet[e, b]], 1)
    ok = np.isfinite(ways).all(axis=1) & (np.abs(ways) < reach).all(axis=1)
    a, b, c, e, ways = a[ok], b[ok], c[ok], e[ok], ways[ok]
    corners = np.stack([p[a] + d[a] * ways[:, :1], p[b] + d[b] * ways[:, 2:3], p[b] + d[b] * ways[:, 3:4],
                        p[a] + d[a] * ways[:, 1:2]], 1)             # a-c, b-c, b-e, a-e: around the quad
    tol = 0.02 * SEARCH_PX
    within = ((corners > -tol) & (corners < np.array([w, h]) + tol)).all(axis=(1, 2))
    x, y = corners[..., 0], corners[..., 1]
    xn, yn = np.roll(x, -1, 1), np.roll(y, -1, 1)
    area = 0.5 * np.abs((x * yn - y * xn).sum(1))
    turn = (np.roll(corners, -1, 1) - corners)
    cross = turn[..., 0] * np.roll(turn, -1, 1)[..., 1] - turn[..., 1] * np.roll(turn, -1, 1)[..., 0]
    convex = (np.abs(np.sign(cross).sum(1)) == 4)
    ok = within & convex & (area > 0.08 * w * h)
    if not ok.any():
        return None
    a, b, c, e, ways, corners, area = (v[ok] for v in (a, b, c, e, ways, corners, area))

    def seen(line, start, end):
        """On which share of the way from start to end, along a line, the colour changes across it."""
        i0, i1 = np.round(start).astype(int) + reach, np.round(end).astype(int) + reach
        return np.abs(total[line, i1] - total[line, i0]) / np.maximum(np.abs(i1 - i0), 1)

    sides = ((a, ways[:, 0], ways[:, 1]), (b, ways[:, 2], ways[:, 3]), (c, ways[:, 4], ways[:, 5]), (e, ways[:, 6], ways[:, 7]))
    support = np.stack([seen(line, s, t) for line, s, t in sides], 1)
    ends = [(seen(line, s, s + CORNER * (t - s)) > 0.5, seen(line, t, t - CORNER * (t - s)) > 0.5) for line, s, t in sides]
    # corners: a-c, a-e, b-c, b-e
    square = np.sum([ends[0][0] & ends[2][0], ends[0][1] & ends[3][0], ends[1][0] & ends[2][1], ends[1][1] & ends[3][1]], axis=0)
    score = support.min(1) * support.mean(1) * (area / (w * h)) ** 0.25 * (square >= 3)
    best = int(np.argmax(score))
    return (float(score[best]), corners[best]) if support[best].min() > SUPPORT and square[best] >= 3 else None


def _look_up(image: np.ndarray, at: np.ndarray, outside: Optional[float] = None) -> np.ndarray:
    """The picture's values at the points at (..., 2) px; beyond its edge its last pixels, or outside."""
    at = np.asarray(at, np.float32)
    edge = cv2.BORDER_REPLICATE if outside is None else cv2.BORDER_CONSTANT
    values = cv2.remap(image, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=edge, borderValue=outside or 0)
    return values.reshape(at.shape[:-1] + image.shape[2:])


def _on_edges(picture: np.ndarray, quad: np.ndarray) -> Optional[np.ndarray]:
    """The quad with each side moved onto the paper's edge near it. The colours of the paper and of the floor
    are taken from farther away on either side.

        for each side of the quad:
            look at 200 cuts across it, from the paper to the floor
            in each cut find the place with paper just inside of it and floor just outside
            the straight line through these places is the side; seen in too few cuts: it stays where it was
        two sides or more not seen: these are lines drawn on the board, not its edges
        the corners are where the new sides cross
    """
    size = max(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1))
    reach, inner, outer = (share * size for share in (EDGE_REACH, EDGE_PAPER, EDGE_FLOOR))
    soft = cv2.GaussianBlur(picture, (0, 0), 0.7).astype(np.float32)
    offs = np.arange(-reach - outer, reach + outer + 0.5, 0.5)
    near = np.flatnonzero(np.abs(offs) <= reach)
    pen = np.ones((1, 2 * round(EDGE_LINE * size / 2 / 0.5) + 1), np.uint8)
    lines, unseen = [], 0
    for q in range(4):
        a, b = quad[q], quad[(q + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        out = out if out @ (a - quad.mean(axis=0)) > 0 else -out
        base = a + (b - a) * np.linspace(0.04, 0.96, 200)[:, None]
        strip = _look_up(soft, base[:, None] + out * offs[None, :, None])
        strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, pen)
        paper, floor = (np.median(strip[:, part], axis=1)[:, None] for part in (offs < -reach, offs > reach))
        contrast = np.linalg.norm(paper - floor, axis=2)
        from_paper, from_floor = (np.linalg.norm(strip - c, axis=2) for c in (paper, floor))
        plain = np.minimum(from_paper, from_floor) < 0.5 * contrast
        as_floor = np.where(plain, from_paper / np.maximum(from_paper + from_floor, 1e-6) - 0.5, 0)
        # where the strip just inside is paper and the one just outside is floor
        total = np.c_[np.zeros(len(base)), np.cumsum(as_floor, axis=1)]
        inside, outside = near - round(inner / 0.5), near + round(outer / 0.5)
        fit = ((total[:, inside] - total[:, near]) / inner + (total[:, outside] - total[:, near]) / outer)
        best = fit.argmax(axis=1)
        seen = (contrast[:, 0] > EDGE) & (best > 0) & (best < len(near) - 1)
        if seen.mean() < 0.6:                               # left where it is
            lines.append((a, d))
            unseen += 1
            continue
        edge = base[seen] + out * (offs[near][best[seen]] - 0.25)[:, None]
        vx, vy, x, y = cv2.fitLine(edge.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x, y], float), np.array([vx, vy], float)))
    if unseen > 1:
        return None                                         # the same colour on both sides: drawn lines, no edges
    moved = np.array([_cross(lines[q - 1], lines[q]) for q in range(4)])
    return moved if np.abs(moved - quad).max() < 2 * reach else quad


def _cross(m, n) -> np.ndarray:
    """Where two lines (point, direction) cross."""
    (p, u), (q, v) = m, n
    den = u[0] * v[1] - u[1] * v[0]
    return p + u * ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den


def _top_left_first(quad: np.ndarray) -> np.ndarray:
    """The corners clockwise in the picture, from the one that is top left when the board is upright."""
    d = quad - quad.mean(axis=0)
    quad = quad[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    top = [np.roll(quad, -k, axis=0) for k in range(4)]
    return max(top, key=lambda c: (c[1] - c[0] + c[2] - c[3])[0] / np.linalg.norm(c[1] - c[0] + c[2] - c[3]))


FOCAL, FOCAL_SPREAD = 0.77, 0.25    # a phone's focal length in long sides of its picture (a 24-28 mm lens: 0.69-0.81;
                                    # tools/phone_path.py: 0.8), and how much its logarithm may differ
SKEW_DEG = 0.5              # corners found 0.2-0.5 % off make a right angle this much wrong


def straighten(picture: np.ndarray, corners: np.ndarray, long_px: int = 1400) -> np.ndarray:
    """The board seen from straight above, not turned or mirrored, its longer side long_px long."""
    corners = np.asarray(corners, float).reshape(4, 2)
    ratio = _true_ratio(corners, picture.shape)
    w, h = (long_px, round(long_px / ratio)) if ratio >= 1 else (round(long_px * ratio), long_px)
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
    return cv2.warpPerspective(picture, cv2.getPerspectiveTransform(np.float32(corners), flat), (w, h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _true_ratio(corners: np.ndarray, shape: Tuple[int, ...]) -> float:
    """Width / height of the rectangle whose picture these corners are (Zhang and He's whiteboard method: the
    camera looks through the middle of the picture). A view from nearly above says little about the focal
    length, so the one that fits the right angle best is weighed against a phone's usual one."""
    h, w = shape[:2]
    tl, tr, br, bl = np.c_[(corners - [(w - 1) / 2, (h - 1) / 2]) / max(h, w), np.ones(4)]
    diagonal = np.cross(tl, br)
    across = (diagonal @ bl) / (np.cross(tr, br) @ bl) * tr - tl       # the directions of the board's sides,
    down = (diagonal @ tr) / (np.cross(bl, br) @ tr) * bl - tl         # as long as the sides, but for the lens
    focal = np.geomspace(FOCAL / 3, FOCAL * 4, 200)[:, None]
    a, b = (np.c_[v[:2] / focal, np.full(len(focal), v[2])] for v in (across, down))
    long_a, long_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    skew = np.degrees(np.arcsin((a * b).sum(axis=1) / (long_a * long_b)))
    cost = (skew / SKEW_DEG) ** 2 + (np.log(focal[:, 0] / FOCAL) / FOCAL_SPREAD) ** 2
    best = int(np.argmin(cost))
    return float(long_a[best] / long_b[best])


# ---- closed lines ---------------------------------------------------------------------------

def _even(line: np.ndarray, step: float) -> np.ndarray:
    """A closed line's points moved to even distances of about step."""
    p = np.vstack([line, line[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(12, round(s[-1] / step))
    at = np.arange(n) * s[-1] / n
    return np.stack([np.interp(at, s, p[:, k]) for k in (0, 1)], axis=1)


def _soft(line: np.ndarray, sigma: float) -> np.ndarray:
    """A closed line smoothed by a Gaussian of sigma points."""
    reach = int(3 * sigma) + 1
    g = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    wrapped = line[np.arange(-reach, len(line) + reach) % len(line)]
    return np.stack([np.convolve(wrapped[:, k], g / g.sum(), "valid") for k in (0, 1)], axis=1)


def _to_the_right(line: np.ndarray) -> np.ndarray:
    """Unit vectors to the right of a closed line's direction (y down)."""
    d = np.roll(line, -3, axis=0) - np.roll(line, 3, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.c_[-d[:, 1], d[:, 0]]


def _filled(line: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """What a closed line (px) encloses, as 0/1."""
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(line * 16).astype(np.int32)], 1, shift=4)
    return mask


def _halfway(inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """The closed line equally far from two closed areas' edges, one inside the other (0/1 masks), in px."""
    from_inner = cv2.distanceTransform(1 - inner, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    framed = cv2.copyMakeBorder(outer, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    from_outer = cv2.distanceTransform(framed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    near = ((inner > 0) | ((outer > 0) & (from_inner < from_outer))).astype(np.uint8)
    lines = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return max(lines, key=cv2.contourArea)[:, 0].astype(float)


# ---- the road's two lines -------------------------------------------------------------------

# In shares of the board's long side
PEN = 0.022                 # no line is drawn thicker (2.2 cm on a 100 cm board)
LONG = 0.13                 # a shorter piece of drawing is no line of the road: a dash, a letter, a sign
RADII = np.geomspace(0.1, 0.012, 16)        # half a road's width, from the widest road to the narrowest
STEP_ALONG, STEP_ACROSS = 0.003, 0.001      # the road is unrolled in steps this long
BORDER = 0.004              # the last strip at the board's edge may show the floor, as dark as a line
THING, THING_PENS = 0.012, 0.8              # half the thickness that no pen has drawn, on the board and in the pen's own
                            # thickness: the toy car is 3 cm wide, a scribbled corner 1.8, the thickest line 2.2

RING_PX = 500               # closed ways are looked for on a picture this long
WAYS = 5                    # ...and the first ones of every kind of line are looked at closely
SEEN = 0.2                  # least darkness of a line against the paper beside it (0-1): a thin or shiny one has
                            # 0.3-0.5, creases, stains and JPEG noise stay under 0.1
NOISE = 30.0                # brightness (0-255) added to the light side: noise on a dark road is no edge
KINDS = ("dark", "light", "edge")           # lines darker than the paper, lighter ones, or the edges of a solid road
CROSS = 0.3                 # what it costs to follow a line behind another one, against 1 for following no line at all
SLOPE = 1.0                 # ...and to come nearer to the middle by as much as the road goes on
SURE = 0.8                  # a road this good needs no other look at the picture (_Found.sure)
LEAST_SURE = 0.7
LONGEST_GAP = 1.6           # in road widths: a longer piece of line that is not seen may run anywhere


@dataclass
class _Found:
    """Two lines followed along a closed way (px)."""
    sure: float                 # both seen all along or hidden by a thing, and as far apart everywhere: up to 1
    kind: str                   # one of KINDS
    left: np.ndarray            # point by point opposite the right one
    right: np.ndarray
    gap: float                  # the longest piece of one of them that is not seen
    ink: np.ndarray             # how much each pixel stands out as a line of this kind (0-1)
    things: np.ndarray          # what lies on the board (0/1)
    pen: float                  # how thick the lines look


def _disc(radius: float) -> np.ndarray:
    """A round window for cv2's morphology, this many px from its middle to its edge."""
    size = 2 * max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _paper(flat: np.ndarray) -> np.ndarray:
    """The paper's colour at every pixel, in the light that falls there: ink covers less than half of any 16 cm."""
    k, b = 160 / max(flat.shape[:2]), 12
    small = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(cv2.copyMakeBorder(small, b, b, b, b, cv2.BORDER_REFLECT), 2 * b + 1)[b:-b, b:-b]
    return cv2.resize(small, flat.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(np.float32)


def _ink(flat: np.ndarray, kind: str) -> np.ndarray:
    """How much (0-1) each pixel is darker, or lighter, than what is on both its sides (a line), or how much the
    colour changes there (an edge)."""
    size = max(flat.shape)
    soft = cv2.GaussianBlur(flat, (0, 0), 1.0)
    if kind == "edge":
        low, high = cv2.erode(soft, _disc(0.0025 * size)), cv2.dilate(soft, _disc(0.0025 * size))
    elif kind == "dark":
        low, high = soft, cv2.morphologyEx(soft, cv2.MORPH_CLOSE, _disc(PEN / 2 * size))
    else:
        low, high = cv2.morphologyEx(soft, cv2.MORPH_OPEN, _disc(PEN / 2 * size)), soft
    return _without_border(((high.astype(np.float32) - low) / (high.astype(np.float32) + NOISE)).max(axis=2))


def _without_border(marks: np.ndarray) -> np.ndarray:
    """The marks with a thin strip along the picture's edges cleared (BORDER)."""
    b = round(BORDER * max(marks.shape))
    marks[:b], marks[-b:], marks[:, :b], marks[:, -b:] = 0, 0, 0, 0
    return marks


def _things(flat: np.ndarray, paper: np.ndarray, pen: float) -> np.ndarray:
    """What lies on the board (0/1): not paper, and thicker than a line. Nothing on a board that is not plain."""
    size = max(flat.shape)
    other = _without_border(((np.abs(flat - paper) / (paper + 8)).max(axis=2) > SEEN).astype(np.uint8))
    other = cv2.morphologyEx(other, cv2.MORPH_CLOSE, _disc(0.003 * size))
    core = cv2.morphologyEx(other, cv2.MORPH_OPEN, _disc(max(THING * size, THING_PENS * pen)))
    return cv2.dilate(core, _disc(0.006 * size)) * (core.mean() < 0.1)


def _lines_and_things(flat: np.ndarray, kind: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The ink of the lines, its long pieces (0/1), the things that hide some of it (0/1), and the pen's thickness."""
    size = max(flat.shape)
    ink = _ink(flat, kind)
    pen = _thickness(_long_parts(ink > SEEN, LONG * size))
    things = _things(flat, _paper(flat), pen)
    ink *= things == 0
    return ink, _long_parts(ink > SEEN, LONG * size), things, pen


def _long_parts(marks: np.ndarray, least: float) -> np.ndarray:
    """The connected parts of marks (0/1) that are at least this long (px), across or down."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    keep = stats[:, 2:4].max(axis=1) >= least
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _thickness(marks: np.ndarray) -> float:
    """How thick the marks (0/1) are, as drawn by one pen (px): their area over half the length of their outlines."""
    edges = cv2.findContours(marks, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
    return 2 * np.count_nonzero(marks) / max(1.0, sum(cv2.arcLength(e, True) for e in edges))


def _best_road(flat: np.ndarray) -> Optional[_Found]:
    """The closed way with the surest lines, None when there is no closed way at all.

        for dark lines, then light ones, then the edges of a road with another colour:
            for the first few closed ways between these lines:
                follow the lines on both sides of the way; keep the surest road so far
                a road that is sure enough: follow its lines once more, from the middle between them
    """
    best = None
    for kind in KINDS:
        ink, walls, things, pen = _lines_and_things(flat, kind)
        for middle, half in itertools.islice(_closed_ways(walls, flat), WAYS):
            found = _both_lines(kind, ink, things, middle, half, pen)
            if best is None or found.sure > best.sure:
                best = found
            if best.sure > SURE:                            # once more, from the middle between them: a truer one
                middle = _even(_soft((best.left + best.right) / 2, 5), STEP_ALONG * max(flat.shape))
                return _both_lines(kind, ink, things, middle, _half_width(best.left, best.right), pen)
    return best


def _half_width(left: np.ndarray, right: np.ndarray) -> float:
    """Half the usual distance between two lines whose points lie opposite each other."""
    return float(np.median(np.linalg.norm(right - left, axis=1))) / 2


# ---- the closed ways between lines -----------------------------------------------------------

def _closed_ways(walls: np.ndarray, flat: np.ndarray) -> Iterator[Tuple[np.ndarray, float]]:
    """The closed ways between the walls, as (middle line, half the width) in px. First the ring-shaped parts of
    what is farther than some radius from every wall, the largest radius first: a gap in a line narrower than twice
    the radius lets nothing through. Then the ways cut by marks drawn across them."""
    k = RING_PX / max(walls.shape)
    small = (cv2.resize(walls * 255, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 40).astype(np.uint8)
    framed = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    room = cv2.distanceTransform(1 - framed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    colour = _lab(cv2.resize(flat, small.shape[::-1], interpolation=cv2.INTER_AREA))
    found = []
    for part in itertools.chain(_parts(room), _joined(room, colour)):
        middle = _ring_middle(part)
        if middle is not None and all(_apart(middle, other) > 0.01 * RING_PX for other in found):
            found.append(middle)
            x, y = np.round(middle).astype(int).T
            yield (middle + 0.5) / k - 0.5, float(np.median(room[y, x])) / k


def _parts(room: np.ndarray) -> Iterator[np.ndarray]:
    """The large connected parts of what is farther than a radius from every wall, for each radius in turn (RADII)."""
    for radius in RADII * RING_PX:
        _, labels, stats, _ = cv2.connectedComponentsWithStats((room > radius).astype(np.uint8), connectivity=4)
        for i in np.argsort(-stats[1:, 4])[:6] + 1:
            if stats[i, 2:4].max() > 0.25 * RING_PX:
                yield (labels == i).astype(np.uint8)


def _ring_middle(part: np.ndarray) -> Optional[np.ndarray]:
    """The line halfway between the two edges of a ring-shaped part, None for another shape."""
    edges, tree = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hole = max((e for e, t in zip(edges, tree[0]) if t[3] >= 0), key=cv2.contourArea, default=None)
    if hole is None or cv2.contourArea(hole) < 0.01 * RING_PX ** 2:
        return None
    outer = max((e for e, t in zip(edges, tree[0]) if t[3] < 0), key=cv2.contourArea)
    inside, whole = (cv2.drawContours(np.zeros(part.shape, np.uint8), [e], -1, 1, -1) for e in (hole, outer))
    return _even(_soft(_even(_halfway(inside, whole), 1.0), 0.008 * RING_PX), STEP_ALONG * RING_PX)


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance of the closed line a from the closed line b (points close together)."""
    return float(np.linalg.norm(a[::5, None] - b[None, ::2], axis=2).min(axis=1).mean())


def _joined(room: np.ndarray, colour: np.ndarray) -> Iterator[np.ndarray]:
    """Closed ways cut by marks drawn across them (a start line, stripes): the strips of one width and one colour,
    joined where the end of one looks at the end of another."""
    ridge = room[(cv2.dilate(room, np.ones((3, 3), np.uint8)) - room < 0.5) & (room > RADII[-1] * RING_PX)]
    for _ in range(2):                                      # the two widths most of the strips have
        if not len(ridge):
            return
        off = np.abs(np.log(ridge[:, None] / (RADII * RING_PX)))
        half = float(RADII[np.argmax((off < 0.15).sum(axis=0))] * RING_PX)
        ridge = ridge[np.abs(np.log(ridge / half)) > 0.3]
        for core in (0.5, 0.15):                            # the thin one passes beside an arrow on the road
            yield from _strung(room, room > core * half, half, colour)


def _strung(room: np.ndarray, core: np.ndarray, half: float, colour: np.ndarray) -> Iterator[np.ndarray]:
    """The core's strips with their ends joined, the largest first."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
    strips, ends = np.zeros(room.shape, np.uint8), []
    for i in np.flatnonzero(stats[1:, 2:4].max(axis=1) > 2 * half) + 1:
        strip = labels == i
        if 0.6 * half < room[strip].max() < 1.6 * half:
            strips[strip] = 1
            ends += [(p, out, colour[strip].mean(axis=0)) for p, out in _ends(strip, half)]
    links = sorted((_detour(ends[i], ends[j]), i, j) for i, j in itertools.combinations(range(len(ends)), 2))
    used = set()
    for detour, i, j in links:
        if detour < 8 * half and not used & {i, j}:
            used |= {i, j}
            a, b = (tuple(int(round(v)) for v in ends[e][0]) for e in (i, j))
            cv2.line(strips, a, b, 1, max(1, round(half)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strips, connectivity=8)
    for i in np.argsort(-stats[1:, 4])[:3] + 1:
        yield (labels == i).astype(np.uint8)


def _detour(a, b) -> float:
    """How far it is from one strip's end to another's: the distance, and up to five times that when they do not
    look at each other, and never for strips of different colours."""
    (p, u, one), (q, v, other) = a, b
    if np.linalg.norm(one - other) > 20:
        return np.inf
    d = q - p
    return float(3 * np.linalg.norm(d) + (v - u) @ d)


def _ends(strip: np.ndarray, half: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The two ends of a strip, the parts of it with the most steps between them, and the directions they look in."""
    k = 5 / half
    small = cv2.resize(strip.astype(np.uint8) * 255, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 127
    cells = {(int(x), int(y)) for y, x in zip(*np.nonzero(small))}
    if len(cells) < 30:
        return []
    ends, start = [], next(iter(cells))
    for _ in range(3):                                      # the first start is any cell, the second one end
        steps = _steps(cells, start)
        at, far = np.array(list(steps), float), np.array(list(steps.values()))
        last, before = (at[(far.max() - far >= a) & (far.max() - far <= b)] for a, b in ((0, 4), (6, 11)))
        if len(before):
            out = last.mean(axis=0) - before.mean(axis=0)
            ends.append(((last.mean(axis=0) + 0.5) / k - 0.5, out / max(np.linalg.norm(out), 1e-9)))
        start = list(steps)[-1]
    return ends[1:]


def _steps(cells: set, start: Tuple[int, int]) -> dict:
    """How many steps away from start each cell is, the nearest first; every second step may be a diagonal one."""
    far, front = {start: 0}, [start]
    straight = ((1, 0), (-1, 0), (0, 1), (0, -1))
    every = straight + ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for x, y in front:                                      # grows on the way
        n = far[(x, y)] + 1
        for dx, dy in every if n % 2 else straight:
            cell = (x + dx, y + dy)
            if cell in cells and cell not in far:
                far[cell] = n
                front.append(cell)
    return far


# ---- following the lines ---------------------------------------------------------------------

def _both_lines(kind: str, ink: np.ndarray, things: np.ndarray, middle: np.ndarray, half: float, pen: float) -> _Found:
    """The road's two lines along a closed way (middle, about half px wide on each side), and how sure they are.

        follow the line on the left and the one on the right
        sure = the share of the way on which each is seen, or hidden by a thing (the worse of the two),
               less when the distance between them changes along the way
        where a line is not seen it goes on in a curve
    """
    (l, l_seen, l_hid), (r, r_seen, r_hid) = (_follow(ink, things, middle, side, half, pen) for side in (-1, 1))
    out, both = _to_the_right(middle), l_seen & r_seen
    low, mid, high = np.percentile((l + r)[both], (10, 50, 90)) if both.any() else (0, 1, 9)
    sure = min((l_seen | l_hid).mean(), (r_seen | r_hid).mean()) - 0.3 * (high - low) / mid
    left, right = (_past_gaps(middle + out * off[:, None], seen, 0.3 * half) for off, seen in ((-l, l_seen), (r, r_seen)))
    gap = max(_longest_gap(l_seen), _longest_gap(r_seen)) * STEP_ALONG * max(ink.shape)
    return _Found(float(sure), kind, left, right, gap, ink, things, pen)


def _follow(ink: np.ndarray, things: np.ndarray, middle: np.ndarray, side: int, half: float, pen: float):
    """The line to one side (-1 left, 1 right) of the road's middle line: how far from it the line runs at every
    point (px), where it is seen, and where a thing hides it.

        unroll the picture along the way: one row per point, one column per distance from the middle
        rows with a mark across the road (a start line) say nothing about the line
        the line = the cheapest closed path down the rows: ink is cheap, crossing another line or moving aside costs
        its exact place = the middle of the ink around that path
        not seen = no ink there, or next to such a place; hidden = under a mark or a thing
    """
    step = STEP_ACROSS * max(ink.shape)
    out = _to_the_right(middle)[:, None] * side
    offs = np.arange(0.35 * half, 2.3 * half, step)         # the dashes are nearer to the middle
    ink = _look_up(ink, middle[:, None] + out * offs[None, :, None], outside=0)
    ink = np.clip(ink / max(0.6 * np.percentile(ink.max(axis=1), 60), SEEN / 2), 0, 1)
    # a mark across the road (a start line, stripes) runs into the line and hides it
    marked = _wider(ink[:, offs < 0.7 * half].mean(axis=1) > 0.5, 2)
    ink[marked] = 0
    k = max(1, round(pen / step))
    crossed = np.c_[np.zeros((len(ink), k)), np.cumsum(ink, axis=1)[:, :-k]] * step / pen
    path = _cheapest(1 - ink + CROSS * crossed, SLOPE * STEP_ACROSS / STEP_ALONG)
    # the middle of the ink around the path
    near = path[:, None] + np.arange(-k, k + 1)
    there = np.take_along_axis(np.pad(ink, ((0, 0), (k, k))), near + k, axis=1)
    seen = there.max(axis=1) > 0.5
    where = np.where(seen, (there * near).sum(axis=1) / np.maximum(there.sum(axis=1), 1e-6), path)
    off = offs[0] + where * step
    hidden = marked | (_look_up(things, middle + out[:, 0] * off[:, None]) > 0)
    return off, ~_wider(~seen | hidden, 2), hidden          # the last points before a gap are half hidden themselves


def _wider(some: np.ndarray, by: int) -> np.ndarray:
    """These points of a closed line, and as many as by before and after each."""
    return np.any([np.roll(some, k) for k in range(-by, by + 1)], axis=0)


def _cheapest(cost: np.ndarray, slope: float, reach: int = 6) -> np.ndarray:
    """The closed path through the rows of cost (one column each, at most reach columns aside from row to row,
    slope for each column aside) that costs least.

        for each row, for each column: the cheapest way to get there from the row before (total, came)
        go back from the cheapest column of the last row
        the rows are taken once around and a quarter more at both ends, so that the path closes
    """
    n, m = cost.shape
    rows = np.arange(-(n // 4), n + n // 4) % n             # a quarter more at both ends closes the path
    aside = slope * np.abs(np.arange(-reach, reach + 1))
    window = np.arange(m)[:, None] + np.arange(2 * reach + 1)
    total = cost[rows[0]]
    came = np.zeros((len(rows), m), np.int32)
    for i in range(1, len(rows)):
        options = np.pad(total, reach, constant_values=np.inf)[window] + aside
        pick = options.argmin(axis=1)
        came[i] = pick - reach
        total = options[np.arange(m), pick] + cost[rows[i]]
    path = np.empty(len(rows), int)
    path[-1] = total.argmin()
    for i in range(len(rows) - 1, 0, -1):
        path[i - 1] = path[i] + came[i, path[i]]
    return path[n // 4:n // 4 + n]


def _past_gaps(line: np.ndarray, seen: np.ndarray, reach: float) -> np.ndarray:
    """The closed line where it is not seen (a car stands on it, the pen was dry): a curve that leaves one end of the
    gap and arrives at the other as the line runs there, on its last reach px, bent most where the two ways meet."""
    n, line = len(line), line.copy()
    if seen.all() or not seen.any():
        return line

    def way(end: int, step: int) -> np.ndarray:
        """The direction from a gap's end back along the line, over its last reach px, turned round: into the gap."""
        back = line[(end + step * np.arange(n // 4)) % n] - line[end]
        far = np.linalg.norm(back, axis=1)
        k = int(np.argmax(far >= reach)) or n // 4 - 1
        return -back[k] / max(far[k], 1e-9)

    for a in np.flatnonzero(seen & ~np.roll(seen, -1)):     # the last seen point before each gap
        gap = 1 + int(np.argmax(np.roll(seen, -a - 1)))
        b = (a + gap) % n
        p, q, u, v = line[a], line[b], way(a, -1), way(b, 1)        # both ways lead into the gap
        chord = np.linalg.norm(q - p)
        meet = np.linalg.lstsq(np.c_[u, -v], q - p, rcond=None)[0]  # p + meet[0] * u = q + meet[1] * v
        ahead = 0.75 * meet if 0.1 * chord < meet.min() and meet.max() < 1.5 * chord else np.full(2, chord / 3)
        t = np.arange(1, gap)[:, None] / gap
        line[np.arange(a + 1, a + gap) % n] = ((1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * (p + ahead[0] * u)
                                               + 3 * (1 - t) * t ** 2 * (q + ahead[1] * v) + t ** 3 * q)
    return line


def _longest_gap(seen: np.ndarray) -> int:
    """The most points in a row, round the closed line, that are not seen."""
    if seen.all() or not seen.any():
        return 0 if seen.all() else len(seen)
    known = np.flatnonzero(seen)
    return int(np.diff(np.r_[known, known[0] + len(seen)]).max()) - 1


# ---- the road --------------------------------------------------------------------------------

AGAIN = "Drag the corners onto the board, or take the picture again from straight above."
NO_CLOSED_ROAD = f"No closed road found: one of its lines has a gap. {AGAIN}"
NO_ROAD = f"No road found: a road needs two closed lines, or a colour of its own. {AGAIN}"


@dataclass(frozen=True)
class Road:
    """The road on a board, in shares of the board (0-1 across, 0-1 down): another size in cm needs no new look at the
    picture. All its lines run in the driving direction."""
    left: np.ndarray            # closed (N, 2): the middles of the lines drawn to the left and to the right of the
    right: np.ndarray           # road, or the edges of a road without lines
    middle: np.ndarray          # closed, about halfway between them
    dashes: List[np.ndarray]    # the centre line's, 3-5 points each; empty when it has none
    line: float                 # how thick the lines are, against the side of a square as large as the board (0: none)
    kind: str                   # how the lines were seen, one of KINDS
    solid: bool                 # the road has another colour than the paper beside it
    paper_bgr: Tuple[int, int, int]
    aspect: float               # the board's width / height


def find_road(flat: np.ndarray) -> Road:
    """The road on a straightened board, driven so that its tightest turns go to the right: the car turns right in a
    circle of 11 cm radius, left only in 15.5 (core/car_specs.py).

        the surest closed way with two lines (_best_road); not sure, or a long piece missing: say why
        the two lines without pen strokes that ran past a corner, and how thick they are
        the paper's colour, and whether the road has another one
        the dashes of the centre line
        all of it in shares of the board, driven so that the tightest turns go to the right
    """
    size = max(flat.shape[:2])
    found = _best_road(flat)
    if found is None or found.sure < LEAST_SURE:
        raise PhotoError(NO_CLOSED_ROAD if _much_drawn(flat) else NO_ROAD)
    half = _half_width(found.left, found.right)
    if found.gap > LONGEST_GAP * 2 * half:
        raise PhotoError(NO_CLOSED_ROAD)
    middle = _even((found.left + found.right) / 2, STEP_ALONG * size)
    left, right = (_without_spurs(_even(line, STEP_ALONG * size), 0.7 * half) for line in (found.left, found.right))
    if found.kind == "edge":
        left, right, line = _onto_drawn_lines(flat, left, right)
    else:
        line = _line_px(found.ink, left, right)
    paper, solid = _paper_colour(flat, left, right, half)
    marks = [_ink(flat, kind) for kind in ("light", "dark")] if found.kind == "edge" else [found.ink]
    dashes = max((_find_dashes(ink, found.things, middle, half, line) for ink in marks), key=len)
    share = lambda px: np.clip((px + 0.5) / flat.shape[1::-1], 0, 1)
    left, right, middle = (share(_even(_soft(line_, 1), 0.007 * size)) for line_ in (left, right, middle))
    road = Road(left, right, middle, [share(dash) for dash in dashes], line / math.sqrt(flat.shape[0] * flat.shape[1]),
                found.kind, solid, paper, flat.shape[1] / flat.shape[0])
    return road if _tightest_to_the_right(middle * flat.shape[1::-1], half) else turned_around(road)


def turned_around(road: Road) -> Road:
    """The same road driven the other way."""
    return replace(road, left=road.right[::-1], right=road.left[::-1], middle=road.middle[::-1],
                   dashes=[dash[::-1] for dash in reversed(road.dashes)])


def _much_drawn(flat: np.ndarray) -> bool:
    """Whether the lines on the board are longer together than its long side."""
    lines = _lines_and_things(flat, "edge")[1]
    return np.count_nonzero(lines) / max(_thickness(lines), 1) > 2 * max(flat.shape)       # a line has two edges


def _tightest_to_the_right(middle: np.ndarray, half: float) -> bool:
    """Whether the sharp turns go to the right rather than to the left; the fourth power leaves out the wide ones."""
    p = _even(middle, half / 6)
    d = np.roll(p, -1, axis=0) - p
    heading = np.arctan2(d[:, 1], d[:, 0])
    turn = (np.roll(heading, -1) - heading + math.pi) % (2 * math.pi) - math.pi        # y points down: + is right
    turn = _soft(np.c_[turn, turn], 4)[:, 0]
    return float((np.sign(turn) * turn ** 4).sum()) > 0


def _without_spurs(line: np.ndarray, reach: float) -> np.ndarray:
    """The closed line (even steps) without the places where it goes out and back within reach px: a pen stroke that
    ran past its corner."""
    n = len(line)
    step = np.linalg.norm(line - np.roll(line, 1, axis=0), axis=1).mean()
    ahead = np.arange(4, max(5, int(reach / step)) + 1)
    far = np.linalg.norm(line[(np.arange(n)[:, None] + ahead) % n] - line[:, None], axis=2)
    back = far < 0.35 * ahead * step
    keep, i = np.ones(n, bool), 0
    while i < n:
        if back[i].any():
            j = i + int(ahead[np.flatnonzero(back[i])[-1]])
            keep[np.arange(i + 1, j) % n] = False
            i = j
        else:
            i += 1
    return _even(line[keep], step)


def _across(image: np.ndarray, line: np.ndarray, first: float, last: float) -> np.ndarray:
    """The picture on short cuts across a closed line, from first to last px to its right, every half pixel."""
    offs = np.arange(first, last + 0.25, 0.5)
    return _look_up(image, line[:, None] + _to_the_right(line)[:, None] * offs[None, :, None], outside=0)


def _line_px(ink: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """How thick the lines are (px), between the places where they are half as dark as in the middle."""
    reach = PEN * max(ink.shape)
    cut = np.vstack([_across(ink, line, -reach, reach) for line in (left, right)])
    cut = cut[cut.max(axis=1) > SEEN]
    return float(np.median(0.5 * (cut > 0.5 * cut.max(axis=1, keepdims=True)).sum(axis=1))) if len(cut) else 0.0


def _onto_drawn_lines(flat: np.ndarray, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """The edges of a solid road moved onto the middle of the lines drawn along them, if there are any, and how thick
    those are (px). In turns a curb may hide a line's outer side: its usual place and thickness count everywhere."""
    size = max(flat.shape)
    for kind in ("light", "dark"):
        ink = _ink(flat, kind)
        cut = np.vstack([_across(ink, line, 0, PEN * size) for line in (left[::-1], right)])     # outward
        on = cut > 0.5 * np.maximum(cut.max(axis=1, keepdims=True), 2 * SEEN)
        first = on.argmax(axis=1)
        last = np.argmin(on | (np.arange(cut.shape[1]) < first[:, None]), axis=1)
        drawn = on.any(axis=1) & (first < 0.01 * size) & (last > first)
        if drawn.mean() > 0.4:
            aside, thick = np.median(0.25 * (first + last)[drawn]), np.median(0.5 * (last - first)[drawn])
            return left - _to_the_right(left) * aside, right + _to_the_right(right) * aside, float(thick)
    return left, right, 0.0


def _paper_colour(flat: np.ndarray, left: np.ndarray, right: np.ndarray, half: float) -> Tuple[Tuple[int, int, int], bool]:
    """The colour of the paper off the road, and whether the road has another one: across its lines, not over the
    whole board, where the light changes too."""
    road = cv2.dilate(_filled(left, flat.shape[:2]) ^ _filled(right, flat.shape[:2]), _disc(0.2 * half))
    paper = np.median(flat[road == 0] if (road == 0).any() else flat.reshape(-1, 3), axis=0)
    lab = _lab(cv2.GaussianBlur(flat, (0, 0), 2.0))
    on, off = (np.vstack([_look_up(lab, line + _to_the_right(line) * side * 0.35 * half) for line, side in sides])
               for sides in (((left, 1), (right, -1)), ((left, -1), (right, 1))))
    return tuple(int(round(c)) for c in paper), bool(np.linalg.norm(np.median(on - off, axis=0)) > 10)


# ---- the dashes ------------------------------------------------------------------------------

def _find_dashes(ink: np.ndarray, things: np.ndarray, middle: np.ndarray, half: float, line: float) -> List[np.ndarray]:
    """The dashes of the centre line (px), in the driving direction, each as a line of a few points; none when they
    do not go all along the road. Where a thing hides some, as many are put in as fit there.

        the ink in the middle part of the road, piece by piece:
            where along the road it begins and ends, how thick it is and how far from the middle it lies
            as long, as thin and as near to the middle as a dash: a curve through it is a dash
        fewer than four, or not all along the road: it has no centre line
        put in those that a thing hides (_behind_things)
    """
    n, step = len(middle), STEP_ALONG * max(ink.shape)
    way = np.ones(ink.shape, np.uint8)
    x, y = np.clip(np.round(middle).astype(int), 0, np.array(ink.shape[::-1]) - 1).T
    way[y, x] = 0
    far, nearest = cv2.distanceTransformWithLabels(way, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    place = np.zeros(nearest.max() + 1, int)
    place[nearest[y, x]] = np.arange(n)                     # of a label: which point of the middle line it is
    _, labels = cv2.connectedComponents(((ink > SEEN) & (far < 0.45 * half)).astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(labels)
    at, mark = np.c_[xs, ys].astype(float), labels[ys, xs]
    i = place[nearest[ys, xs]]
    aside = ((at - middle[i]) * _to_the_right(middle)[i]).sum(axis=1)
    order = np.argsort(mark, kind="stable")
    found = []                                              # (first and last place along the road, points)
    for of in np.split(order, np.flatnonzero(np.diff(mark[order])) + 1) if len(order) else []:
        along = (i[of] - i[of[0]] + n // 2) % n - n // 2
        first, last = int(along.min()), int(along.max())
        length = (last - first + 1) * step
        thick = len(of) / length
        if (0.1 * half < length < 2.5 * half and np.ptp(aside[of]) < 0.5 * length + 2 * line
                and thick < max(2 * line, 0.35 * half) and abs(np.median(aside[of])) < 0.35 * half):
            t = 2 * (along - first) / max(last - first, 1) - 1
            end = 1 - min(0.8, thick / length)              # drawn with a round pen, a line is longer than its points
            fit = np.polyfit(t, at[of], min(2, (last - first) // 2))
            points = np.stack([np.polyval(fit[:, k], np.linspace(-end, end, 4)) for k in (0, 1)], axis=1)
            found.append(((i[of[0]] + first) % n, last - first, points))
    found.sort(key=lambda dash: dash[0])
    near = np.zeros(n, bool)
    for first, length, _ in found:
        near[np.arange(first - int(2 * half / step), first + length + int(2 * half / step)) % n] = True
    if len(found) < 4 or near.mean() < 0.6:
        return []
    return [points for _, _, points in _behind_things(found, things, middle)]


def _behind_things(dashes, things: np.ndarray, middle: np.ndarray):
    """The dashes and those that a thing on the road hides, at the usual distance from each other."""
    n = len(middle)
    starts, lengths = (np.array([dash[k] for dash in dashes]) for k in (0, 1))
    step = float(np.median(np.diff(np.r_[starts, starts[0] + n])))
    length = max(3, int(np.median(lengths)))
    hidden = _look_up(things, middle) > 0
    out = []
    for dash, after in zip(dashes, np.r_[starts[1:], starts[0] + n]):
        out.append(dash)
        gap = np.arange(dash[0] + dash[1], after)
        missing = round((after - dash[0]) / step) - 1
        if missing > 0 and hidden[gap % n].any():
            for start in dash[0] + (after - dash[0]) * np.arange(1, missing + 1) / (missing + 1):
                if hidden[int(start + length / 2) % n]:
                    at = np.round(start + np.linspace(0, length, 4)).astype(int) % n
                    out.append((int(start) % n, length, middle[at]))
    return out


# ---- the track -------------------------------------------------------------------------------

BOARDS_CM = ((100, 70), (160, 60))          # the boards of this project
ALIKE = 0.08                # a board has their shape when its sides' ratio is this near
ROAD_CM = (7.0, 12.0, 20.0)                 # the narrowest road, the usual one and the widest
CONTROL_CM = 3.5            # between the centre line's control points
LINE_CM = 0.45              # the lines of the four real boards (sim/tracks/real_*.json). Four photos of them gave 0.32-0.50:
                            # a thin line is blurred away. No line is drawn thinner, or the simulated camera loses it:
                            # with the photo's own lines the driver saw no road in 60-68 % of the frames (2026-12-27)
STRAIGHT_DEG = 12.0         # a straight's direction changes no more than this: a hand draws no straighter


def guess_size(road: Road) -> Tuple[int, int]:
    """The board's likely size in whole cm (width, height): one of BOARDS_CM if it has their shape and its road
    would not be too narrow or too wide, else the size that makes the road 12 cm wide."""
    across, down = (100.0, 100.0 / road.aspect) if road.aspect >= 1 else (100.0 * road.aspect, 100.0)
    width = float(np.median(_centre(road, (across, down))[1]))
    for long, short in BOARDS_CM:
        shape = max(road.aspect, 1 / road.aspect) / (long / short)
        if abs(shape - 1) <= ALIKE and ROAD_CM[0] <= width * long / 100 <= ROAD_CM[2]:
            return (long, short) if road.aspect >= 1 else (short, long)
    k = ROAD_CM[1] / width
    return max(1, round(across * k)), max(1, round(down * k))


def to_track(road: Road, sheet_cm: Tuple[float, float], name: str) -> Track:
    """The road as a track on a board of this size (width, height in cm). The centre line is equally far from both
    lines, which another ratio of the sides moves too.

        the centre line and the road's width at each of its points (_centre), as control points every CONTROL_CM
        where the road would stick out of the board: a little narrower there, and try again
        the drawn lines and dashes go along as they are; the start is in the middle of the longest straight
    """
    sheet = np.array(sheet_cm, float)
    centre, widths = _centre(road, sheet)
    ctrl = _even(centre, CONTROL_CM)
    near = np.linalg.norm(ctrl[:, None] - centre[None], axis=2).argmin(axis=1)
    ctrl_widths = widths[near]
    line_cm = min(max(LINE_CM, min(1.5, road.line * math.sqrt(sheet[0] * sheet[1]))), 0.5 * float(ctrl_widths.min()))
    style = "pink_paper" if _is_pink(road.paper_bgr) else "white_paper"
    for _ in range(5):                                      # half a road beside the centre line is still on the board
        track = Track.from_control_points(name, ctrl, ctrl_widths, style, tuple(sheet), "stone_tiles", line_cm)
        off = track.widths / 2 - np.minimum(track.points, sheet - track.points).min(axis=1)
        if off.max() <= 0:
            break
        for p, over in zip(track.points[off > 0], off[off > 0]):
            i = np.argsort(np.linalg.norm(ctrl - p, axis=1))[:2]
            ctrl_widths[i] -= 2 * over + 0.02
    track = replace(track, surface="mat", left_line=road.left * sheet, right_line=road.right * sheet,
                    dashes=[dash * sheet for dash in road.dashes] or None)
    track.center_line = bool(road.dashes)
    track.start_cm = _longest_straight(track)
    return track


def _centre(road: Road, sheet_cm) -> Tuple[np.ndarray, np.ndarray]:
    """The closed line equally far from the road's two lines (cm), and the road's width at its points.

        draw each line alone, and work out how far every place is from it
        start on the road's middle line, and 25 times:
            move each point aside by a part of what is missing to equal distances; smooth the line
    """
    sheet = np.array(sheet_cm, float)
    k = 1200 / sheet.max()                                  # px per cm of the pictures the distances are read from
    shape = tuple(int(math.ceil(v * k)) + 1 for v in sheet[::-1])

    def distance(line: np.ndarray) -> np.ndarray:
        """How far (cm) every pixel is from a line."""
        others = np.ones(shape, np.uint8)
        cv2.polylines(others, [np.round(line * sheet * k * 16).astype(np.int32)], True, 0, 1, cv2.LINE_8, 4)
        return cv2.distanceTransform(others, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / k

    to_left, to_right = distance(road.left), distance(road.right)
    line = road.middle * sheet
    step = 0.1 * 2 * _half_width(line, line + _to_the_right(line) * _look_up(to_right, line * k)[:, None] * 2)
    for _ in range(25):                                     # from up to 2 cm off, each step leaves a third of it
        line = _even(_soft(_even(line, step), 1), step)
        off = (_look_up(to_right, line * k) - _look_up(to_left, line * k)) / 2
        line = line + _to_the_right(line) * (0.7 * off)[:, None]
    line = _even(_soft(line, 1), step)
    return line, _look_up(to_left, line * k) + _look_up(to_right, line * k)


def _longest_straight(track: Track) -> float:
    """The middle of the longest part along the centre line that hardly turns (cm).

        from every point on: how far does the heading stay within STRAIGHT_DEG?
    """
    p, n = track.points, len(track.points)
    d = np.roll(p, -1, axis=0) - p
    heading = np.unwrap(np.tile(np.arctan2(d[:, 1], d[:, 0]), 2))
    best = (0, 0)
    for i in range(n):
        ahead = heading[i:i + n]
        turned = np.maximum.accumulate(ahead) - np.minimum.accumulate(ahead) > math.radians(STRAIGHT_DEG)
        best = max(best, (int(np.argmax(turned)) if turned.any() else n, i))
    length, i = best
    return float(track.s[(i + length // 2) % n])


def _is_pink(bgr: Tuple[int, int, int]) -> bool:
    """Whether a paper's colour is the pink of the real mats."""
    b, g, r = bgr
    return r - g > 0.12 * r and b - g > -0.08 * r


# ---- the floor -------------------------------------------------------------------------------

def floor_picture(flat: np.ndarray, road: Road, sheet_cm: Tuple[float, float], ppc: float = 8.0) -> np.ndarray:
    """The board as it lies on the simulator's floor, ppc pixels per cm: in even light, its paper and its ink as the
    real car's camera sees them, and without the things that stand on the road. The road's black lines are drawn over
    again, as dark and as thick as the real boards' are; what else is drawn stays as it is.

        divide the picture by the paper's own colour in the light of each place: 1 is paper, less is ink
        take away what lies on the road, and carry the lines on where it hid them
        dark lines on plain paper: from the paper's colour down to the ink's, and the road's lines once more
        a road of another colour: its own colours, in even light
        light lines on dark paper: the lines as bright as the white of the real white board
    """
    left, right, *dashes = (line * flat.shape[1::-1] - 0.5 for line in (road.left, road.right, *road.dashes))
    pen = max(1.0, road.line * math.sqrt(flat.shape[0] * flat.shape[1]))
    paper = _paper_beside(flat, road, left, right) if road.solid else _paper(flat)
    share = flat / np.maximum(paper, 4)                     # 1: the paper
    cuts = np.vstack([_across(share, line, -pen / 2, pen / 2) for line in (left, right)])
    ink = np.median(cuts.max(axis=1) if road.kind == "light" else cuts.min(axis=1), axis=0)     # the lines' usual colour
    if not road.solid:
        share = _cleared(flat, road.kind, share, ink, left, right, dashes, pen)
    paper_bgr = _on_our_floor(road.paper_bgr)
    if road.kind == "dark" and not road.solid:              # from the paper down to the darkest ink
        dark = min(0.6, float(np.percentile(cuts.min(axis=(1, 2)), DARK_END)))
        ink_bgr = np.array(draw.MAT_INK, float)
        out = ink_bgr + (share - dark) / (1 - dark) * (paper_bgr - ink_bgr)
        strokes = _strokes(flat.shape, left, right, dashes, max(pen, LINE_CM * flat.shape[1] / sheet_cm[0]))
        out = out * (1 - strokes) + ink_bgr * strokes
    elif road.solid:
        out = share * paper_bgr
    else:                                                   # white lines on dark paper: they are the white here
        out = share * road.paper_bgr * _brightness(draw.BOARD_WHITE) / max(1.0, _brightness(ink * road.paper_bgr))
    size = tuple(max(1, round(cm * ppc)) for cm in sheet_cm)
    return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), size,
                      interpolation=cv2.INTER_AREA if size[0] < flat.shape[1] else cv2.INTER_CUBIC)


DARK_END = 20               # percent of the lines' points: the pen's black, not its faint strokes


def _brightness(bgr) -> float:
    """How bright a colour (BGR) looks, 0-255."""
    return float(np.dot(bgr, (0.114, 0.587, 0.299)))


def _on_our_floor(paper: Tuple[int, int, int]) -> np.ndarray:
    """The paper's colour as the real car's camera sees it on the real floor: measured for white and for pink paper
    (sim/draw.py), another colour as bright as the white one."""
    if _is_pink(paper):
        return np.mean(draw.MAT_RANGE, axis=1)
    white = np.array(draw.BOARD_WHITE, float)
    if max(paper) - min(paper) < 0.15 * max(paper):
        return white
    return np.minimum(np.array(paper) * _brightness(white) / _brightness(paper), 255)


def _paper_beside(flat: np.ndarray, road: Road, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The paper's colour in the light of every place, from what has its hue beside a road of another colour."""
    k = 160 / max(flat.shape[:2])
    small = cv2.resize(flat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    way = _filled((left + 0.5) * k - 0.5, small.shape[:2]) ^ _filled((right + 0.5) * k - 0.5, small.shape[:2])
    hue = _lab(small)[:, :, 1:] - _lab(np.uint8([[road.paper_bgr]]))[0, 0, 1:]
    plain = ((np.linalg.norm(hue, axis=2) < 15) & (cv2.dilate(way, _disc(2)) == 0)).astype(np.float32)
    bright = small @ np.float32([0.114, 0.587, 0.299]) / _brightness(road.paper_bgr)
    known, light = (cv2.GaussianBlur(v.astype(np.float32), (0, 0), 16) for v in (plain, plain * bright))
    light = (light + 0.01) / (known + 0.01)
    return cv2.resize(light, flat.shape[1::-1], interpolation=cv2.INTER_CUBIC)[:, :, None] * np.float32(road.paper_bgr)


def _cleared(flat, kind, share, ink, left, right, dashes, pen) -> np.ndarray:
    """The board (as shares of the paper) without the things on its road: paper in their place, and the lines and the
    dashes they hid.

        the things that touch the road, with their shadow around them, are cut out
        in the hole: paper, and on it the lines and dashes, drawn with a pen as thick and as dark
    """
    size, things = max(flat.shape), _lines_and_things(flat, kind)[2]
    way = cv2.dilate(_filled(left, flat.shape[:2]) ^ _filled(right, flat.shape[:2]), _disc(pen))
    core = _parts_on(things, way)
    if not core.any():
        return share
    # with its shadow and its lamps' light: what is not paper near it
    other = (np.abs(share - 1).max(axis=2) > 0.07) & (cv2.dilate(core, _disc(0.03 * size)) > 0)
    hole = cv2.dilate(_parts_on((other | (core > 0)).astype(np.uint8), core), _disc(0.005 * size))
    hole = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)[:, :, None]
    return share * (1 - hole) + (1 + _strokes(flat.shape, left, right, dashes, pen) * (ink - 1)) * hole


def _strokes(shape, left: np.ndarray, right: np.ndarray, dashes, pen: float) -> np.ndarray:
    """How much ink (0-1) a pen this thick (px) leaves on each pixel when it draws the road's lines and dashes."""
    strokes = np.zeros(shape[:2], np.uint8)
    for line, closed in [(left, True), (right, True)] + [(dash, False) for dash in dashes]:
        cv2.polylines(strokes, [np.round(line * 16).astype(np.int32)], closed, 255, max(1, round(pen)), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(strokes.astype(np.float32) / 255, (0, 0), 1.0)[:, :, None]


def _parts_on(marks: np.ndarray, where: np.ndarray) -> np.ndarray:
    """The connected parts of marks (0/1) that touch where."""
    _, labels = cv2.connectedComponents(marks, connectivity=8)
    keep = np.zeros(labels.max() + 1, np.uint8)
    keep[np.unique(labels[(where > 0) & (marks > 0)])] = 1
    return keep[labels]
