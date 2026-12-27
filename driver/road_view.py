"""What the overlay draws of the road, on the lines the camera sees.

Only for the eye: nothing here changes a command. The driver steers by the road's center line and its width. A road
drawn from those two alone does not lie on its lines: the real boards were drawn by hand (one straight is 11.7 to
13.4 cm wide, with its dashes up to 1.3 cm off the middle, and the outer half of a U-turn is as wide as a whole road),
and the center line is a smooth curve that remembers the frames before.

So the view is straightened along the driver's idea of the road: there the borders are two long lines and the dashes
short pieces between them. The road is drawn through them, and where one of its lines is not seen it runs beside the
others. On four drives of 2026-12-25, against the boards' traced lines (sim/place.py says where the car was): of the
road drawn from the center line and the width 23 % lay more than 1.5 cm beside its line (median 0.54 cm), of this one
3 % (0.14 cm). The dots of the overlay stay the driver's own: where it steers to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.controls import FRAME_HEIGHT, FRAME_WIDTH
from driver.birdseye import BirdsEye
from driver.params import Params
from driver.simple.points import DASH, LEFT, RIGHT


@dataclass
class RoadView:
    """The road's three lines as the overlay draws them."""
    left: np.ndarray                 # (N, 2) the road's left border, pixels, near to far
    right: np.ndarray                # (N, 2) its right border, the same samples
    center: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))    # (N, 2) its dashes, or its middle

    @staticmethod
    def empty() -> "RoadView":
        """No road: three lines without a point."""
        return RoadView(np.zeros((0, 2)), np.zeros((0, 2)))


# --- the view, straightened along the road ---
STEP_CM = 0.5            # a row of it every so far along the road, a pixel of it so many of the bird's-eye view's across,
ACROSS_PX = 2
CHORD_CM = 1.5           # and the road runs at each point as from this far behind it to this far ahead of it
ASIDE = 1.6              # so many road widths to both sides
BACK_CM = 15.0           # a road that begins farther ahead is drawn back to the car over this much at most
BELOW_CM = 3.0           # it is drawn on this far below the view, past the bottom of the camera's picture (5 cm ahead of
                         # the lens; the view begins at 6.5): never behind the camera, where points would flip
BESIDE_CM = 3.0          # there a line is what differs from the middle brightness of so wide a piece around it, but not
EDGE_PX = 3.0            # this near the picture's edge, which is darker
AGAIN_CM = 1.5           # the driver's idea may cut a corner, and a line that runs across it is not seen as one. Where the
                         # road found is farther than this from it, it is looked for once more, along that one
JUMP_CM = (1.0, 5.0)     # of the driver's two ideas the one is drawn that has more line beside it, where the lines should
JUMP = 0.8               # be. One up to 1 cm beside the road of the frame before counts whole, 5 cm beside it so much less
# --- the pieces of ink in it ---
THICK_CM = 2.5           # ink wider than that across the road is no line along it (the lines are 0.6 to 1.5 cm wide)
DASHES = 0.45            # the dashes lie at most this many road widths from the driver's idea of the road. A piece longer
DASH_CM = 9.0            # than this (the dashes: 3 to 7 cm) is one of them only where it begins
BLUR_CM = 20.0           # this far ahead, where they blur into one another
GOES_ON = (0.5, 0.35)    # another piece is of the same line where it begins at most 0.5 cm aside from where the last one
GAP_CM = 8.0             # points to, and 0.35 cm more for each cm of the gap, up to this long a gap
LONG_CM = 7.0            # a border shows a piece at least this long, and no other ink so long runs between it and the
HALF = (0.2, 1.5)        # dashes: the next line behind it is another road's. It is so many road widths from the dashes,
APART = (0.7, 2.2)       # and the two borders so many from each other, else the one less seen is no border
LEARN = 0.3              # how fast the borders' usual distances from the dashes follow those seen
# --- the lines drawn ---
SEEN_CM = 1.5            # less of a line than this: it is not seen
SMOOTH_CM = (2.0, 2.0, 4.0)     # the left border, the right one and the dashes: each point's place is that of the line
                         # this far along the road to both sides of it, as a straight line. A hand-drawn line's waves
                         # stay, the pixels' steps go; one dash with the gap to the next does not say well where they go
ON_CM = 1.5              # the road is drawn up to where two of its lines are seen, and this much farther,
BREAK_COS = 0.5          # or to where it turns by more than 60 degrees (this is the cosine) within CHORD_CM: no road
                         # does, but the driver's idea of it may, at its far end
DOTS_CM = (0.5, 1.5)     # a dot of the driver's is drawn on the drawn center line where it lies at most this far beside
                         # it, and in its own place where it is farther than the second


class _Found(NamedTuple):
    """The road's lines, as they were found beside one way."""
    line: np.ndarray        # (N, 2) the way along which the view was straightened, pixels, near to far
    normal: np.ndarray      # (N, 2) to the right of it
    off: np.ndarray         # (3, N) how far to the right of it the left border, the right one and the dashes are; nan:
                            # not seen
    score: float            # how much of them is seen, and how near to where they should be


class RoadOnLines:
    """The road as it is drawn: see above."""

    def __init__(self, params: Params, birdseye: BirdsEye):
        """Works out once where the strip below the view (BELOW_CM) lies in the camera's picture: the view does not
        reach there, so the lines in it are looked for in the picture itself (_with_below)."""
        self.params, self.ppc = params, birdseye.px_per_cm
        self.h, self.below = birdseye.height_px, int(round(BELOW_CM * birdseye.px_per_cm))
        rows, cols = np.mgrid[self.h:self.h + self.below, 0:birdseye.width_px]
        at = birdseye.bev_to_image(np.stack([cols.ravel(), rows.ravel()], axis=1))
        inside = ((at >= EDGE_PX) & (at <= (FRAME_WIDTH - 1 - EDGE_PX, FRAME_HEIGHT - 1 - EDGE_PX))).all(axis=1)
        at = np.where(inside[:, None], at, -1).astype(np.float32).reshape(*rows.shape, 2)
        self._x, self._y, self._inside = at[..., 0], at[..., 1], inside.reshape(rows.shape)
        self._blur_row = birdseye.forward_cm_to_row(BLUR_CM)
        self._forget()

    def _forget(self) -> None:
        """Another road: neither what was learned of the last one nor where it was drawn says anything about it."""
        self._halves = np.array([-0.5, 0.5])        # how far the left and the right border usually are from the dashes, in
                                                    # road widths
        self._center = np.zeros((0, 2))             # the center line drawn in this frame

    def with_center(self, points: np.ndarray) -> np.ndarray:
        """Points of the driver's center line ((N, 2) pixels of the view) on the center line as it is drawn, where the two
        differ by no more than the drawing's detail."""
        if len(self._center) == 0:
            return points
        away = np.hypot(points[:, 0, None] - self._center[:, 0], points[:, 1, None] - self._center[:, 1])
        move = self._center[np.argmin(away, axis=1)] - points
        near, far = DOTS_CM
        part = np.clip((far - away.min(axis=1) / self.ppc) / (far - near), 0.0, 1.0)
        return points + move * part[:, None]

    def view(self, ideas: Sequence[np.ndarray], width_px: float, ink: Optional[np.ndarray], frame: np.ndarray) -> RoadView:
        """The road, width_px wide. ideas: the ways it may go ((N, 2) pixels of the bird's-eye view each, near to far; an
        empty one: none). ink: the view's line pixels. frame: the 640x360 picture they were found in.

            for each idea: straighten the view along it, back to the car too, and find the road's lines there (_along)
                score = how much of them is seen where they should be; less for a road beside the last one (_goes_on)
            no idea at all: no road, and forget the last one
            the best idea: the places where its three lines are drawn (_lines)
            its dashes lie more than AGAIN_CM beside the idea: once more along these dashes, kept if it scores higher
            learn how far the borders usually are from the dashes, where both were seen
            the three lines in pixels of the view (_pixels)
        """
        best, ink = None, self._with_below(ink, frame)
        for idea in ideas:
            line = _evenly(np.asarray(idea, float).reshape(-1, 2), STEP_CM * self.ppc)
            if len(line) < 2:
                continue
            road = self._along(ink, self._to_the_car(line), width_px)
            score = road.score * self._goes_on(road)
            if best is None or score > best[0]:
                best = score, road
        if best is None:                                    # no road: the next one may be another
            self._forget()
            return RoadView.empty()
        road = best[1]
        lines, seen = self._lines(road.off, width_px)
        if np.abs(lines[DASH]).max() > AGAIN_CM * self.ppc:
            line = _evenly(self._pixels(road, lines, seen)[DASH], STEP_CM * self.ppc)
            again = self._along(ink, line, width_px) if len(line) > 1 else road
            if again.score > road.score:
                road, (lines, seen) = again, self._lines(again.off, width_px)
        for i in (LEFT, RIGHT):
            both = seen[i] & seen[DASH]
            if both.any():
                half = float(np.median(lines[i][both] - lines[DASH][both])) / width_px
                self._halves[i] += LEARN * (half - self._halves[i])
        left, right, self._center = self._pixels(road, lines, seen)
        return RoadView(left, right, self._center)

    def _goes_on(self, road: _Found) -> float:
        """1 for a road where the one of the frame before was, less for one beside it."""
        if len(self._center) == 0:
            return 1.0
        at = road.line[np.isfinite(road.off).any(axis=0)][:20]
        if len(at) == 0:
            return 1.0
        away = np.hypot(at[:, 0, None] - self._center[:, 0], at[:, 1, None] - self._center[:, 1]).min(axis=1)
        aside = float(np.median(away)) / self.ppc
        return 1.0 - JUMP * min(1.0, max(0.0, aside - JUMP_CM[0]) / (JUMP_CM[1] - JUMP_CM[0]))

    def _with_below(self, ink: Optional[np.ndarray], frame: np.ndarray) -> np.ndarray:
        """The view's line pixels (1, else 0), and below them those of the strip down to the bottom of the picture."""
        light = cv2.transform(cv2.remap(frame, self._x, self._y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                              np.full((1, 3), 1 / 3, np.float32))
        around = cv2.medianBlur(light, 2 * int(round(BESIDE_CM * self.ppc / 2)) + 1)
        below = (cv2.absdiff(light, around) > 0.5 * self.params.line_diff_threshold) & self._inside
        above = np.zeros((self.h, below.shape[1]), bool) if ink is None else ink
        return np.vstack([above, below]).astype(np.uint8)

    def _to_the_car(self, line: np.ndarray) -> np.ndarray:
        """The line with its way back to the car: straight on, to below the view."""
        n = min(len(line) - 1, max(1, round(SMOOTH_CM[DASH] / STEP_CM)))
        back = (line[0] - line[n]) / max(1e-9, float(np.hypot(*(line[0] - line[n]))))
        way = BELOW_CM * self.ppc
        if back[1] > 0.5:                                   # it runs along the view, not across it
            way = min(BACK_CM * self.ppc, (self.h + self.below - line[0, 1]) / back[1])
        steps = np.arange(int(way / (STEP_CM * self.ppc)), 0, -1.0)[:, None] * STEP_CM * self.ppc
        return np.vstack([line[0] + steps * back, line])

    def _along(self, ink: np.ndarray, line: np.ndarray, width_px: float) -> _Found:
        """The road's lines beside this one, and their score: each place seen counts, less the farther it lies from
        where its line usually is."""
        normal = _right_of(line, round(CHORD_CM / STEP_CM))
        off = self._find(ink, line, normal, width_px)
        aside = np.abs(off - np.array([*self._halves, 0.0])[:, None] * width_px) / width_px
        return _Found(line, normal, off, float(np.nansum(np.clip(1.0 - aside, 0.0, 1.0))))

    def _find(self, ink: np.ndarray, line: np.ndarray, normal: np.ndarray, width_px: float) -> np.ndarray:
        """How far to the right of each point of the line the left border, the right one and the dashes are seen (pixels).
        (3, N), nan: not there.

            straighten the ink along the line: a row for each of its points, a column for each place across it
            the pieces of ink that hang together, and how far aside each one is at each point where it is one thin line
            the dashes: of the pieces near the line, short or far ahead (there dashes blur into one another),
                the one that is long and near it, with those that go on from it (_Pieces.line_of)
            from here on aside is counted from the dashes, when they were found
            each border: of the long pieces on its side, as far aside as a border can be (HALF) and with no other
                long ink between them and the dashes, the one that is long and near the border's usual place,
                with those that go on from it
            no dashes, but two borders, nearer to half a road apart than to a whole one: the one less seen is the
                dashes, blurred into one line
        """
        n, reach = len(line), int(ASIDE * width_px)
        k = np.arange(-reach, reach + 1, ACROSS_PX, dtype=np.float32)
        x = np.float32(line[:, :1]) + np.float32(normal[:, :1]) * k
        y = np.float32(line[:, 1:]) + np.float32(normal[:, 1:]) * k
        straight = cv2.remap(ink, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        count, labels = cv2.connectedComponents(straight, connectivity=8)
        off = np.full((3, n), np.nan)
        if count < 2:
            return off
        pixel = np.flatnonzero(straight)
        row, col = np.divmod(pixel, len(k))
        cell = labels.ravel()[pixel] * n + row              # each piece's pixels beside each point of the line
        many = np.bincount(cell, minlength=count * n)
        mean = np.bincount(cell, col, minlength=count * n) / np.maximum(many, 1)
        spread = np.bincount(cell, col * col, minlength=count * n) / np.maximum(many, 1) - mean * mean
        some = (many > 0).reshape(count, n)
        there = (many * ACROSS_PX <= THICK_CM * self.ppc) & (spread <= many * many / 12 + 4)    # one line, not two ends
        there = some & there.reshape(count, n)
        # where each piece is beside each point (cm, + = right): all its ink, and only where it is one thin line
        at = (mean.reshape(count, n) * ACROSS_PX - reach) / self.ppc
        ink_at, place = np.where(some, at, np.nan), np.where(there, at, np.nan)
        rows = there.sum(axis=1)
        pieces = _Pieces(place, there.argmax(axis=1), n - 1 - there[:, ::-1].argmax(axis=1), rows >= 2)
        long_cm, width, usual = rows * STEP_CM, width_px / self.ppc, self._halves * width_px / self.ppc

        def aside(of: np.ndarray, base: np.ndarray) -> np.ndarray:      # how far to the right of there each piece is
            return np.where(of, at - base, 0.0).sum(axis=1) / np.maximum(of.sum(axis=1), 1)

        # the dashes, near the line itself
        base = np.zeros(n)
        middle = aside(there, base)
        dash = pieces.free & (np.abs(middle) <= DASHES * width)
        dash &= (long_cm < DASH_CM) | (line[pieces.first, 1] <= self._blur_row)
        if dash.any():
            off[DASH] = pieces.line_of(int(np.argmax(np.where(dash, np.minimum(long_cm, 4.0) - np.abs(middle), -np.inf))))
            seen = np.flatnonzero(np.isfinite(off[DASH]))
            base = np.interp(np.arange(n), seen, off[DASH][seen])
        # the borders, by how far they are from the dashes
        middle, ink_middle = aside(there, base), aside(some, base)
        for i, way in ((LEFT, -1), (RIGHT, 1)):
            far = middle * way
            found = np.flatnonzero(pieces.free & (long_cm >= LONG_CM) & (far >= HALF[0] * width) & (far <= HALF[1] * width))
            hides = np.flatnonzero((some.sum(axis=1) * STEP_CM >= LONG_CM) & (ink_middle * way >= HALF[0] * width))
            first = [j for j in found if not any(np.any(way * (place[j] - ink_at[q]) > 0) for q in hides if q != j)]
            if first:
                off[i] = pieces.line_of(max(first, key=lambda j: min(long_cm[j], 2 * LONG_CM) - abs(middle[j] - usual[i])))
        apart = off[RIGHT] - off[LEFT]
        if not dash.any() and np.isfinite(apart).any():     # dashes that blur into one line look like a border
            apart = float(np.nanmedian(apart))
            sure = LEFT if np.isfinite(off[LEFT]).sum() > np.isfinite(off[RIGHT]).sum() else RIGHT
            if abs(apart - abs(usual[sure])) < abs(apart - usual[RIGHT] + usual[LEFT]):
                other = LEFT + RIGHT - sure
                off[DASH], off[other] = off[other].copy(), np.nan
        return off * self.ppc

    def _lines(self, off: np.ndarray, width_px: float) -> Tuple[np.ndarray, np.ndarray]:
        """(where the road's three lines are drawn, where each was seen), both (3, N): how far to the right of each point
        of the way, given where they were found (off, nan: not there).

            each line is smoothed along the road (_local_line); one seen over less than SEEN_CM counts as not seen
            two lines too near each other or too far apart for a road (APART, HALF): the one less seen is not seen
            before its first place and past its last one, a line runs beside the ones that are seen there
            a line that is not seen at all is as far from the others as it usually is
        """
        lines, seen = np.zeros_like(off), np.isfinite(off)
        for i in (LEFT, RIGHT, DASH):
            if np.count_nonzero(seen[i]) * STEP_CM < SEEN_CM:
                seen[i] = False
            else:
                lines[i] = _local_line(off[i], seen[i], round(SMOOTH_CM[i] / STEP_CM))
        for a, b, (least, most) in ((LEFT, RIGHT, APART), (LEFT, DASH, HALF), (DASH, RIGHT, HALF)):
            both = _between(seen[a]) & _between(seen[b])
            if both.any() and not least <= float(np.median(lines[b][both] - lines[a][both])) / width_px <= most:
                seen[a if np.count_nonzero(seen[a]) < np.count_nonzero(seen[b]) else b] = False
        there = np.stack([_between(s) for s in seen])
        both = there[:, 1:] & there[:, :-1]                 # past its last place a line goes on beside those seen
        way = np.cumsum((np.diff(lines, axis=1) * both).sum(axis=0) / np.maximum(both.sum(axis=0), 1))
        way = np.concatenate([[0.0], way])
        known = np.flatnonzero(there.any(axis=1))
        for i in known:
            a, b = np.flatnonzero(there[i])[[0, -1]]
            lines[i, :a] = lines[i, a] + way[:a] - way[a]
            lines[i, b + 1:] = lines[i, b] + way[b + 1:] - way[b]
        usual = np.array([*self._halves, 0.0]) * width_px   # one that is not seen at all, as far from them as it usually is
        middle = np.mean([lines[i] - usual[i] for i in known], axis=0) if len(known) else 0.0
        for i in set(range(3)) - set(known):
            lines[i] = middle + usual[i]
        return lines, seen

    def _pixels(self, road: _Found, lines: np.ndarray, seen: np.ndarray) -> List[np.ndarray]:
        """The left border, the right one and the dashes as they are drawn, in pixels of the view: only the stretch
        where the way does not break off (_unbroken), and at most ON_CM farther than two of them (or the only one)
        are seen."""
        a, b = _unbroken(road.line + road.normal * lines[DASH][:, None], round(CHORD_CM / STEP_CM), seen.any(axis=0),
                         _between(seen[DASH]))
        ends = sorted(int(np.flatnonzero(s)[-1]) for s in seen if s.any())
        if ends and ends[-2:][0] > a:
            b = min(b, ends[-2:][0] + 1 + round(ON_CM / STEP_CM))
        out = [_forward_only(road.line + road.normal * o[:, None], road.normal)[a:b] for o in lines]
        for line in out:            # in front of the camera, and in the view: a center line running sideways along its bottom
            line[:, 1] = np.clip(line[:, 1], 0.0, float(self.h + self.below))   # (in a full-lock turn) puts one border
        return out                  # behind the camera, and the projection would flip it up into the sky (2026-12-22, 120538)


class _Pieces(NamedTuple):
    """The pieces of ink beside the way."""
    place: np.ndarray       # (P, N) how far to the right of each point of the way each piece is, cm; nan: not there
    first: np.ndarray       # (P,) the first point beside which it is,
    last: np.ndarray        # and the last one
    free: np.ndarray        # (P,) those that are of no line yet

    def line_of(self, start: int) -> np.ndarray:
        """The line that the piece `start` is part of: its own places, and to both sides of it those of each free piece
        that goes on from the last. None of them is free any more.

            both ways, on along the road and back to the car, from the piece `start`:
                where the piece ends, and its slope over its last places
                the free pieces that begin at most GAP_CM farther on, near that place or near where the slope
                    points (GOES_ON)
                none: the line ends here; else the nearest of them is part of the line: go on from its end
        """
        out, place = self.place[start].copy(), self.place
        self.free[start] = False
        for way, begins, ends in ((1, self.first, self.last), (-1, self.last, self.first)):     # on, and back to the car
            i = start
            while True:
                end, own = ends[i], np.flatnonzero(np.isfinite(place[i]))[::way]
                back = own[-min(len(own), 5)]               # the line's slope at its end, over 2 cm
                slope = (place[i, end] - place[i, back]) / max(1, abs(end - back))
                gap = (begins - end) * way
                j = np.flatnonzero(self.free & (gap > 0) & (gap * STEP_CM <= GAP_CM))
                step = place[j, begins[j]] - place[i, end]
                j = j[np.minimum(np.abs(step), np.abs(step - slope * gap[j])) <= GOES_ON[0] + GOES_ON[1] * gap[j] * STEP_CM]
                if len(j) == 0:
                    break
                i = j[np.argmin(gap[j])]
                self.free[i] = False
                there = np.isfinite(place[i])
                out[there] = place[i, there]
        return out


def _evenly(line: np.ndarray, step: float) -> np.ndarray:
    """The line with a point about every `step` along it."""
    if len(line) < 2:
        return line
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    at = np.linspace(0.0, s[-1], int(s[-1] / step) + 1)
    return np.stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])], axis=1)


def _right_of(line: np.ndarray, reach: int) -> np.ndarray:
    """The unit vector to the right of the line's direction at each of its points (forward is up: rows fall)."""
    i = np.arange(len(line))
    way = line[np.minimum(i + reach, len(line) - 1)] - line[np.maximum(i - reach, 0)]
    way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-9)[:, None]
    return np.stack([-way[:, 1], way[:, 0]], axis=1)


def _local_line(off: np.ndarray, seen: np.ndarray, reach: int) -> np.ndarray:
    """The places smoothed along the road: at each point the straight line through those seen up to `reach` points from
    it. In a gap the way between both its sides, and past the last one seen as there."""
    k = np.arange(-reach, reach + 1.0)
    weight = 1.0 - (k / (reach + 1.0)) ** 2
    ok, value, n = seen.astype(float), np.where(seen, off, 0.0), len(off)

    def around(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:        # the sum over k of kernel(k) x(i + k)
        return np.convolve(x, kernel[::-1])[reach:reach + n]

    s0, s1, s2 = around(ok, weight), around(ok, weight * k), around(ok, weight * k * k)
    t0, t1 = around(value, weight), around(value, weight * k)
    det = s0 * s2 - s1 * s1
    slanted = det > 1e-6 * np.maximum(s0, 1e-9) ** 2
    out = np.where(slanted, (s2 * t0 - s1 * t1) / np.where(slanted, det, 1.0), t0 / np.maximum(s0, 1e-9))
    i, at = np.arange(n), np.flatnonzero(seen)
    known = np.clip(i, at[0], at[-1])                   # a straight line through a few points says nothing far beyond
    near = s0[known] > 0
    return np.interp(i, i[near], out[known][near])


def _between(seen: np.ndarray) -> np.ndarray:
    """From the first place where a line was seen to the last one."""
    at, out = np.flatnonzero(seen), np.zeros(len(seen), bool)
    if len(at):
        out[at[0]:at[-1] + 1] = True
    return out


def _unbroken(line: np.ndarray, reach: int, seen: np.ndarray, sure: np.ndarray) -> Tuple[int, int]:
    """The stretch of the line (from, to) in which it does not break off its way (BREAK_COS): the one with the most points
    where the road was seen. sure: where the line itself was seen on both sides, and a break is a bend."""
    if len(line) < 2 * reach + 1:
        return 0, len(line)
    way = line[reach:] - line[:-reach]
    before, after = way[:-reach], way[reach:]
    size = np.maximum(np.hypot(*before.T) * np.hypot(*after.T), 1e-9)
    broken = np.flatnonzero((np.sum(before * after, axis=1) < BREAK_COS * size) & ~sure[reach:-reach]) + reach
    begin, end = np.concatenate([[0], broken]), np.concatenate([broken + 1, [len(line)]])
    i = int(np.argmax([np.count_nonzero(seen[a:b]) for a, b in zip(begin, end)]))
    return int(begin[i]), int(end[i])


def _forward_only(line: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The line without its steps backwards: inside a turn sharper than the road is wide a border's points overtake one
    another, and it would be drawn as a loop."""
    way = np.stack([normal[:, 1], -normal[:, 0]], axis=1)               # the road's direction
    if (np.sum(np.diff(line, axis=0) * way[1:], axis=1) >= 0).all():
        return line
    for i in range(1, len(line)):
        if (line[i] - line[i - 1]) @ way[i] < 0:
            line[i] = line[i - 1]
    return line
