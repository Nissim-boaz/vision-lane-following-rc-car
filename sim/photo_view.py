"""
Drawing the photo screen (sim/photo_import.py holds its state). On the left is the photo, with the board's four corners
to drag; on the right the board from straight above, with the road that was found on it, the start line and arrows the
way the car drives. Below them are the track's name, the board's size and the direction.

The track screen (sim/picker_view.py) opens it: it passes the events to photo_event() and draws with render_photo().
PhotoLayout says where everything is and what a click hits.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from sim.look import ASPHALT, BUTTON_LIFT, BUTTON_LIGHT_ON, FONTS, INK, LANE, MUTED, PANEL, WHITE, Hover  # noqa: E402
from sim.look import brighten, round_rect  # noqa: E402
from sim.photo_import import PhotoImport  # noqa: E402
from sim.track import Track  # noqa: E402
from sim.widgets import draw_button, draw_text, fit_text, to_surface, track_facts  # noqa: E402

HANDLE = 9                  # a corner's radius (u), the grabbed one's is half as large again...
REACH = 22                  # ...and how near to it a click takes it
LENS, ZOOM = 150, 3.0       # the lens beside a grabbed corner: its size (u), and how much larger it shows the photo
STEP_CM = 5                 # one click on - or + changes the board's long side by this much
ROAD_BLUE = (235, 125, 35)  # BGR, as the road in the driver's overlay
ARROW_EVERY_CM = 22.0
LOOKING = "Looking for the road..."
HINT = "Enter adds the track, ESC goes back.  The road is looked for again when a corner is let go."


class PhotoLayout:
    """Where the parts of the photo screen are in a window of the given size, and what a click hits."""

    def __init__(self, size: Tuple[int, int]):
        """Lay everything out for a window of this size; u is 1 in a window of 1280 x 720."""
        pygame.font.init()
        self.size = w, h = size
        u = self.u = min(h / 720, w / 1280)
        self.buttons_hover = Hover()
        self.title_font = pygame.font.SysFont(FONTS, round(30 * u), bold=True)
        self.font = pygame.font.SysFont(FONTS, round(20 * u), bold=True)
        self.small = pygame.font.SysFont(FONTS, round(16 * u))
        m, high, row = round(16 * u), round(44 * u), round(38 * u)
        self.margin = m
        self.add_button = pygame.Rect(w - m - round(170 * u), m, round(170 * u), high)
        self.back_button = pygame.Rect(self.add_button.left - m - round(110 * u), m, round(110 * u), high)
        half = (w - 3 * m) // 2
        top = self.add_button.bottom + m
        self.photo_panel = pygame.Rect(m, top, half, h - top - 2 * m - row - round(44 * u))
        self.board_panel = self.photo_panel.move(half + m, 0)
        y = self.photo_panel.bottom + m
        self.name_box = pygame.Rect(m + round(64 * u), y, half - round(64 * u), row)
        x = self.board_panel.left + round(96 * u)
        self.shorter = pygame.Rect(x, y, row, row)
        self.long_text = pygame.Rect(self.shorter.right, y, round(78 * u), row)
        self.longer = pygame.Rect(self.long_text.right, y, row, row)
        self._sizes_left = self.longer.right + round(12 * u)
        self.turn_button = pygame.Rect(w - m - round(170 * u), y, round(170 * u), row)
        self.message_y = h - round(24 * u)
        self._pictures: Dict[str, tuple] = {}           # the last picture drawn in each panel

    def size_rects(self, photo: PhotoImport) -> List[pygame.Rect]:
        """A button for each size that is offered (PhotoImport.sizes)."""
        wide = round(108 * self.u)
        return [pygame.Rect(self._sizes_left + k * (wide + round(8 * self.u)), self.name_box.y, wide, self.name_box.h)
                for k in range(len(photo.sizes()))]

    def picture_rect(self, panel: pygame.Rect, shape: Tuple[int, ...]) -> pygame.Rect:
        """Where a picture of this shape goes in a panel: as large as fits under the panel's line of text."""
        p, line = round(12 * self.u), round(26 * self.u)
        room = pygame.Rect(panel.left + p, panel.top + p + line, panel.w - 2 * p, panel.h - 2 * p - line)
        k = min(room.w / shape[1], room.h / shape[0])
        rect = pygame.Rect(0, 0, max(1, round(shape[1] * k)), max(1, round(shape[0] * k)))
        rect.center = room.center
        return rect

    def on_photo(self, photo: PhotoImport, pos: Tuple[int, int]) -> Tuple[float, float]:
        """The place in the photo (px) under this place in the window."""
        rect = self.picture_rect(self.photo_panel, photo.photo.shape)
        k = photo.photo.shape[1] / rect.w
        return (pos[0] - rect.left) * k, (pos[1] - rect.top) * k

    def hit(self, photo: PhotoImport, pos: Tuple[int, int]) -> Optional[Tuple[str, int]]:
        """What a left click at pos hits: ("corner", i), ("size", k), ("longer", -1), ("shorter", -1), ("turn", -1),
        ("add", -1), ("back", -1) or None. Size and direction need a road that was found."""
        if photo.corners is not None:
            k = self.picture_rect(self.photo_panel, photo.photo.shape).w / photo.photo.shape[1]
            far = k * np.linalg.norm(photo.corners - self.on_photo(photo, pos), axis=1)
            if far.min() <= REACH * self.u:
                return "corner", int(far.argmin())
        buttons = [("add", self.add_button), ("back", self.back_button)]
        if photo.road is not None:
            buttons += [("longer", self.longer), ("shorter", self.shorter), ("turn", self.turn_button)]
            for i, rect in enumerate(self.size_rects(photo)):
                if rect.collidepoint(pos):
                    return "size", i
        return next(((name, -1) for name, rect in buttons if rect.collidepoint(pos)), None)

    def update_hover(self, photo: PhotoImport, pos: Optional[Tuple[int, int]], dt: float) -> None:
        """Move the buttons' hover animation dt seconds on; pos is the mouse (None: outside the window)."""
        what = self.hit(photo, pos) if pos is not None and photo.grabbed is None else None
        self.buttons_hover.update(what if what is not None and what[0] != "corner" else None, dt)

    def cached(self, name: str, key, build) -> object:
        """What build() made the last time with the same key (the pictures change only when the photo does)."""
        if name not in self._pictures or self._pictures[name][0] != key:
            self._pictures[name] = (key, build())
        return self._pictures[name][1]


# --- events -----------------------------------------------------------------------------

def photo_event(event, photo: PhotoImport, layout: PhotoLayout) -> Optional[str]:
    """Pass a pygame event on to the photo. Returns "add" (the button, or Enter) or "back" (the button, or ESC), which
    are for the track screen to do."""
    if event.type == pygame.TEXTINPUT:
        photo.type(event.text)
    elif event.type == pygame.KEYDOWN:
        if event.key == pygame.K_BACKSPACE:
            photo.backspace()
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return "add"
        elif event.key == pygame.K_ESCAPE:
            return "back"
    elif event.type == pygame.MOUSEMOTION and photo.grabbed is not None:
        photo.move_to(*layout.on_photo(photo, event.pos))
    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and photo.grabbed is not None:
        photo.drop()
    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        what, i = layout.hit(photo, event.pos) or (None, -1)
        if what == "corner":
            photo.grab(i)
        elif what == "size":
            photo.set_size(*photo.sizes()[i])
        elif what in ("longer", "shorter"):
            photo.lengthen(STEP_CM if what == "longer" else -STEP_CM)
        elif what == "turn":
            photo.turn_around()
        else:
            return what
    return None


# --- pictures ---------------------------------------------------------------------------

_FINE = 4                                                # cv2 draws at 1/16 px


def _px(points: np.ndarray) -> np.ndarray:
    """Places in px as the fixed-point numbers that cv2 draws finer than a pixel with (_FINE)."""
    return np.round(np.asarray(points, float) * 2 ** _FINE).astype(np.int32)


def _outlined(image: np.ndarray, points: np.ndarray, closed: bool, color, width: float) -> None:
    """A line with a dark edge, so that it shows on light and on dark ground."""
    for c, w in (((30, 30, 30), 2 * width), (color, width)):
        cv2.polylines(image, [_px(points)], closed, c, max(1, round(w)), cv2.LINE_AA, _FINE)


def photo_picture(photo: PhotoImport, size: Tuple[int, int], u: float) -> np.ndarray:
    """The photo (BGR) with the board's outline and its four corners, and a lens over the corner that is dragged."""
    k = size[0] / photo.photo.shape[1]
    out = cv2.resize(photo.photo, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    if photo.corners is None:
        return out
    yellow = LANE[::-1]
    _outlined(out, photo.corners * k, True, yellow, 2 * u)
    for i, corner in enumerate(photo.corners * k):
        r = HANDLE * u * (1.5 if i == photo.grabbed else 1.0)
        for color, radius in (((30, 30, 30), r + 2 * u), (yellow, r)):
            cv2.circle(out, tuple(_px(corner)), int(_px(radius)), color, -1, cv2.LINE_AA, _FINE)
    if photo.grabbed is not None:
        _lens(out, photo, photo.corners[photo.grabbed], k, u)
    return out


def _lens(out: np.ndarray, photo: PhotoImport, corner: np.ndarray, k: float, u: float) -> None:
    """The photo around the grabbed corner, enlarged, in the corner of the picture that is far from it."""
    side = min(round(LENS * u), *out.shape[:2])
    zoom = ZOOM * k                                      # lens px per photo px
    x, y = corner
    move = np.array([[zoom, 0, side / 2 - zoom * x], [0, zoom, side / 2 - zoom * y]])
    seen = cv2.warpAffine(photo.photo, move, (side, side), flags=cv2.INTER_LINEAR, borderValue=PANEL[::-1])
    middle = side / 2
    for a, b in (((0, middle), (side, middle)), ((middle, 0), (middle, side))):
        cv2.line(seen, tuple(_px(a)), tuple(_px(b)), LANE[::-1], 1, cv2.LINE_AA, _FINE)
    cv2.rectangle(seen, (0, 0), (side - 1, side - 1), LANE[::-1], max(1, round(2 * u)))
    left = 0 if x * k > out.shape[1] / 2 else out.shape[1] - side
    top = 0 if y * k > out.shape[0] / 2 else out.shape[0] - side
    out[top:top + side, left:left + side] = seen


def board_picture(track: Track, size: Tuple[int, int], u: float) -> np.ndarray:
    """The track's sheet (BGR) with its road tinted blue, its start line, and arrows the way the car drives."""
    k = size[0] / track.sheet_cm[0]                      # px per cm
    out = cv2.resize(track.picture, size, interpolation=cv2.INTER_AREA)
    tint = out.copy()
    cv2.fillPoly(tint, [_px(track.left_line * k), _px(track.right_line * k)], ROAD_BLUE, cv2.LINE_AA, _FINE)
    out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)
    for line in (track.left_line, track.right_line):
        cv2.polylines(out, [_px(line * k)], True, ROAD_BLUE, max(1, round(2 * u)), cv2.LINE_AA, _FINE)
    arrows = max(3, round(track.length / ARROW_EVERY_CM))
    for i in range(1, arrows):
        _arrow(out, track, track.start_cm + i * track.length / arrows, k, u)
    _start(out, track, k)
    return out


def _arrow(out: np.ndarray, track: Track, s: float, k: float, u: float) -> None:
    """An arrow head on the middle of the road at s cm along it."""
    x, y, heading = track.pose_at(s)
    along, across = np.array([math.cos(heading), math.sin(heading)]), np.array([-math.sin(heading), math.cos(heading)])
    tip = np.array([x, y]) + 1.6 * along
    _outlined(out, np.array([tip - 3.2 * along - 2.4 * across, tip, tip - 3.2 * along + 2.4 * across]) * k, False,
              (255, 255, 255), 2.5 * u)


def _start(out: np.ndarray, track: Track, k: float) -> None:
    """The start line: two rows of black and white squares across the road."""
    x, y, heading = track.pose_at(track.start_cm)
    along, across = np.array([math.cos(heading), math.sin(heading)]), np.array([-math.sin(heading), math.cos(heading)])
    i = int(np.argmin(np.linalg.norm(track.points - (x, y), axis=1)))
    left, right = track.edge_cm(i, -1.0), track.edge_cm(i, 1.0)
    count = 8
    side = (left + right) / count
    for row in range(2):
        for n in range(count):
            a = np.array([x, y]) + across * (n * side - left) + along * (row - 1) * side
            square = np.array([a, a + across * side, a + across * side + along * side, a + along * side])
            cv2.fillPoly(out, [_px(square * k)], (250, 250, 250) if (n + row) % 2 else (25, 25, 25), cv2.LINE_AA, _FINE)


# --- drawing ------------------------------------------------------------------------------

def _panel(screen, layout: PhotoLayout, panel: pygame.Rect, line: str) -> None:
    """One of the two panels, with its line of text."""
    round_rect(screen, PANEL, panel, round(12 * layout.u))
    p = round(12 * layout.u)
    draw_text(screen, layout.small, fit_text(layout.small, line, panel.w - 2 * p), MUTED, topleft=(panel.left + p, panel.top + p // 2))


def render_photo(screen: pygame.Surface, photo: PhotoImport, layout: PhotoLayout) -> None:
    """Draw the whole photo screen."""
    u, m = layout.u, layout.margin
    screen.fill(ASPHALT)
    draw_text(screen, layout.title_font, "A track from a photo", WHITE, midleft=(m, layout.add_button.centery))
    draw_button(screen, layout, layout.back_button, "Back", key=("back", -1))
    _add_button(screen, photo, layout)

    _panel(screen, layout, layout.photo_panel, "The photo: drag the yellow corners onto the board's corners")
    rect = layout.picture_rect(layout.photo_panel, photo.photo.shape)
    corners = None if photo.corners is None else photo.corners.tobytes()
    screen.blit(layout.cached("photo", (id(photo), corners, photo.grabbed),
                              lambda: to_surface(photo_picture(photo, rect.size, u))), rect)

    track = photo.track
    _panel(screen, layout, layout.board_panel, "The board from above" if track is None else
           f"The road that was found:  {track_facts(track, photo.warnings, road=True)}")
    board = photo.flat if track is None else track.picture
    if photo.looking or board is None:
        text = LOOKING if photo.looking else "No road yet"
        draw_text(screen, layout.font, text, WHITE, center=layout.board_panel.center)
    else:
        rect = layout.picture_rect(layout.board_panel, board.shape)
        screen.blit(layout.cached("board", (id(photo), id(board)), lambda: to_surface(
            cv2.resize(board, rect.size, interpolation=cv2.INTER_AREA) if track is None else board_picture(track, rect.size, u))), rect)

    box = layout.name_box
    draw_text(screen, layout.font, "Name", WHITE, midleft=(m, box.centery))
    round_rect(screen, WHITE, box, round(8 * u))
    draw_text(screen, layout.font, fit_text(layout.font, photo.name, box.w - round(24 * u)) + "|", INK,
              midleft=(box.left + round(10 * u), box.centery))
    if photo.road is not None:
        draw_text(screen, layout.font, "Long side", WHITE, midleft=(layout.board_panel.left, box.centery))
        draw_button(screen, layout, layout.shorter, "-", key=("shorter", -1))
        draw_text(screen, layout.font, f"{max(photo.sheet_cm)} cm", WHITE, center=layout.long_text.center)
        draw_button(screen, layout, layout.longer, "+", key=("longer", -1))
        for i, (size, rect) in enumerate(zip(photo.sizes(), layout.size_rects(photo))):
            draw_button(screen, layout, rect, f"{size[0]} x {size[1]} cm", on=size == photo.sheet_cm, key=("size", i))
        draw_button(screen, layout, layout.turn_button, "Turn around", key=("turn", -1))
    line, color = (photo.message, LANE) if photo.message else (HINT, MUTED)
    draw_text(screen, layout.small, fit_text(layout.small, line, screen.get_width() - 2 * m), color, midleft=(m, layout.message_y))


def _add_button(screen, photo: PhotoImport, layout: PhotoLayout) -> None:
    """The button that saves the track: yellow once there is one."""
    t, ready = layout.buttons_hover.value(("add", -1)), photo.track is not None
    rect = layout.add_button.move(0, -round(BUTTON_LIFT * layout.u * t))
    round_rect(screen, brighten(LANE, BUTTON_LIGHT_ON * t) if ready else PANEL, rect, round(10 * layout.u))
    draw_text(screen, layout.font, "Add track", INK if ready else MUTED, center=rect.center)
