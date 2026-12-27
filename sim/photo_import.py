"""
A track from a photo, step by step: the board's corners in the picture, the road that sim/photo_track.py finds on it,
the board's size in cm, the way the car drives and the track's name. The screen (sim/photo_view.py) shows and changes
what is held here, so all of it is tested without a window.

    photo = PhotoImport("board.jpg", "My board")
    photo.work()                    # once per frame: it finds the board and the road
    photo.set_size(100, 70)         # a picture does not say how large the board is
    photo.save()                    # into tracks/, with the straightened picture
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from sim import library
from sim.photo_track import (BOARDS_CM, PhotoError, Road, find_board, find_road, floor_picture, guess_size,
                             read_picture, straighten, to_track, turned_around, whole_picture)
from sim.track import Track

LONG_CM = (40, 400)         # a board's long side can be set from here to here
SAME_SHAPE = 1.15           # the project's own boards are offered when their sides' ratio is this near the photo's
LEAST_AREA = 0.02           # corners that go around less of the picture than this were dropped on each other
NOT_AROUND = "The four corners must go around the board, each on its own corner."
NO_NAME = "Type a name for the track first."


class PhotoImport:
    """One photo on its way to a track. track is None as long as there is none to save; message then says why."""

    def __init__(self, path: Union[str, Path], name: str = ""):
        self.photo = read_picture(path)                 # PhotoError when it is no picture
        self.name = name
        self.corners: Optional[np.ndarray] = None       # (4, 2) px in the photo, clockwise from the board's top left
        self.grabbed: Optional[int] = None              # the corner that is being dragged
        self.flat: Optional[np.ndarray] = None          # the board from straight above
        self.road: Optional[Road] = None
        self.sheet_cm: Optional[Tuple[int, int]] = None
        self.track: Optional[Track] = None
        self.warnings: List[str] = []
        self.message: Optional[str] = None
        self.looking = True                             # the road is still to be looked for
        self._told = False
        self._size_chosen = self._other_way = False     # what the user set stays when a corner moves

    # --- finding the road --------------------------------------------------------------

    def work(self) -> None:
        """Called once per frame: looks for the road when a corner has moved. That takes about half a second, so it
        waits for one frame, in which the screen says so."""
        if self.looking and not self._told:
            self._told = True
        elif self.looking:
            self.looking = self._told = False
            self._look()

    def _look(self) -> None:
        """The road on the board between the corners, and its track."""
        self.flat = self.road = self.track = self.message = None
        if self.corners is None:
            found = find_board(self.photo)
            self.corners = np.array(whole_picture(self.photo) if found is None else found, float)
        if not self._around():
            self.message = NOT_AROUND
            return
        self.flat = straighten(self.photo, self.corners)
        try:
            road = find_road(self.flat)
        except PhotoError as exc:
            self.message = str(exc)
            return
        self.road = turned_around(road) if self._other_way else road
        if not self._size_chosen:
            self.sheet_cm = guess_size(self.road)
        self._make()

    def _around(self) -> bool:
        """Whether the corners go clockwise around an area, without crossing."""
        side = np.roll(self.corners, -1, axis=0) - self.corners
        after = np.roll(side, -1, axis=0)
        x, y = self.corners.T
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        return bool((side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0] > 0).all()
                    and area > LEAST_AREA * self.photo.shape[0] * self.photo.shape[1])

    def _make(self) -> None:
        """The track of the road that was found, on a board of the chosen size."""
        self.track = self.message = None
        try:
            track = to_track(self.road, self.sheet_cm, self.name)
            self.warnings = library.check(track, "At this size")
        except ValueError as exc:                       # the road does not fit on such a board
            self.message = str(exc)
            return
        track.picture = floor_picture(self.flat, self.road, self.sheet_cm)
        self.track = track

    # --- what the user changes ----------------------------------------------------------

    def grab(self, i: int) -> None:
        """Take hold of corner i."""
        self.grabbed = i

    def move_to(self, x: float, y: float) -> None:
        """Move the grabbed corner to this place in the photo (px), at most to the photo's edge."""
        if self.grabbed is not None:
            h, w = self.photo.shape[:2]
            self.corners[self.grabbed] = min(max(x, 0), w), min(max(y, 0), h)

    def drop(self) -> None:
        """Let the corner go: the road is looked for again."""
        self.grabbed, self.looking = None, True

    def sizes(self) -> List[Tuple[int, int]]:
        """The sizes (cm) of the project's own boards that have this board's shape, lying as it lies in the photo."""
        if self.road is None:
            return []
        aspect = self.road.aspect
        fits = [size for size in BOARDS_CM if 1 / SAME_SHAPE < max(aspect, 1 / aspect) * size[1] / size[0] < SAME_SHAPE]
        return fits if aspect >= 1 else [(short, long) for long, short in fits]

    def set_size(self, width: int, height: int) -> None:
        """Give the board its true size in cm."""
        self.sheet_cm, self._size_chosen = (width, height), True
        self._make()

    def lengthen(self, step_cm: int) -> None:
        """Make the board's long side this much longer (or shorter); the short side follows from the photo."""
        least, most = LONG_CM
        long, aspect = min(max(max(self.sheet_cm) + step_cm, least), most), self.road.aspect
        self.set_size(*((long, round(long / aspect)) if aspect >= 1 else (round(long * aspect), long)))

    def turn_around(self) -> None:
        """Drive the road the other way."""
        self._other_way = not self._other_way
        if self.road is not None:
            self.road = turned_around(self.road)
            self._make()

    def type(self, text: str) -> None:
        """Add typed text to the name; what is longer than a card can show is cut."""
        self.name = (self.name + text)[:library.MAX_TITLE]

    def backspace(self) -> None:
        """Take the name's last letter away."""
        self.name = self.name[:-1]

    def save(self, folder: Optional[library.PathLike] = None) -> Optional[Path]:
        """Put the track among the saved ones under its name; its file, or None (message says what is missing)."""
        title = self.name.strip()
        if self.track is not None and not title:
            self.message = NO_NAME
        if self.track is None or not title:
            return None
        return library.save(self.track, title, library.TRACKS_HOME if folder is None else folder)
