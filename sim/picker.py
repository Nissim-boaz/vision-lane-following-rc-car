"""
The track screen, without drawing it: which cards there are, which one is selected,
the random card's kind and number, the name box, the delete question and messages.

The window (sim/picker_view.py) turns clicks and keys into calls on this object and
draws what it holds, so all of it can be tested without a screen.

Cards, in this order: the fixed tracks, one random card, the saved tracks (tracks/),
a card for a track from a photo of a real board (sim/photo_import.py, open in `photo`),
and a "+" card for loading a track file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from sim import library
from sim.library import MAX_TITLE, TrackFileError
from sim.photo_import import PhotoImport
from sim.photo_track import PhotoError
from sim.track import load_track

FIXED = (("Real mat", "real_mat"), ("Real mat 2", "real_mat2"), ("Real board", "real_board"),
         ("Real board 2", "real_board2"), ("Dark mat", "dark_mat"), ("White board", "white_board"),
         ("Oval", "oval"), ("Wide oval", "wide_oval"))
RANDOM_KINDS = (("A0", "random"), ("Board", "board"), ("Long", "long"))
COLUMNS = 4
PHOTO_TITLE = "Photo track"        # a new one's name until the user types another


@dataclass
class Card:
    kind: str                       # "fixed", "random", "saved", "photo" or "add"
    title: str
    track_name: Optional[str]       # load_track name of a fixed card
    path: Optional[Path]            # file of a saved card


class TrackPicker:
    def __init__(self, folder=None, rng: Optional[np.random.Generator] = None):
        self.folder = Path(folder) if folder is not None else library.TRACKS_HOME
        self.rng = rng if rng is not None else np.random.default_rng()
        self.random_kind = 0
        self.random_seed = self._draw_seed()
        self.selected = 0
        self.naming: Optional[str] = None
        self.confirm_delete: Optional[int] = None
        self.message: Optional[str] = None
        self.chosen: Optional[str] = None
        self.photo: Optional[PhotoImport] = None        # the photo that is being made into a track
        self.cards: List[Card] = []
        self.refresh()

    # --- the cards -------------------------------------------------------------------

    def refresh(self) -> None:
        """Make the list of cards anew: the fixed tracks, Random, the saved ones, and the two ways to add one."""
        cards = [Card("fixed", title, name, None) for title, name in FIXED]
        cards.append(Card("random", "Random", None, None))
        cards += [Card("saved", s.title, None, s.path) for s in library.list_saved(self.folder)]
        cards.append(Card("photo", "From a photo", None, None))
        cards.append(Card("add", "Load a track", None, None))
        self.cards = cards
        self.selected = max(0, min(self.selected, len(cards) - 1))

    def track_name(self, card: Card) -> Optional[str]:
        """What load_track needs to build this card's track (None for the cards that add one)."""
        if card.kind == "fixed":
            return card.track_name
        if card.kind == "random":
            return f"{RANDOM_KINDS[self.random_kind][1]}:{self.random_seed}"
        if card.kind == "saved":
            return str(card.path)
        return None

    def select(self, i: int) -> None:
        """Choose card i (the nearest one there is); an old message goes away."""
        self.selected = max(0, min(int(i), len(self.cards) - 1))
        self.message = None

    def move(self, dx: int, dy: int) -> None:
        """Choose the card dx places to the right and dy rows down."""
        self.select(self.selected + dx + dy * COLUMNS)

    # --- the random card ---------------------------------------------------------------

    def _draw_seed(self) -> int:
        """The number of another random track."""
        return int(self.rng.integers(1, 100000))

    def set_kind(self, i: int) -> None:
        """Choose what the Random card draws: the i-th of RANDOM_KINDS."""
        self.random_kind = int(i) % len(RANDOM_KINDS)

    def new_random(self) -> None:
        """Put another track on the Random card."""
        self.random_seed = self._draw_seed()

    # --- saving -------------------------------------------------------------------------

    def begin_save(self) -> None:
        """Ask for a name for the random track (naming holds what is typed)."""
        self.naming = ""
        self.message = None

    def type(self, text: str) -> None:
        """Add typed text to the name; what is longer than a card can show is cut."""
        if self.naming is not None:
            self.naming = (self.naming + text)[:MAX_TITLE]

    def backspace(self) -> None:
        """Take the name's last letter away."""
        if self.naming:
            self.naming = self.naming[:-1]

    def confirm_save(self) -> None:
        """Save the random track under the typed name and choose its card. Without a name it asks for one."""
        if self.naming is None:
            return
        title = self.naming.strip()
        if not title:
            self.message = "Type a name for the track first"
            return
        random_card = next(c for c in self.cards if c.kind == "random")
        path = library.save(load_track(self.track_name(random_card)), title, self.folder)
        self.naming = None
        self._refresh_and_select(path)
        self.message = f"Saved: {title}"

    def cancel(self) -> None:
        """Close the name box, the delete question or the photo, with nothing done."""
        self.naming = None
        self.confirm_delete = None
        self.photo = None

    # --- deleting -------------------------------------------------------------------------

    def ask_delete(self, i: int) -> None:
        """Ask whether card i may be deleted. Only saved tracks can be."""
        if 0 <= i < len(self.cards) and self.cards[i].kind == "saved":
            self.confirm_delete = i

    def confirm_delete_yes(self) -> None:
        """Delete the track that was asked about: its file, and its picture when it has one."""
        if self.confirm_delete is None:
            return
        card = self.cards[self.confirm_delete]
        library.delete(card.path)
        self.confirm_delete = None
        self.refresh()
        self.message = f"Deleted: {card.title}"

    # --- loading a file -------------------------------------------------------------------

    def add_file(self, path) -> None:
        """Copy a track file into the saved tracks and choose its card; a file that is no track only says why."""
        try:
            new, warnings = library.import_file(path, self.folder)
        except TrackFileError as exc:
            self.message = str(exc)
            return
        self._refresh_and_select(new)
        title = self.cards[self.selected].title
        self.message = f"Loaded: {title}" + (f" ({', '.join(warnings)})" if warnings else "")

    # --- a track from a photo -------------------------------------------------------------

    def open_photo(self, path) -> None:
        """Start a track from this picture; a file that is no picture is a message."""
        try:
            self.photo = PhotoImport(path, self._free_title(PHOTO_TITLE))
            self.message = None
        except PhotoError as exc:
            self.message = str(exc)

    def _free_title(self, title: str) -> str:
        """This title, with a number after it when a card has it already."""
        taken, free, n = {c.title for c in self.cards}, title, 1
        while free in taken:
            n += 1
            free = f"{title} {n}"
        return free

    def work(self) -> None:
        """The slow part of the photo screen (finding the road), called once per frame."""
        if self.photo is not None:
            self.photo.work()

    def add_photo(self) -> None:
        """Save the photo's track and select its card; the photo stays open while something is missing."""
        path = self.photo.save(self.folder)
        if path is None:
            return
        self.photo = None
        self._refresh_and_select(path)
        self.message = f"Added: {self.cards[self.selected].title}"

    def _refresh_and_select(self, path: Path) -> None:
        """Read the saved tracks again and choose the one with this file."""
        self.refresh()
        for i, c in enumerate(self.cards):
            if c.path == path:
                self.selected = i

    # --- racing ---------------------------------------------------------------------------

    def race(self) -> None:
        """Set `chosen` to the selected card's track (the cards that add one do not race)."""
        name = self.track_name(self.cards[self.selected])
        if name is not None:
            self.chosen = name
