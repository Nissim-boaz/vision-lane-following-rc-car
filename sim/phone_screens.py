"""
What the phone shows of each screen of the program, and what its buttons do there: the title, the tracks and the drive.

Each screen has a function that says what the page has to show (a dict, sent as JSON) and one that carries out a button. The
words, colors and numbers are the window's own (sim/broadcast.py), so the two always say the same. A button does what a
key of the window does, through the same actions, so the car obeys the phone with the same safety rules.

The window's loop calls all of this (sim/phone.py, Phone.update_...); the phone's requests never do.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sim.broadcast import (PANEL, StateHold, banners, battery_bars, gauge_end, sheet_from_above, speed_line, surface_of,
                           top_texts)
from sim.picker import RANDOM_KINDS, TrackPicker
from sim.picker_view import ADDING, card_key, card_track, thumbnail
from sim.session import Action
from sim.title import CHOICES, Title
from sim.widgets import track_facts

CARD_SIZE, MAP_SIZE = (360, 200), (480, 300)     # the pictures' sizes, sharp on a phone's fine screen
TRAIL_STEP = 3                                  # of the trail behind the car on the map, every third frame's place is sent
Picture = Tuple[str, bytes]                     # its name, which is new when the picture is, and the JPEG


def jpeg(picture: np.ndarray, quality: int = 80) -> bytes:
    """The picture (BGR) as a JPEG file."""
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# --- the title ------------------------------------------------------------------------------

def title_screen(title: Title) -> dict:
    """The two choices, the selected one, and whether the car is being waited for."""
    return {"screen": "title", "choices": [choice._asdict() for choice in CHOICES], "selected": title.selected,
            "waiting": title.waiting, "message": title.message}


def press_title(title: Title, button: str) -> None:
    """A choice by its key, or "back": stop waiting for the car. The program is not closed from here."""
    keys = [choice.key for choice in CHOICES]
    if button in keys and not title.waiting:
        title.select(keys.index(button))
        title.choose()
    elif button == "back" and title.waiting:
        title.back()


# --- the tracks -----------------------------------------------------------------------------

class TrackCards:
    """The track screen's cards for the phone. A card's picture takes up to a few tenths of a second, so each call of
    screen() makes one at most, and the cards arrive on the phone one after the other."""

    def __init__(self):
        self._made: Dict[object, Tuple[str, str, Optional[bytes]]] = {}     # by card_key: a name, the facts, the JPEG
        self._count = 0

    def _make(self, picker: TrackPicker, card) -> Tuple[str, str, Optional[bytes]]:
        """The card's picture and facts; without a picture when its file cannot be read or drawn."""
        self._count += 1
        track, warnings = card_track(picker, card)
        try:
            picture = jpeg(thumbnail(track, CARD_SIZE)) if track is not None else None
        except Exception as exc:                # noqa: BLE001  a file that loads but cannot be drawn, as in the window
            track, picture, warnings = None, None, [f"cannot draw this track ({exc})"]
        facts = track_facts(track, warnings) if track is not None else (warnings[0] if warnings else "")
        return f"card{self._count}", facts, picture

    def screen(self, picker: TrackPicker, race: bool, home: bool, draw: bool) -> Tuple[dict, List[Picture]]:
        """What the page shows, and the pictures that are ready. race: one waits to go on; home: there is a title screen;
        draw: a phone is looking, so make the next picture that is missing."""
        cards, pictures, made = [], [], {}
        for i, card in enumerate(picker.cards):
            if card.kind in ADDING:             # these ask for a file, which is on the computer
                continue
            key = card_key(picker, card)
            if key not in self._made and draw:
                self._made[key], draw = self._make(picker, card), False
            name, facts, picture = made[key] = self._made.get(key, ("", "", None))
            if picture is not None:
                pictures.append((name, picture))
            random = card.kind == "random"
            cards.append({"i": i, "title": f"Random #{picker.random_seed}" if random else card.title, "facts": facts,
                          "picture": name if picture is not None else None, "random": random})
        self._made = {key: card for key, card in made.items() if card[0]}
        busy = picker.photo is not None or picker.naming is not None or picker.confirm_delete is not None
        return {"screen": "tracks", "cards": cards, "kinds": [name for name, _ in RANDOM_KINDS], "kind": picker.random_kind,
                "message": picker.message, "busy": busy, "race": race, "home": home}, pictures


def press_tracks(picker: TrackPicker, button: str, i: int) -> Optional[str]:
    """card: race on card i; kind: what Random draws; new: another random track. Returns "back" (to the race) and "home" (to
    the title), which are the window's to do. Nothing works while a photo or a question is open on the computer."""
    if picker.photo is not None or picker.naming is not None or picker.confirm_delete is not None:
        return None
    if button == "card" and 0 <= i < len(picker.cards):
        picker.select(i)
        picker.race()
    elif button == "kind":
        picker.set_kind(i)
    elif button == "new":
        picker.new_random()
    return button if button in ("back", "home") else None


# --- the drive ------------------------------------------------------------------------------

class DriveScreen:
    """A drive on the phone, in the simulator or with the real car."""

    def __init__(self):
        self._hold = StateHold()                    # what the driver does stays readable, as on the window
        self._race, self._map = None, None          # the race that the map is of; its picture, scale and corner
        self._count = 0

    def screen(self, session) -> Tuple[dict, List[Picture]]:
        """What the page shows, and the map's picture when there is one."""
        speed, wheel = float(session.wanted.speed), float(session.wanted.wheel)
        texts, doing = top_texts(session, self._hold), None
        if session.last is not None:
            doing, texts = {"text": texts[-1], "color": self._hold.shown.color}, texts[:-1]
        place, pictures = self._on_the_map(session) if session.has_track else (None, [])
        return {"screen": "drive", "mode": session.mode, "moves": speed != 0, "simulator": session.has_track,
                "chips": texts, "doing": doing, "recording": session.recording, "paused": session.paused,
                "view": session.show_view, "over": session.has_track and session.race_over,
                "banners": [{"text": text, "calm": color == PANEL} for text, color, _ in banners(session)],
                "menu": list(session.menu_items) if session.menu_open else None, "menu_at": session.menu_index,
                "speed": round(speed), "speed_end": gauge_end(speed, session.params.speed_max),
                "speed_line": speed_line(speed, surface_of(session), wheel), "wheel": round(wheel),
                "battery": None if session.has_track or not session.params.speed_hold else
                {"bars": battery_bars(session.battery)}, "map": place}, pictures

    def _on_the_map(self, session) -> Tuple[dict, List[Picture]]:
        """The car's last places on the map, as shares of its width and height, and the map (drawn once for a race)."""
        if self._race is not session.race:
            picture, scale, corner = sheet_from_above(session.race, MAP_SIZE)
            self._count += 1
            self._race = session.race
            self._map = (f"map{self._count}", jpeg(picture), scale / np.array(picture.shape[1::-1]), corner)
        name, picture, scale, corner = self._map
        trail = list(session.trail)[::-TRAIL_STEP][::-1]        # counted from its end, so that the last place is the car's
        if trail:
            trail = np.round((session.race.camera.tex.world_to_px(np.array(trail)) - corner) * scale, 4).tolist()
        return {"picture": name, "trail": trail}, [(name, picture)]


_KEYS = {"restart": Action.RESTART, "record": Action.TOGGLE_RECORD, "view": Action.TOGGLE_VIEW,
         "pause": Action.TOGGLE_PAUSE, "bump": Action.PUSH}      # these do what their keys do


def press_drive(session, button: str, i: int = 0) -> None:
    """Carry out one of the drive's buttons.

        menu: open or close it; item: choose the menu's line i
        stop: like SPACE, from the menu too
        auto: nothing without the car's video, or the car would drive off by itself when it comes back;
              a new race if this one is over; end the pause; then Auto
        manual: the fingers take over
        else what the key does (_KEYS)
    """
    if button == "menu":
        session.handle(Action.TOGGLE_MENU)
    elif button == "item":
        if session.menu_open and 0 <= i < len(session.menu_items):
            session.menu_index = i
            session.handle(Action.MENU_SELECT)
    elif button == "stop":
        if session.menu_open:
            session.handle(Action.TOGGLE_MENU)
        session.handle(Action.EMERGENCY_STOP)
    elif button == "auto" and (session.has_track or not session.no_video):
        if session.has_track and session.race_over:
            session.handle(Action.RESTART)
        if session.paused:
            session.handle(Action.TOGGLE_PAUSE)
        if session.mode == "manual":
            session.handle(Action.TOGGLE_MODE)
    elif button == "manual" and session.mode == "auto":
        session.handle(Action.TOGGLE_MODE)
    elif button in _KEYS:
        session.handle(_KEYS[button])
