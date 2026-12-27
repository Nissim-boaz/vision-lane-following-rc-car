"""
A page for the phone: the whole program on a phone's screen, from the start lights to the drive.

    python simulate.py --phone            # then scan the code on the title screen

The program serves the page itself (sim/phone_page/), with Python's own web server. The phone has to be on a network with
the computer. The car's WiFi takes one device only, so with the real car that is the computer's own hotspot, or a cable.
Whatever is tapped waits here until the window's loop calls one of Phone.update_..., once a frame: only there does a
button do something (sim/phone_screens.py), so the server's threads never touch the car.

The address ends with a number that is new each time, so that nobody else on the network drives the car by chance.
"""

from __future__ import annotations

import json
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from core.car_link import CAR_IP
from driver.overlay import draw_on
from sim.broadcast import driver_of, view_from_above
from sim.lettering import plain, road
from sim.phone_screens import (DriveScreen, Picture, TrackCards, jpeg, press_drive, press_title, press_tracks,
                               title_screen)
from sim.session import Held
from sim.title import CHOICES

PAGE = Path(__file__).with_name("phone_page")
FILES = {"": ("index.html", "text/html; charset=utf-8"), "style.css": ("style.css", "text/css; charset=utf-8"),
         "page.js": ("page.js", "text/javascript; charset=utf-8"),
         "night_upright.webp": ("night_upright.webp", "image/webp"), "night_sideways.webp": ("night_sideways.webp", "image/webp")}
PORT = 8000
HOTSPOT_IP = "192.168.137.1"         # what Windows calls itself on its mobile hotspot
BUTTONS = {"live", "tracks", "back", "home", "card", "kind", "new", "menu", "item", "stop", "auto", "manual", "restart", "record",
           "view", "pause", "bump"}
PICTURE_SIZE = (640, 360)
PICTURE_FPS = 15.0          # the pictures share the WiFi card, and the computer, with the car's own video
JPEG_QUALITY = 55
VIEW_SIZE = (300, 400)      # what the driver sees from above
PIECE = 32768               # bytes that are sent at once: in one go, 6 of 9 answers of 1.3 MB got stuck on Windows (2026-12-28), in
                            # pieces none of 700
SEEN_S = 10.0               # a phone that asked for something this recently is connected
TAP_LIVES_S = 1.0           # a tap that waited longer (the window was busy) is dropped: the car must not start late
HOLD_LIVES_S = 0.35         # a finger counts this long after the page last said that it is there, about every 0.1 s
SILENT_S = 1.0              # a car that is driven by hand from the phone stops when the phone is silent for this long


def phone_address() -> Optional[str]:
    """This computer's address for the phone: on the computer's own hotspot when that is on, else on the network that leads out
    (WiFi at home, or the phone's cable). None when there is only the car's WiFi, which takes one device and has no room for the phone."""
    own = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    if HOTSPOT_IP in own:
        return HOTSPOT_IP
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 9))               # sends nothing: it only asks which network card would be used
            address = s.getsockname()[0]
        except OSError:                             # no network leads out
            return None
    return None if address.rsplit(".", 1)[0] == CAR_IP.rsplit(".", 1)[0] else address


class Seen(NamedTuple):
    """The newest frame, what the driver made of it, and its bird's-eye view."""
    frame: np.ndarray
    result: object
    birdseye: object


def _letters() -> Dict[str, bytes]:
    """The title's lettering as PNG files: the game's name, and the name of each choice."""
    pictures = {"amazing": plain("THE AMAZING", 84, (255, 255, 255)), "race": road("RACE", 300),
                **{choice.key: plain(choice.name, 72, (255, 255, 255)) for choice in CHOICES}}
    return {name: cv2.imencode(".png", picture)[1].tobytes() for name, picture in pictures.items()}


class Phone:
    """The page's server. Its threads answer the phone; only update_..., which the window's loop calls, touches the program."""

    def __init__(self, port: int = PORT, host: str = ""):
        """Open the server on this port, or on a free one when it is taken. host "" answers the whole network."""
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self.letters = _letters()
        self._cards, self._drive = TrackCards(), DriveScreen()
        self._by_hand = False                                   # a finger on the phone drives the car, or did last
        self._lock = threading.Lock()                           # for what follows
        self._state: dict = {"screen": "wait"}
        self._pictures: Dict[str, bytes] = {}                   # the cards' and the map's, by name
        self._seen: Optional[Seen] = None
        self._taps: List[Tuple[float, str, int]] = []
        self._fingers, self._fingers_t = "", 0.0                # the driving keys that are held (w, a, s, d), and since when
        self._new_fingers = ""                                  # those that came since the last frame, also if gone again
        self._asked = -SEEN_S
        self._live_lock = threading.Lock()
        self._live: Tuple[float, Optional[bytes]] = (0.0, None)      # the live picture: when it was made, and the JPEG
        self._address, self._address_t = None, -SEEN_S
        try:
            self._server = _Server((host, port), _Handler)
        except OSError:
            self._server = _Server((host, 0), _Handler)
        self._server.phone = self
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def __enter__(self) -> "Phone":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Stop answering."""
        self._server.shutdown()
        self._server.server_close()

    # --- for the window's loop ------------------------------------------------------

    @property
    def url(self) -> Optional[str]:
        """The page's address, None when no phone can reach it. Looked up again now and then: the computer moves to the car's WiFi,
        and its hotspot goes on and off."""
        if time.monotonic() - self._address_t > 2.0:
            self._address, self._address_t = phone_address(), time.monotonic()
        if self._address is None:
            return None
        return f"http://{self._address}:{self._server.server_address[1]}/{self.code}"

    @property
    def connected(self) -> bool:
        """Whether a phone has the page open."""
        return time.monotonic() - self._asked < SEEN_S

    def update_title(self, title) -> None:
        """Once a frame of the title screen: carry out what was tapped, and show the screen on the phone."""
        for button, _ in self._take_taps():
            press_title(title, button)
        self._show(title_screen(title))

    def update_tracks(self, picker, race: bool, home: bool) -> Optional[str]:
        """Once a frame of the track screen, the same. race: one waits to go on; home: there is a title screen. Returns where
        the phone goes: "back" to that race, "home" to the title, else None."""
        go = None
        for button, i in self._take_taps():
            go = press_tracks(picker, button, i) or go
        self._show(*self._cards.screen(picker, race, home, draw=self.connected))
        return go if (go == "back" and race) or (go == "home" and home) else None

    def update_drive(self, session) -> Held:
        """Once a frame of a drive, the same. Returns the driving keys that fingers hold on the phone. When the phone goes
        silent while it drives the car by hand, the car stops: with the keyboard somebody still sits at the computer."""
        for button, i in self._take_taps():
            press_drive(session, button, i)
            self._by_hand = self._by_hand or button == "manual"
        with self._lock:
            keys, self._new_fingers = self._new_fingers, ""
            if time.monotonic() - self._fingers_t < HOLD_LIVES_S:
                keys += self._fingers
        self._by_hand = self._by_hand or bool(keys)
        if self._by_hand and time.monotonic() - self._asked > SILENT_S:
            self._by_hand = False
            if session.mode == "manual" and session.wanted.speed != 0:
                press_drive(session, "stop")
        last = session.last
        self._show(*self._drive.screen(session),
                   seen=None if last is None else Seen(last.frame, last.result, driver_of(session).birdseye))
        return Held("w" in keys, "s" in keys, "a" in keys, "d" in keys)

    def _take_taps(self) -> List[Tuple[str, int]]:
        """What was tapped since the last frame. Only STOP counts however late it comes."""
        with self._lock:
            taps, self._taps = self._taps, []
        return [(button, i) for t, button, i in taps if button == "stop" or time.monotonic() - t < TAP_LIVES_S]

    def _show(self, state: dict, pictures: Iterable[Picture] = (), seen: Optional[Seen] = None) -> None:
        """Hand this to the server's threads."""
        with self._lock:
            self._state, self._pictures, self._seen = state, dict(pictures), seen

    # --- for the server's threads ---------------------------------------------------

    def tap(self, button: str, i: int) -> None:
        """Remember a tapped button for the next frame. i: which card, kind or line of the menu."""
        with self._lock:
            self._taps.append((time.monotonic(), button, i))

    def hold(self, keys: str) -> None:
        """The driving keys that are held now, some of "wasd"."""
        self._asked = time.monotonic()
        with self._lock:
            self._new_fingers += "".join(key for key in keys if key not in self._fingers)
            self._fingers, self._fingers_t = keys, time.monotonic()

    def state(self) -> dict:
        """What the page shows now."""
        self._asked = time.monotonic()
        with self._lock:
            return self._state

    def picture(self, name: str) -> Optional[bytes]:
        """A card's picture or the map; None when it is not shown any more."""
        with self._lock:
            return self._pictures.get(name)

    def live(self) -> Optional[bytes]:
        """The newest frame with the road and the lane center drawn on it, as a JPEG; None when there is none. It is only made
        when a phone asks, and waits so that there are at most PICTURE_FPS a second, however many phones ask."""
        with self._live_lock:
            wait = self._live[0] + 1 / PICTURE_FPS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            with self._lock:
                seen = self._seen
            self._live = (time.monotonic(), None if seen is None else _live_jpeg(seen))
            return self._live[1]

    def from_above(self) -> Optional[bytes]:
        """What the driver sees from above, as a JPEG; None when there is nothing."""
        with self._lock:
            seen = self._seen
        return None if seen is None else jpeg(view_from_above(seen.result, seen.birdseye, VIEW_SIZE), 70)


def _live_jpeg(seen: Seen) -> bytes:
    """The frame at the page's size, with the driver's road on it."""
    h, w = seen.frame.shape[:2]
    small = cv2.resize(seen.frame, PICTURE_SIZE, interpolation=cv2.INTER_AREA)
    small = draw_on(small, seen.result, (PICTURE_SIZE[0] / w, PICTURE_SIZE[1] / h))
    return jpeg(small, JPEG_QUALITY)


class _Server(ThreadingHTTPServer):
    daemon_threads = True               # a phone that is still connected does not keep the program open
    allow_reuse_address = False         # on Windows it would let two programs share one port
    phone: Phone


class _Handler(BaseHTTPRequestHandler):
    """The page at /<code>/, and under it its files, `state` (JSON), the pictures, and what is tapped and held (POST)."""

    protocol_version = "HTTP/1.1"       # the connection stays open, so STOP does not wait for a new one
    timeout = 20

    def _what(self) -> Optional[str]:
        """The part of the address after the code; None when the code is wrong."""
        code, _, what = self.path.lstrip("/").partition("/")
        return what if code == self.server.phone.code else None

    def _answer(self, status_code: int, body: Optional[bytes] = b"", kind: str = "text/plain", keep: bool = False, **headers) -> None:
        """Send one answer; body None: there is nothing to show now (503). keep: the phone may use it again."""
        if body is None:
            status_code, body = 503, b""
        self.send_response(status_code)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(body)),
                            "Cache-Control": "max-age=86400" if keep else "no-store", **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        for at in range(0, len(body), PIECE):
            self.wfile.write(body[at:at + PIECE])

    def do_GET(self) -> None:
        phone, what = self.server.phone, self._what()
        if what is None:
            self._answer(404)
        elif not what and not self.path.endswith("/"):
            self._answer(302, Location=f"/{phone.code}/")       # so that the page finds its files beside it
        elif what in FILES:
            name, kind = FILES[what]
            self._answer(200, (PAGE / name).read_bytes(), kind, keep=kind == "image/webp")
        elif what == "state":
            self._answer(200, json.dumps(phone.state()).encode(), "application/json")
        elif what == "live":
            self._answer(200, phone.live(), "image/jpeg")
        elif what == "above":
            self._answer(200, phone.from_above(), "image/jpeg")
        elif what.startswith("letters/") and what[8:] in phone.letters:
            self._answer(200, phone.letters[what[8:]], "image/png", keep=True)
        elif what.startswith("picture/"):
            self._answer(200, phone.picture(what[8:]), "image/jpeg", keep=True)
        else:
            self._answer(404)

    def do_POST(self) -> None:
        """tap/<button> or tap/<button>/<number>, and hold/<keys> ("-" when none is held)."""
        what = self._what() or ""
        tap, hold = re.fullmatch(r"tap/([a-z]+)(?:/(\d{1,4}))?", what), re.fullmatch(r"hold/([wasd]{1,4}|-)", what)
        if tap and tap[1] in BUTTONS:
            self.server.phone.tap(tap[1], int(tap[2] or 0))
            self._answer(200)
        elif hold:
            self.server.phone.hold(hold[1].strip("-"))
            self._answer(200)
        else:
            self._answer(404)

    def handle(self) -> None:
        """A phone that goes away in the middle of an answer is nothing to report."""
        try:
            super().handle()
        except ConnectionError:
            pass

    def log_message(self, *args) -> None:
        """No line in the terminal for each request."""
