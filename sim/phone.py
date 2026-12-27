"""
A page for the phone: the live picture, the laps, and START and STOP.

    python simulate.py --phone            # then scan the code in the window's corner

The program serves the page itself, with Python's own web server. The phone has to be on a network with
the computer. The car's WiFi takes one device only, so with the real car that is the computer's own hotspot, or a cable.
The page only presses the window's keys: the window's loop calls Phone.update once a frame, and that is where a button is
carried out, so the car obeys the phone exactly as it obeys the keyboard, with the same safety rules.

The address ends with a number that is new each time, so that nobody else on the network drives the car by chance.
"""

from __future__ import annotations

import json
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.car_link import CAR_IP
from driver.overlay import draw_on
from sim.session import Action

PAGE = Path(__file__).with_name("phone.html")
PORT = 8000
HOTSPOT_IP = "192.168.137.1"         # what Windows calls itself on its mobile hotspot
BUTTONS = ("start", "stop", "restart", "record")
PICTURE_SIZE = (640, 360)
PICTURE_FPS = 8.0           # the pictures share the WiFi card with the car's own video, so they are few and small
JPEG_QUALITY = 55
SEEN_S = 10.0               # a phone that asked for something this recently is connected
TAP_LIVES_S = 1.0           # a tap that waited longer (the window was busy) is dropped: the car must not start late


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


def press(session, button: str) -> None:
    """Carry out one of the page's buttons with the actions of the keys.

        start, stop, restart: leave the menu first, where the other keys do nothing
        stop: like SPACE
        start: nothing without the car's video; a new race if this one is over; end the pause; then Auto
    """
    if button == "record":
        session.handle(Action.TOGGLE_RECORD)
        return
    if session.menu_open:
        session.handle(Action.TOGGLE_MENU)
    if button == "stop":
        session.handle(Action.EMERGENCY_STOP)
    elif button == "restart":
        session.handle(Action.RESTART)
    elif button == "start" and (session.has_track or not session.no_video):
        if session.has_track and session.race_over:
            session.handle(Action.RESTART)
        if session.paused:
            session.handle(Action.TOGGLE_PAUSE)
        if session.mode == "manual":
            session.handle(Action.TOGGLE_MODE)


def status(session) -> str:
    """What the car is doing, in a few words."""
    if not session.has_track and session.no_video:
        return "No video from the car"
    if session.has_track and session.race_over:
        return "Race over"
    if session.menu_open or session.paused:
        return "Paused"
    if session.has_track and session.seconds_to_put_back is not None:
        return "Off the road"
    if session.mode == "auto":
        return "Driving"
    return "Driven by hand" if session.wanted.speed != 0 else "Stopped"


def state_of(session) -> dict:
    """What the page shows besides the picture. session None: the title or the track screen is open."""
    if session is None:
        return {"ready": False, "status": "Choose a track or LIVE on the computer"}
    if session.has_track:
        times = session.race.lap_times
        laps, last, best = session.race.laps, times[-1] if times else None, session.best_lap
    else:
        counted = session.laps
        laps, last, best = (counted.laps, counted.last_s, counted.best_s) if counted is not None else (None, None, None)
    return {"ready": True, "status": status(session), "driving": status(session) == "Driving",
            "laps": laps, "last": last, "best": best, "recording": session.recording,
            "wheel": round(session.wanted.wheel), "speed": round(session.wanted.speed)}


class Phone:
    """The page's server. Its threads answer the phone; only update, which the window's loop calls, touches the session."""

    def __init__(self, port: int = PORT, host: str = ""):
        """Open the server on this port, or on a free one when it is taken. host "" answers the whole network."""
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self._lock = threading.Lock()
        self._state = state_of(None)
        self._step = None                                       # the newest frame and what the driver made of it
        self._taps: List[Tuple[float, str]] = []
        self._seen = -SEEN_S
        self._picture_lock = threading.Lock()
        self._picture: Tuple[float, Optional[bytes]] = (0.0, None)      # when it was made, and the JPEG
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
        return time.monotonic() - self._seen < SEEN_S

    def update(self, session) -> None:
        """Once a frame: carry out the buttons that were tapped, and take over what the page shows next.
        session None: there is nothing to drive, and the taps are dropped."""
        with self._lock:
            taps, self._taps = self._taps, []
        if session is not None:
            for t, button in taps:
                if button == "stop" or time.monotonic() - t < TAP_LIVES_S:
                    press(session, button)
        state, last = state_of(session), session.last if session is not None else None
        step = (last.frame, last.result) if last is not None else None
        with self._lock:
            self._state, self._step = state, step

    # --- for the server's threads ---------------------------------------------------

    def tap(self, button: str) -> bool:
        """Remember a tapped button for the next update; False when there is nothing to drive."""
        with self._lock:
            if self._state["ready"]:
                self._taps.append((time.monotonic(), button))
            return self._state["ready"]

    def state(self) -> dict:
        """What the page shows now."""
        self._seen = time.monotonic()
        with self._lock:
            return self._state

    def picture(self) -> Optional[bytes]:
        """The newest picture with the driver's lane on it, as a JPEG; None when there is none. It is only made when a phone
        asks, and waits so that there are at most PICTURE_FPS a second, however many phones ask."""
        with self._picture_lock:
            wait = self._picture[0] + 1 / PICTURE_FPS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            with self._lock:
                step = self._step
            self._picture = (time.monotonic(), None if step is None else _jpeg(*step))
            return self._picture[1]


def _jpeg(frame: np.ndarray, result) -> bytes:
    """The frame at the page's size, with the road and the lane center drawn on it."""
    small = cv2.resize(frame, PICTURE_SIZE, interpolation=cv2.INTER_AREA)
    draw_on(small, result, (PICTURE_SIZE[0] / frame.shape[1], PICTURE_SIZE[1] / frame.shape[0]))
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


class _Server(ThreadingHTTPServer):
    daemon_threads = True               # a phone that is still connected does not keep the program open
    allow_reuse_address = False         # on Windows it would let two programs share one port
    phone: Phone


class _Handler(BaseHTTPRequestHandler):
    """The page at /<code>, and under it: state (JSON), picture (JPEG), and the buttons (POST)."""

    protocol_version = "HTTP/1.1"       # the connection stays open, so STOP does not wait for a new one
    timeout = 20

    def _what(self) -> Optional[str]:
        """The part of the address after the code; None when the code is wrong."""
        code, _, what = self.path.strip("/").partition("/")
        return what if code == self.server.phone.code else None

    def _answer(self, status_code: int, body: bytes = b"", kind: str = "text/plain") -> None:
        """Send one answer, which the phone must not keep."""
        self.send_response(status_code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        phone, what = self.server.phone, self._what()
        if what == "":
            self._answer(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif what == "state":
            self._answer(200, json.dumps(phone.state()).encode(), "application/json")
        elif what == "picture":
            picture = phone.picture()
            self._answer(200, picture, "image/jpeg") if picture else self._answer(503)
        else:
            self._answer(404)

    def do_POST(self) -> None:
        what = self._what()
        if what not in BUTTONS:
            self._answer(404)
        else:
            self._answer(200 if self.server.phone.tap(what) else 409)

    def handle(self) -> None:
        """A phone that goes away in the middle of an answer is nothing to report."""
        try:
            super().handle()
        except ConnectionError:
            pass

    def log_message(self, *args) -> None:
        """No line in the terminal for each request."""
