"""
The title screen, without drawing it: the start lights, the two choices (LIVE, the real car, and
TRACKS, the simulator), and the wait for the real car's first picture.

The window (sim/title_view.py) turns keys and clicks into calls on this object and draws what it
holds, like the track screen's sim/picker.py, so all of it can be tested without a screen.

LIVE always drives with the default driver (driver.params.CAR_PARAMS). To drive the car with other
settings there is `python simulate.py --car --params ...`.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, NamedTuple, Optional

LIGHTS = 5
LIGHT_S = 0.26          # from one start light to the next
HOLD_S = 0.5            # all of them on
FIRST_PICTURE_S = 5.0   # the car's video starts within about 2 s when it is there at all


class Choice(NamedTuple):
    key: str
    name: str
    about: str


CHOICES = (Choice("live", "LIVE", "Drive the real car"), Choice("tracks", "TRACKS", "Race in the simulator"))
NO_PICTURE = "No picture from the car. Connect this computer to the car's WiFi and try again."


class LiveCar:
    """Opens the real car while the title screen goes on: its camera first, and with the first picture
    its session (make_session(camera): the link that sends commands starts only there)."""

    def __init__(self, make_camera: Callable, make_session: Callable, wait_s: float = FIRST_PICTURE_S,
                 clock: Callable[[], float] = time.monotonic):
        self._make_camera, self._make_session = make_camera, make_session
        self._wait_s, self._clock = wait_s, clock
        self._camera = None                     # while its first picture is waited for
        self._driving = None                    # the camera of the session that was given
        self._closing: Optional[threading.Thread] = None
        self._since = 0.0
        self.error: Optional[str] = None

    @property
    def waiting(self) -> bool:
        return self._camera is not None

    def open(self) -> None:
        """Start the car's camera and the wait for its first picture, unless already waiting."""
        if not self.waiting:
            self._end_closing()                 # never two streams from the car at once
            self.error, self._since = None, self._clock()
            self._camera = self._make_camera().start()

    def poll(self):
        """The car's session once its first picture is here, else None. After wait_s without one the
        camera is closed and error says so."""
        if not self.waiting:
            return None
        if self._camera.latest() is not None:
            camera, self._camera = self._camera, None
            try:
                session = self._make_session(camera)
                self._driving = camera
                return session
            except Exception as exc:            # noqa: BLE001  a file that cannot be read: the title says so
                camera.close()
                self.error = f"The car's window could not open: {exc}"
        elif self._clock() - self._since > self._wait_s:
            self.close()
            self.error = NO_PICTURE
        return None

    def close(self) -> None:
        """Stop waiting, or end the camera of a session that is over. In the background: a stream that
        does not open holds its camera for up to 2 s, and the title would stand still."""
        camera, self._camera, self._driving = self._camera or self._driving, None, None
        if camera is not None:
            self._end_closing()
            self._closing = threading.Thread(target=camera.close, name="car-camera-close", daemon=True)
            self._closing.start()

    def end(self) -> None:
        """close(), and wait until it is done (the program ends)."""
        self.close()
        self._end_closing()

    def _end_closing(self) -> None:
        """Wait for a camera that is being closed."""
        closing, self._closing = self._closing, None
        if closing is not None:
            closing.join()


class Title:
    def __init__(self, live: Optional[LiveCar] = None):
        """live: opens the real car; without it LIVE only says how to drive it."""
        self.live = live
        self.selected = 0
        self.message: Optional[str] = None
        self.chosen: Optional[str] = None       # "tracks" for the window; LIVE comes as a session (poll_car)
        self.lights = 0                         # how many start lights are on
        self._light_t = 0.0                     # since the last one went on
        self.run_s: Optional[float] = None      # since the lights went out; None while they are on

    # --- the start lights -------------------------------------------------------------

    def update(self, dt: float, built: float) -> None:
        """Move on by dt seconds. The lights go on one by one while the picture behind the title is
        built (built: 0 to 1), so the wait for it is the start."""
        if self.run_s is not None:
            self.run_s += dt
            return
        self._light_t += dt
        if self.lights < LIGHTS:
            if self._light_t >= LIGHT_S and built >= (self.lights + 1) / LIGHTS - 1e-9:
                self.lights += 1
                self._light_t = 0.0
        elif self._light_t >= HOLD_S:
            self.go()

    def go(self) -> None:
        """Lights out."""
        self.lights = 0
        if self.run_s is None:
            self.run_s = 0.0

    # --- the choices ------------------------------------------------------------------

    @property
    def waiting(self) -> bool:
        """The car was chosen, and its first picture is not here yet."""
        return self.live is not None and self.live.waiting

    def select(self, i: int) -> None:
        """Select choice i (it wraps around), not while the car is waited for."""
        if not self.waiting:
            self.selected = int(i) % len(CHOICES)

    def move(self, step: int) -> None:
        """An arrow key: end the start lights and select the choice step further on."""
        self.go()
        if not self.waiting:
            self.message = None
            self.select(self.selected + step)

    def choose(self) -> None:
        """Take the selected choice: TRACKS sets chosen, LIVE starts opening the car."""
        self.go()
        if self.waiting:
            return
        self.message = None
        if CHOICES[self.selected].key == "tracks":
            self.chosen = "tracks"
        elif self.live is None:
            self.message = "The real car cannot be driven from here: python simulate.py --car"
        else:
            self.live.open()

    def back(self) -> bool:
        """ESC: stop waiting for the car; True when there was nothing to stop (the window closes)."""
        if self.waiting:
            self.live.close()
            return False
        return True

    def poll_car(self):
        """The car's session when it is ready (once), else None."""
        if not self.waiting:
            return None
        session = self.live.poll()
        self.message = self.live.error or self.message
        return session

    def close(self) -> None:
        """Before the program ends: close the car's camera and wait for it."""
        if self.live is not None:
            self.live.end()
