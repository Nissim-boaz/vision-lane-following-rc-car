"""
The broadcast window's session on the real car: the car's camera instead of the
simulated one, and the commands go to the car instead of to the car model.

It has the attribute names the window reads from a simulator Session (mode,
last, wanted, menu, pause, recording), without a track: no map. Its laps are
counted by the car's own camera (sim/laps.py). The car only moves after a key
press, and stops whenever the program is not looking (pause, menu, old video,
quit).

    session = CarSession(CarCamera().start(), CarLink().start(), count_laps=LapWatch)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import cv2
import numpy as np

from core import car_specs
from core.controls import WHEEL_CENTER, Command
from core.lens import LENS_PATH, Lens, load_lens
from driver.camera import CAR_MOUNT, car_calibration, save_camera
from driver.mount import MountCalibration, road_points
from driver.driver import Driver, DriveResult
from driver.params import Params
from driver.recording import BackgroundRecorder, Recorder
from driver.road_view import RoadView
from sim.params import SimParams
from sim.session import MAIN_MENU, Action, Held, ManualControl

CAR_MENU_ITEMS = ("Resume", "Restart", "Quit")
WINDOW_FPS = 30.0       # with no new frame the window's loop waits 1/30 s between two ticks (17-21 a second
                        # with the drawing, 2026-12-23); a new frame wakes it at once (wait_frame)
RECORD_FPS = 30.0       # the frame rate a recording is opened with; closed, each picture has its own time (core/mp4.py).
                        # Converting it, ffmpeg drops pictures that come faster than this rate for a while: with 20 it
                        # lost 457 of the 2550 of run 20261225_134705, with 30 none, in none of five recordings
LONG_OUTAGE_S = 2.0     # no video for this long ends Auto: someone may be walking to the car
_MENU_ACTIONS = {Action.TOGGLE_MENU, Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT, Action.QUIT}
NOTICE_S = 4.0          # how long a notice stays on the window
RATE_S = 2.0            # the frames the driver gets are counted over this long
BATTERY_MEAN_S = 10.0   # the battery shown is about the mean of this long: what the driver learns of it goes up and down
                        # with the turns, and in 12 recorded drives (2026-12-24/25) the icon changed up to 9 times in one
                        # of a minute; steadied so, at most three times, and in all but one drive only downward
SLOW_FPS = 15.0         # fewer a second and the window says so: the drives of 2026-12-22/23 had 15, slower was never tried


def lens_for_car(path: Union[str, Path] = LENS_PATH) -> Tuple[Optional[Lens], Optional[str]]:
    """The measured lens and, when there is none to use, a line saying why."""
    try:
        lens = load_lens(path)
    except ValueError as exc:
        return None, f"Lens file not used ({exc}): the picture is not corrected"
    if lens is None:
        return None, "No lens file: the picture is not corrected (python -m tools.lens_calibration)"
    return lens, None


@dataclass
class CarStep:
    index: int              # frames driven on since the start (or restart)
    t: float                # when the frame was taken, seconds since the start
    frame: np.ndarray
    result: DriveResult


class CarSession:
    has_track = False
    fps = WINDOW_FPS
    menu_items = CAR_MENU_ITEMS

    def __init__(self, camera, link, params: Optional[Params] = None, out_dir: str = "output",
                 record: bool = False, clock: Callable[[], float] = time.monotonic,
                 lens: Optional[Lens] = None, count_laps: Optional[Callable] = None, measure_camera: bool = False):
        """count_laps: makes the lap counter from the driver's Params and Calibration (sim.laps.LapWatch).
        measure_camera: the camera was mounted anew, and key C measures its angle; else C does nothing."""
        self.camera, self.link = camera, link
        self.lens = lens                    # the measured lens (None: a pinhole, as before)
        self.mount = CAR_MOUNT              # the camera's pitch, yaw and lean
        self.measure_camera = measure_camera
        self._notice: Optional[str] = None
        self._notice_until = 0.0
        self.params = params or Params()
        self.out_dir = out_dir
        self._clock = clock
        self.mode = "manual"
        self.paused = self.menu_open = self.quit = False
        self.want_title = False         # the window goes back to the title screen it came from
        self.menu_index = 0
        self.show_view = False          # the window draws the driver's bird's-eye inset
        self._want_record = record
        self._recorder: Optional[BackgroundRecorder] = None
        self._rec_size = None
        self.battery: Optional[float] = None    # what the battery is worth (SpeedHold.battery), a mean of the last seconds
        self._battery_t = 0.0
        self.lap_watch = None
        if count_laps is not None:
            try:
                self.lap_watch = count_laps(self.params, car_calibration(self.mount, self.lens))
            except Exception as exc:            # noqa: BLE001  the car drives without its laps counted
                print(f"No lap count: {exc}")
        self._reset()

    def _reset(self) -> None:
        """A new drive (at the start and on restart): a new driver without memory."""
        self.driver = Driver(self.params, "car")
        self.driver.set_calibration(car_calibration(self.mount, self.lens))
        self.manual = ManualControl(SimParams())
        self.last: Optional[CarStep] = None
        self._driven: deque = deque()   # (time, camera's index) of the frames of the last RATE_S in Auto
        self._slow_said = False
        self.wanted = Command.stop()
        self._w_blocked = False         # after SPACE, W counts only once it was released
        self._start = self._clock()
        self._seen: Optional[int] = None
        self._count = 0
        self._calibration: Optional[MountCalibration] = None    # C: a second of frames
        if self.lap_watch is not None:
            self.lap_watch.reset()

    # --- state read by the window ---------------------------------------------

    @property
    def notice(self) -> Optional[str]:
        """A line for the window (a calibration's result), for a few seconds."""
        return self._notice if self._clock() < self._notice_until else None

    def show(self, text: str, seconds: float = NOTICE_S) -> None:
        """Put a notice on the window for this many seconds."""
        self._notice, self._notice_until = text, self._clock() + seconds

    @property
    def recording(self) -> bool:
        """Recording was asked for (its files open with the next frame) or is running."""
        return self._want_record or self._recorder is not None

    @property
    def laps(self):
        """The laps of this drive (sim.laps.LapState), None when nothing counts them."""
        return self.lap_watch.state if self.lap_watch is not None and self.lap_watch.error is None else None

    @property
    def clock(self) -> float:
        """Seconds since the start (or the last restart)."""
        return self._clock() - self._start

    @property
    def video_age(self) -> Optional[float]:
        """Seconds since the newest frame was taken; None before the first frame."""
        frame = self.camera.latest()
        return None if frame is None else self._clock() - frame.t

    @property
    def no_video(self) -> bool:
        """No frame yet, or the newest one is older than memory_timeout_s."""
        age = self.video_age
        return age is None or age > self.params.memory_timeout_s

    @property
    def driver_drives(self) -> bool:
        """The car runs the driver's own commands now."""
        return self.mode == "auto" and not self._held_still

    @property
    def _held_still(self) -> bool:
        """The car must stand now, in Manual too: pause, menu, no video, or the camera is being looked at."""
        return self.paused or self.menu_open or self.no_video or self._calibration is not None

    @property
    def frame_waiting(self) -> bool:
        """The camera has a newer frame than the last one the driver saw."""
        frame = self.camera.latest()
        return frame is not None and frame.index != self._seen

    # --- one window frame -----------------------------------------------------------

    def wait_frame(self, seconds: float) -> bool:
        """Wait for a frame the driver has not seen, at most this long."""
        return self.camera.wait_newer(self._seen, seconds)

    def tick(self, held: Held) -> Optional[CarStep]:
        """Drive on the newest frame if it is new, and send the command. Returns the
        new frame's step, or None when there was no new frame.

            a new frame: driver.step on it, without drawing
            Auto and no video for LONG_OUTAGE_S: go to Manual, at rest
            after SPACE: W does not count until it was released
            key C's look is running: give it this frame
            the car must stand: stop
            Manual: the held keys
            Auto: the driver's last command
            send the command and tell the driver what ran
            a new frame: draw the overlay, watch the frame rate, record, count laps, note the battery

        Sending comes before all the work that the command does not wait for.
        """
        frame = self.camera.latest()
        step = None
        if frame is not None and frame.index != self._seen:
            self._seen = frame.index
            t = frame.t - self._start
            step = CarStep(self._count, t, frame.image, self.driver.step(frame.image, t, draw=False))
            self._count += 1
            self.last = step
        age = self.video_age
        if self.mode == "auto" and age is not None and age > LONG_OUTAGE_S:
            self._to_manual_at_rest()
        if self._w_blocked:
            self._w_blocked = held.faster
            held = replace(held, faster=False)
        if self._calibration is not None:
            self._calibrate_step(step)
        if self._held_still:
            self.wanted = Command.stop()
        elif self.mode == "manual":
            m = self.manual.update(held)
            self.wanted = Command(m.wheel, m.speed)
        else:
            self.wanted = self.last.result.command if self.last is not None else Command.stop()
        self.link.send(self.wanted)
        self.driver.ran(self.wanted)                 # its memory of the path moves by what really ran
        if step is not None:
            step.result = self.driver.drawn(step.result)     # only now: the command does not wait for the drawing
            self._watch_rate(frame.t, frame.index)
            if self.recording:
                self._record(step)
            self._count_laps(step)
            if self.driver.speed_hold is not None and self.driver.speed_hold.battery is not None:
                self._feel_battery(frame.t, self.driver.speed_hold.battery)
        return step

    def _feel_battery(self, t: float, worth: float) -> None:
        """Move the shown battery toward what it is worth at frame time t (s), as a running mean over about
        BATTERY_MEAN_S."""
        part = 1.0 if self.battery is None else min(1.0, max(0.0, t - self._battery_t) / BATTERY_MEAN_S)
        self.battery = worth if self.battery is None else self.battery + part * (worth - self.battery)
        self._battery_t = t

    def _count_laps(self, step: CarStep) -> None:
        """Give the lap counter this frame, and print each lap it counted."""
        if self.lap_watch is None:
            return
        before, result = self.lap_watch.state, step.result
        self.lap_watch.offer(step.t, result.bev, result.yaw_deg, result.way_cm, self.driver_drives or self.wanted.speed != 0)
        now = self.lap_watch.state
        if now.laps > before.laps:
            print(f"[{time.strftime('%H:%M:%S')}] lap {now.laps}: {now.last_s:.1f} s (best {now.best_s:.1f} s)")

    def _watch_rate(self, t: float, index: int) -> None:
        """Say once in a drive that the driver gets too few frames, and whether the computer or the
        video is the slow one. On battery its step takes twice as long, and nothing showed it."""
        seen = self._driven
        if seen and t - seen[-1][0] > self.params.memory_timeout_s:
            seen.clear()                                 # the video was gone (no_video): not a slow one
        if not self.driver_drives:
            seen.clear()
            return
        seen.append((t, index))
        while len(seen) > 1 and t - seen[1][0] >= RATE_S:
            seen.popleft()
        span = t - seen[0][0]
        if self._slow_said or self.notice is not None or span < RATE_S or (len(seen) - 1) / span >= SLOW_FPS:
            return
        self._slow_said = True
        driven, sent = (len(seen) - 1) / span, (index - seen[0][1]) / span
        if sent >= SLOW_FPS:
            self.show(f"Slow computer: {driven:.0f} of the camera's {sent:.0f} frames a second. Plug it in, close programs")
        else:
            self.show(f"Slow video: {sent:.0f} frames a second. Bring the computer closer to the car")
        print(f"[{time.strftime('%H:%M:%S')}] {self.notice}")

    # --- C: the camera's angle ---------------------------------------------------------

    def _no_look(self, why: str) -> None:
        """Say why key C's look did not happen or failed."""
        self.show(f"Not calibrated: {why}")

    def _start_calibration(self) -> None:
        """Key C: begin a look at the camera's angle, only for a camera that was mounted anew (measure_camera), with
        video, and with a car that stands in Manual."""
        if not self.measure_camera:
            return
        if self.no_video:
            self._no_look("no video from the car")
        elif self.mode != "manual" or self.wanted.speed != 0:
            self._no_look("stop the car first (Manual, standing still)")
        elif self._calibration is None:
            # frames arriving within the camera's delay were taken before the key
            self._calibration = MountCalibration(self.driver.birdseye, self.params, self.lens, self.mount,
                                                 start=self.clock + car_specs.CAMERA_DELAY_S)
            self.show("Calibrating: keep the car still", seconds=1.5)

    def _calibrate_step(self, step: Optional[CarStep]) -> None:
        """One window frame of key C's look (driver/mount.py); step is None without a new camera frame.

            no video: give up and say so
            no new frame: wait
            add the road's points of this frame, until the look has enough time
            failed: say why
            else the driver, its forgotten memory, the lap counter and the recording all get the new mount
        """
        cal = self._calibration
        if self.no_video:
            self._calibration = None
            self._no_look("the video stopped")
            print(f"[{time.strftime('%H:%M:%S')}] {self.notice}")
            return
        if step is None:
            return
        cal.add(road_points(step.frame, self.driver.birdseye, self.params), step.t)
        if not cal.done(step.t):
            return
        self._calibration = None
        result = cal.result()
        if result.ok:
            print(f"[{time.strftime('%H:%M:%S')}] C saw the horizon at row {result.mount.horizon_row:.1f}, "
                  f"yaw {result.mount.yaw_deg:+.2f} deg")
        if not result.ok:
            self._no_look(result.reason)
        else:
            self.mount = result.mount
            calibration = car_calibration(self.mount, self.lens)
            self.driver.set_calibration(calibration)
            self.driver.forget_motion(Command.stop())        # its memory was seen through the old view
            if self.lap_watch is not None:
                self.lap_watch.set_calibration(calibration)
            self._save_camera()
            self.show(result.reason)
        print(f"[{time.strftime('%H:%M:%S')}] {self.notice} (the car drives with horizon row {self.mount.horizon_row:.1f}, "
              f"yaw {self.mount.yaw_deg:+.2f} deg)")

    def _save_camera(self) -> None:
        """The camera next to the recording (car_X_camera.json), for its replays."""
        if self._recorder is not None:
            save_camera(Path(self.out_dir) / f"{self._rec_stem}_camera.json", self.mount, self.lens)

    def _to_manual_at_rest(self) -> None:
        """Manual with speed 0 and straight wheels, so that the car moves again only after a key."""
        self.mode = "manual"
        self.manual.speed, self.manual.wheel = 0.0, float(WHEEL_CENTER)

    # --- recording ------------------------------------------------------------------

    def _record(self, step: CarStep) -> None:
        """Write this frame and the command that was sent to the recording.

            the recorder failed: end the recording
            the first frame: open one under a new name, and save the camera beside it
            the stream's size changed: resize the picture and the overlay's points to the recording's size
        """
        if self._recorder is not None and self._recorder.error is not None:
            self._end_recording()           # REC off: nothing is being saved
            return
        h, w = step.frame.shape[:2]
        if self._recorder is None:
            base = f"car_{time.strftime('%Y%m%d_%H%M%S')}"
            stem, n = base, 1
            while (Path(self.out_dir) / f"{stem}.csv").exists():   # never overwrite a recording
                n += 1
                stem = f"{base}_{n}"
            self._recorder = BackgroundRecorder(
                Recorder(self.out_dir, stem, RECORD_FPS, (w, h), original=True))
            self._rec_size = (w, h)
            self._rec_stem = stem
            self._save_camera()
        result = replace(step.result, command=self.wanted)
        image = step.frame
        if (w, h) != self._rec_size:                 # the stream changed size: keep the recording's
            rw, rh = self._rec_size
            image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
            k = np.array([rw / w, rh / h])
            dots = {name: getattr(result, name) for name in ("target_image", "far_image", "uturn_image")}
            dots = {name: None if at is None else tuple(float(v) for v in np.array(at) * k) for name, at in dots.items()}
            road = None if result.road is None else RoadView(result.road.left * k, result.road.right * k, result.road.center * k)
            result = replace(result, center_image=result.center_image * k, road=road, **dots)
        self._recorder.write(image, result, step.t, step.index)

    def _stop_recording(self) -> None:
        """Ask for no recording and close the running one; raises what closing it raises."""
        self._want_record = False
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.close()

    def _end_recording(self) -> None:
        """Stop the recording during a drive: one that failed is said on the window, and the
        drive goes on."""
        try:
            self._stop_recording()
        except Exception as exc:            # noqa: BLE001  the files, not the car
            self.show(f"Recording failed: {exc}")

    def close(self) -> None:
        """Before the window goes away: stop the car (first), and finish the recording."""
        try:
            self.link.close()
        finally:
            try:
                self._stop_recording()
            finally:
                if self.lap_watch is not None:
                    self.lap_watch.close()

    # --- actions ---------------------------------------------------------------------

    def handle(self, action: Action) -> None:
        """Carry out one action of a key or a click. Whatever interrupts a drive leaves the car in Manual at
        rest.

            menu open: only the menu's keys and Quit count; closed: the menu's arrows and Enter do nothing
            Auto to Manual: the keys take over from the driver's last command
            Manual to Auto: the driver forgets its motion, and the frame rate is watched anew
            emergency stop: Manual at rest, W blocked until released, stop sent at once
            restart: end the recording, a new driver, Manual, stop
            leaving pause or the menu: Manual at rest
            a chosen menu item: Manual at rest, then do it; Main menu and Quit stop the car at once
        """
        if self.menu_open and action not in _MENU_ACTIONS:
            return
        if not self.menu_open and action in (Action.MENU_UP, Action.MENU_DOWN, Action.MENU_SELECT):
            return
        if action == Action.TOGGLE_MODE:
            if self.mode == "auto":
                self.manual.start_from(self.last.result.command if self.last else Command.stop())
                self.mode = "manual"
            else:
                self.driver.forget_motion(self.wanted)
                self.mode = "auto"
                self._driven.clear()
                self._slow_said = False
                if self.measure_camera and self.mount == CAR_MOUNT:     # not measured yet (it drives all the same)
                    self.show("Camera angle not measured: stop and press C")
        elif action == Action.EMERGENCY_STOP:
            self._to_manual_at_rest()
            self._w_blocked = True
            self.link.stop()
        elif action == Action.RESTART:
            self._end_recording()
            self.paused = self.menu_open = False
            self._reset()
            self.mode = "manual"
            self.link.stop()
        elif action == Action.TOGGLE_RECORD:
            if self.recording:
                self._end_recording()
            else:
                self._want_record = True
        elif action == Action.TOGGLE_VIEW:
            self.show_view = not self.show_view
        elif action == Action.CALIBRATE:
            self._start_calibration()
        elif action == Action.TOGGLE_PAUSE:
            self.paused = not self.paused
            if not self.paused:
                self._to_manual_at_rest()
        elif action == Action.TOGGLE_MENU:
            self.menu_open = not self.menu_open
            self.menu_index = 0
            if not self.menu_open:
                self._to_manual_at_rest()
        elif action == Action.MENU_UP:
            self.menu_index = (self.menu_index - 1) % len(self.menu_items)
        elif action == Action.MENU_DOWN:
            self.menu_index = (self.menu_index + 1) % len(self.menu_items)
        elif action == Action.MENU_SELECT:
            item = self.menu_items[self.menu_index]
            self.menu_open = False
            self._to_manual_at_rest()
            if item == "Resume":
                self.paused = False
            elif item == "Restart":
                self.handle(Action.RESTART)
            elif item == MAIN_MENU:
                self.want_title = True
                self.close()                    # the car stops now, not when the title is drawn
            elif item == "Quit":
                self.handle(Action.QUIT)
        elif action == Action.QUIT:
            self.quit = True
            self.close()
        # TRACKS and PUSH are the simulator's: here they do nothing
