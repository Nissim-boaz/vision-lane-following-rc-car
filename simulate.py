"""
The race broadcast window: watch the driver race on simulated tracks, or drive.

    python simulate.py                                  # the title screen: LIVE (the real car, with
                                                        # the default driver) or TRACKS (the simulator)
    python simulate.py --track white_board --params my_params.json
    python simulate.py --track "My favorite S"          # a saved track, by its title
    python simulate.py --track random:7 --record        # also save videos + CSV in output/
    python simulate.py --car                            # the real car (on the car's WiFi)
    python simulate.py --phone                          # any of these, with a page for the phone (sim/phone.py)

Keys: SPACE stop now, M auto/manual, W/S faster/slower (reverse below 0), A/D steer, R restart,
T track screen, V record, P pause, ESC menu.
With --measure-camera, for a camera that was mounted anew, C measures its angle, and the car
drives with that: put the car centred and straight on a long straight section, standing still,
and press C (one second). The lens is read from core/camera_lens.json (python -m
tools.lens_calibration measures it).
"""

from __future__ import annotations

import argparse
import json
import sys

from core.car_link import RTSP_URL, CarCamera, CarLink
from driver.params import CAR_PARAMS, load_params
from sim.params import read_sim_params
from sim.run import _fail
from sim.session import Session
from sim.track import TRACK_NAMES, load_track

FIRST_FRAME_WAIT_S = 5.0
RACE_S = 360.0      # a race in the window, unless --sim-params says otherwise: three laps of the white board (100 s
                    # each at the real car's speed), or one of the dark mat (300 s)


def main(argv=None) -> int:
    """Read the command line and open the window it asks for. Returns the exit code (2: a bad argument or file,
    or no video from the car). Files are read before the window opens, so a bad one ends the program at once.

        refuse arguments that do not go together
        load the driver's parameters; in the simulator, also check the track and the simulator's settings
        --phone: serve the phone's page for as long as the window is open
        no --car:
            --track given: the race window, straight on that track
            else: the title screen, whose LIVE opens the real car with CAR_PARAMS, not with --params
        --car: wait for the car's first picture, then drive it in the window
    """
    ap = argparse.ArgumentParser(description="Race broadcast window (simulator or the real car).")
    ap.add_argument("--car", action="store_true", help="drive the real car (camera and commands over its WiFi)")
    ap.add_argument("--measure-camera", action="store_true",
                    help="with --car: the camera was mounted anew; key C measures its angle")
    ap.add_argument("--track", default=None,
                    help=f"{TRACK_NAMES}, a saved track's title or a .json file (default: the title screen)")
    ap.add_argument("--params", default=str(CAR_PARAMS),
                    help=f"driver parameters JSON (default: params/{CAR_PARAMS.name}, on the car and in the simulator)")
    ap.add_argument("--sim-params", default=None, help="simulator parameters JSON, on top of the track's own")
    ap.add_argument("--seed", type=int, default=None, help="seed for the randomness (default 0)")
    ap.add_argument("--record", action="store_true", help="save original video, overlay video and CSV")
    ap.add_argument("--out-dir", default="output", help="where recordings go (default: output)")
    ap.add_argument("--phone", action="store_true",
                    help="also serve a page for a phone on the same network: the picture, the laps, START and STOP")
    args = ap.parse_args(argv)

    if args.car and (args.track is not None or args.seed is not None or args.sim_params is not None):
        return _fail("--car drives the real car; --track, --seed and --sim-params are for the simulator")
    if args.measure_camera and not args.car:
        return _fail("--measure-camera is for the real car's camera: add --car")
    seed = args.seed if args.seed is not None else 0
    if seed < 0:
        return _fail(f"--seed must be 0 or more, got {seed}")
    sim = None
    try:
        params = load_params(args.params)
        if not args.car:
            if args.track is not None:
                load_track(args.track)
            # once, here: a bad file ends the program now, not when a track opens
            sim = {"race_seconds": RACE_S, **(read_sim_params(args.sim_params) if args.sim_params is not None else {})}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return _fail(str(exc))

    if not args.phone:
        return _open(args, params, sim, seed)
    from sim.phone import Phone
    with Phone() as phone:
        print(f"On the phone: {phone.url or 'turn on Mobile hotspot in Windows, and connect the phone to it'}")
        return _open(args, params, sim, seed, phone)


def _open(args, params, sim, seed: int, phone=None) -> int:
    """Open the window that the checked command line asks for; returns the exit code. sim: the simulator's settings;
    phone: the page (sim.phone.Phone) that shows the drive too."""
    from sim import broadcast                     # pygame only when the window opens
    from sim.car_session import CarSession, lens_for_car
    from sim.laps import LapWatch

    def car_session(camera, params, lens, note, measure_camera=False):
        """The window's session on the real car: starts the link that sends commands, and closes it again if
        the session cannot be made. note: a first line to show on the window."""
        link = CarLink().start()
        try:
            session = CarSession(camera, link, params, args.out_dir, args.record, lens=lens, count_laps=LapWatch,
                                 measure_camera=measure_camera)
            if note:
                session.show(note)
            return session
        except BaseException:
            link.close()
            raise

    if not args.car:
        from sim.picker import TrackPicker

        def make_session(name: str) -> Session:
            """A simulator session on the track of this name, with the command line's settings."""
            return Session(name, sim, params, seed, args.out_dir, args.record)

        if args.track is not None:
            broadcast.run_app(make_session, TrackPicker(), session=make_session(args.track), phone=phone)
            return 0
        from sim.title import LiveCar, Title

        def live_session(camera) -> CarSession:
            """The real car, always with the default driver: --params is for the simulator here (and
            for --car), so the window says which file drives."""
            lens, note = lens_for_car()
            return car_session(camera, load_params(CAR_PARAMS), lens, note or f"Driver: {CAR_PARAMS.stem}")

        broadcast.run_app(make_session, TrackPicker(), title=Title(LiveCar(CarCamera, live_session)), phone=phone)
        return 0

    lens, lens_note = lens_for_car()
    if lens_note:
        print(lens_note)
    camera = CarCamera().start()
    try:
        if not camera.wait_first(FIRST_FRAME_WAIT_S):
            return _fail(f"no video from {RTSP_URL}. Is the computer on the car's WiFi?")
        broadcast.run_window(car_session(camera, params, lens, lens_note, args.measure_camera), phone=phone)
    finally:
        camera.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
