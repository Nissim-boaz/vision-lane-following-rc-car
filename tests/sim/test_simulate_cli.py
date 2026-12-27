import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[2]


def run(*a):
    env = {"SDL_VIDEODRIVER": "dummy", **__import__("os").environ}
    return subprocess.run([sys.executable, "simulate.py", *a], cwd=ROOT, capture_output=True, text=True, env=env)


def test_bad_inputs_are_clean_errors(tmp_path):
    (tmp_path / "p.json").write_text('{"stear_gain": 1}')
    for args, word in ((["--track", "moon"], "moon"), (["--seed", "-1"], "seed"),
                       (["--params", str(tmp_path / "p.json")], "stear_gain")):
        res = run(*args)
        assert res.returncode == 2 and word in res.stderr and "Traceback" not in res.stderr, (args, res.stderr)


def test_car_with_simulator_options_is_an_error():
    res = run("--car", "--track", "oval")
    assert res.returncode == 2 and "for the simulator" in res.stderr and "Traceback" not in res.stderr
    res = run("--measure-camera")
    assert res.returncode == 2 and "add --car" in res.stderr and "Traceback" not in res.stderr


def test_car_without_video_exits_with_the_wifi_hint(monkeypatch, capsys):
    import pytest
    import simulate

    class NoVideo:
        closed = False

        def start(self):
            return self

        def wait_first(self, timeout_s):
            return False

        def close(self):
            NoVideo.closed = True

    monkeypatch.setattr(simulate, "CarCamera", NoVideo)
    monkeypatch.setattr(simulate, "CarLink", lambda: pytest.fail("no link without video"))
    assert simulate.main(["--car"]) == 2
    assert "WiFi" in capsys.readouterr().err and NoVideo.closed


def test_no_track_opens_the_picker_and_track_starts_a_race(monkeypatch):
    import simulate
    from sim import broadcast
    from sim.picker import TrackPicker
    from sim.session import Session

    calls = []
    monkeypatch.setattr(broadcast, "run_app", lambda make, picker, session=None, title=None, phone=None: calls.append((make, picker, session)))
    assert simulate.main([]) == 0
    make, picker, session = calls[-1]
    assert session is None and isinstance(picker, TrackPicker)
    assert make("oval").track_name == "oval"
    assert simulate.main(["--track", "oval"]) == 0
    assert isinstance(calls[-1][2], Session) and calls[-1][2].track_name == "oval"


def test_the_title_comes_first_and_its_live_drives_with_the_default_driver(monkeypatch, tmp_path):
    import simulate
    from driver.params import CAR_PARAMS, load_params
    from sim import broadcast, car_session

    titles, drives, links = [], [], []

    class Link:
        def start(self):
            links.append("open")
            return self

        def close(self):
            links.append("closed")

    class Car:
        def __init__(self, camera, link, params, *a, measure_camera, **k):
            if params is None or drives == ["fail"]:
                raise ValueError("no such car")
            drives.append((params, measure_camera))

        def show(self, text):
            drives.append(text)

    class Camera:
        start = lambda self: self
        latest = lambda self: "a picture"
        close = lambda self: None

    monkeypatch.setattr(broadcast, "run_app", lambda make, picker, session=None, title=None, phone=None: titles.append(title))
    monkeypatch.setattr(simulate, "CarCamera", Camera)
    monkeypatch.setattr(simulate, "CarLink", Link)
    monkeypatch.setattr(car_session, "CarSession", Car)
    monkeypatch.setattr(car_session, "lens_for_car", lambda: (None, None))
    (tmp_path / "p.json").write_text('{"steer_gain": 1.5}')
    assert simulate.main(["--params", str(tmp_path / "p.json")]) == 0
    assert not links                                                     # nothing goes to the car before LIVE
    titles[0].choose()
    assert titles[0].poll_car() is not None
    assert drives == [(load_params(CAR_PARAMS), False), f"Driver: {CAR_PARAMS.stem}"] and links == ["open"]
    drives[:] = ["fail"]                                                 # a session that fails leaves no link open
    titles[0].live.end()
    titles[0].choose()
    assert titles[0].poll_car() is None and "no such car" in titles[0].message and links == ["open", "open", "closed"]
    assert simulate.main(["--track", "oval"]) == 0 and titles[-1] is None


def test_there_is_no_reverse_flag():
    res = run("--allow-reverse")
    assert res.returncode == 2 and "unrecognized arguments: --allow-reverse" in res.stderr


def test_the_simulator_and_the_car_drive_with_the_same_settings(monkeypatch, tmp_path):
    """Without --params both windows and the headless race take the real car's file: what the
    simulator shows is the driver that is on the car. (On 2026-12-24 the simulator still drove
    with the built-in values, 70/45/20 %, and left the white board at once.)"""
    import simulate
    from driver.params import CAR_PARAMS, load_params
    from sim import broadcast, car_session, run as headless

    seen = {}
    monkeypatch.setattr(broadcast, "run_app", lambda make, picker, session=None, title=None, phone=None: seen.update(window=make("oval").params))
    assert simulate.main([]) == 0

    class Camera:
        start = lambda self: self
        wait_first = lambda self, timeout_s: True
        close = lambda self: None

    class Link:
        start = lambda self: self

    def car_window(camera, link, params, *a, measure_camera, **k):
        seen["car"], seen["measure"] = params, measure_camera

    monkeypatch.setattr(simulate, "CarCamera", Camera)
    monkeypatch.setattr(simulate, "CarLink", Link)
    monkeypatch.setattr(car_session, "CarSession", car_window)
    monkeypatch.setattr(car_session, "lens_for_car", lambda: (None, None))
    monkeypatch.setattr(broadcast, "run_window", lambda session, phone=None: None)
    assert simulate.main(["--car"]) == 0 and seen["measure"] is False
    assert simulate.main(["--car", "--measure-camera"]) == 0 and seen["measure"] is True

    class Stop(Exception):
        pass

    def race(track, sim, params, seed):
        seen["headless"] = params
        raise Stop

    monkeypatch.setattr(headless, "Race", race)
    try:
        headless.main(["--track", "oval"])
    except Stop:
        pass
    assert seen["window"] == seen["car"] == seen["headless"] == load_params(CAR_PARAMS) != load_params(None)

    (tmp_path / "p.json").write_text('{"steer_gain": 1.5}')
    assert simulate.main(["--params", str(tmp_path / "p.json")]) == 0
    assert seen["window"].steer_gain == 1.5


def test_a_race_in_the_window_is_long_enough_for_a_few_laps(monkeypatch, tmp_path):
    """The real car takes about 100 s for a lap of the white board or its own mat."""
    import simulate
    from sim import broadcast

    made = []
    monkeypatch.setattr(broadcast, "run_app", lambda make, picker, session=None, title=None, phone=None: made.append(session))
    assert simulate.main(["--track", "oval"]) == 0
    assert made[-1].sim.race_seconds >= 300.0
    (tmp_path / "s.json").write_text('{"noise_std": 1.0}')               # a file that does not say it keeps it
    assert simulate.main(["--track", "oval", "--sim-params", str(tmp_path / "s.json")]) == 0
    assert made[-1].sim.race_seconds >= 300.0 and made[-1].sim.noise_std == 1.0
    (tmp_path / "s.json").write_text('{"race_seconds": 20}')
    assert simulate.main(["--track", "oval", "--sim-params", str(tmp_path / "s.json")]) == 0
    assert made[-1].sim.race_seconds == 20.0
