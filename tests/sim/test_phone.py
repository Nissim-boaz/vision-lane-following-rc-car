"""The phone's page: what it shows, and that its buttons do what the keys do."""

import json
import os
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from core.controls import Command                       # noqa: E402
from sim import phone as phone_module                   # noqa: E402
from sim.broadcast import run_window                    # noqa: E402
from sim.params import SimParams                        # noqa: E402
from sim.phone import Phone, press, state_of            # noqa: E402
from sim.session import Action, Held, Session           # noqa: E402
from tests.sim.test_car_session import feed, setup      # noqa: E402

FAST = SimParams(effects=False, race_seconds=3.0)


@pytest.fixture
def phone():
    with Phone(port=0, host="127.0.0.1") as p:
        yield p


def ask(phone, what="", method="GET", code=None):
    """(the answer's status, its body) of one request to the page's server."""
    port = phone._server.server_address[1]
    request = urllib.request.Request(f"http://127.0.0.1:{port}/{code or phone.code}/{what}", method=method)
    try:
        with urllib.request.urlopen(request, timeout=5) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_the_page_its_state_and_its_picture(phone):
    assert not phone.connected
    status, page = ask(phone)
    assert status == 200 and b"START" in page and b"STOP" in page
    assert ask(phone, "picture")[0] == 503                             # no race yet
    assert json.loads(ask(phone, "state")[1])["ready"] is False and phone.connected
    s = Session(sim=FAST)
    s.tick(Held())
    frame = s.last.frame.copy()
    phone.update(s)
    state = json.loads(ask(phone, "state")[1])
    assert state["ready"] and state["driving"] and state["laps"] == 0 and state["best"] is None
    status, jpeg = ask(phone, "picture")
    assert status == 200 and cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == (360, 640, 3)
    assert np.array_equal(s.last.frame, frame)                         # drawn on a copy: the driver's frame stays clean


def test_only_the_right_code_opens_the_page_or_drives(phone):
    phone.update(Session(sim=FAST))
    wrong = f"{(int(phone.code) + 1) % 10 ** 6:06d}"
    assert ask(phone, code=wrong)[0] == ask(phone, "state", code=wrong)[0] == ask(phone, "stop", "POST", wrong)[0] == 404
    assert ask(phone, "quit", "POST")[0] == 404 and phone._taps == []


def test_start_and_stop_the_real_car(phone):
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    phone.update(s)
    assert json.loads(ask(phone, "state")[1])["status"] == "Stopped"
    assert ask(phone, "start", "POST")[0] == 200 and s.mode == "manual"      # only the window's loop touches the car
    phone.update(s)
    assert s.mode == "auto" and s.driver_drives
    press(s, "start")
    assert s.mode == "auto"                                            # a second tap is not a switch back
    ask(phone, "stop", "POST")
    phone.update(s)
    s.tick(Held())
    assert s.mode == "manual" and link.stops == 1 and link.sent[-1] == Command.stop()


def test_no_start_without_video(phone):
    """Else the car would drive off by itself when the video comes back."""
    s, cam, link, now = setup()
    press(s, "start")
    assert s.mode == "manual" and state_of(s)["status"] == "No video from the car"


@pytest.mark.parametrize("key", [Action.TOGGLE_MENU, Action.TOGGLE_PAUSE])
def test_start_and_stop_also_from_the_menu_and_the_pause(key):
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.handle(key)
    assert state_of(s)["status"] == "Paused"
    press(s, "start")
    assert s.driver_drives
    s.handle(key)
    press(s, "stop")
    assert s.mode == "manual" and link.stops == 1


def test_taps_do_not_wait_for_a_later_drive(phone, monkeypatch):
    assert ask(phone, "start", "POST")[0] == 409                       # nothing to drive
    s = Session(sim=FAST)
    s.handle(Action.EMERGENCY_STOP)
    phone.update(s)
    now = phone_module.time.monotonic()
    phone._taps = [(now - 5.0, "start")]                               # the window was busy for 5 s
    phone.update(s)
    assert s.mode == "manual"
    phone.tap("start")
    phone.update(None)                                                 # the race was closed in between
    phone.update(s)
    assert s.mode == "manual"
    s.handle(Action.TOGGLE_MODE)
    phone._taps = [(now - 5.0, "stop")]                                # a late stop is still a stop
    phone.update(s)
    assert s.mode == "manual"


def test_start_after_the_race_is_a_new_race():
    s = Session(sim=SimParams(effects=False, race_seconds=0.2))
    while not s.race_over:
        s.tick(Held())
    assert state_of(s)["status"] == "Race over"
    press(s, "start")
    assert not s.race_over and s.driver_drives
    s.tick(Held())
    press(s, "restart")
    assert s.race.index == 0


def test_the_window_shows_a_code_that_leads_to_the_page(phone, monkeypatch):
    shown = []
    monkeypatch.setattr(pygame.display, "flip", lambda: shown.append(pygame.display.get_surface().copy()))
    run_window(Session(sim=FAST), size=(1280, 720), max_frames=2, phone=phone)
    picture = pygame.surfarray.array3d(shown[-1]).transpose(1, 0, 2)[:, :, ::-1]
    assert cv2.QRCodeDetector().detectAndDecode(np.ascontiguousarray(picture[360:, 900:]))[0] == phone.url
    phone.state()                                                      # a phone has it open: the code is gone
    shown.clear()
    run_window(Session(sim=FAST), size=(1280, 720), max_frames=2, phone=phone)
    picture = pygame.surfarray.array3d(shown[-1]).transpose(1, 0, 2)[:, :, ::-1]
    assert cv2.QRCodeDetector().detectAndDecode(np.ascontiguousarray(picture[360:, 900:]))[0] == ""


def test_a_taken_port_gives_another_one(phone):
    taken = phone._server.server_address[1]
    with Phone(port=taken, host="127.0.0.1") as other:
        assert other._server.server_address[1] != taken


@pytest.mark.parametrize("own, leads_out, address", [
    (["192.168.1.7"], "192.168.1.7", "192.168.1.7"),                       # WiFi at home
    (["172.16.11.2", "192.168.137.1"], "172.16.11.2", "192.168.137.1"),    # the car's WiFi and the computer's hotspot
    (["172.16.11.2", "172.20.10.4"], "172.20.10.4", "172.20.10.4"),        # the car's WiFi and a phone on a cable
    (["172.16.11.2"], "172.16.11.2", None),                                # only the car's WiFi, which takes one device
    ([], None, None)])
def test_the_address_is_one_that_the_phone_can_reach(monkeypatch, own, leads_out, address):
    class Socket:
        __init__ = lambda self, *a: None
        __enter__ = lambda self: self
        __exit__ = lambda self, *exc: None
        getsockname = lambda self: (leads_out, 1)

        def connect(self, target):
            if leads_out is None:
                raise OSError("no network")

    monkeypatch.setattr(phone_module.socket, "getaddrinfo", lambda *a: [(0, 0, 0, "", (ip, 0)) for ip in own])
    monkeypatch.setattr(phone_module.socket, "socket", Socket)
    assert phone_module.phone_address() == address


def test_without_a_network_for_the_phone_the_window_says_what_to_do(phone, monkeypatch):
    monkeypatch.setattr(phone_module, "phone_address", lambda: None)
    assert phone.url is None
    run_window(Session(sim=FAST), size=(1280, 720), max_frames=2, phone=phone)
