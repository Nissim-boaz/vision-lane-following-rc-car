"""The phone's page: what it shows of each screen, and that its buttons do what the window's keys do."""

import json
import os
import re
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from core.controls import Command                       # noqa: E402
from sim import phone as phone_module                   # noqa: E402
from sim.broadcast import run_app, run_window           # noqa: E402
from sim.params import SimParams                        # noqa: E402
from sim.phone import BUTTONS, FILES, PAGE, Phone       # noqa: E402
from sim.phone_screens import DriveScreen, press_drive, press_title, title_screen      # noqa: E402
from sim.picker import RANDOM_KINDS, TrackPicker        # noqa: E402
from sim.session import Action, Held, Session           # noqa: E402
from sim.title import CHOICES, LiveCar, Title           # noqa: E402
from tests.sim.test_car_session import feed, setup      # noqa: E402

FAST = SimParams(effects=False, race_seconds=3.0)
SIZE = (1280, 720)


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


def state(phone):
    return json.loads(ask(phone, "state")[1])


def post(phone, what):
    return ask(phone, what, "POST")[0]


def size_of(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape[1::-1]


# --- the page ------------------------------------------------------------------------------------

def test_the_moving_pictures_never_go_blank():
    """An iPhone shows an <img> empty while it decodes the next picture (2026-12-28), a canvas keeps the one before."""
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    for picture in ("live", "around", "above"):
        assert f'<canvas id="{picture}"' in page


def test_the_page_and_all_that_it_loads(phone):
    port = phone._server.server_address[1]
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/{phone.code}", timeout=5) as answer:      # as the code says it
        assert answer.url.endswith(f"/{phone.code}/")                  # moved, so that the page finds its files
        page = answer.read().decode()
    needs = set(re.findall(r'(?:src|srcset|href)="([^"#:]+)"', page))
    assert {"style.css", "page.js", "night_upright.webp", "night_sideways.webp", "letters/race"} <= needs
    assert all(ask(phone, what)[0] == 200 for what in needs | {f"letters/{choice.key}" for choice in CHOICES})
    assert ask(phone, "live")[0] == ask(phone, "above")[0] == ask(phone, "picture/map1")[0] == 503      # no race yet


def test_every_button_of_the_page_is_one_that_the_computer_knows():
    page = "".join((PAGE / FILES[name][0]).read_text(encoding="utf-8") for name in ("", "page.js"))
    named = set(re.findall(r'data-tap="(\w+)"', page)) | set(re.findall(r"on: [`\"](\w+)", page)) | set(re.findall(r"tap/(\w+)", page))
    assert named | {choice.key for choice in CHOICES} == BUTTONS


def test_only_the_right_code_opens_the_page_or_drives(phone):
    phone.update_drive(Session(sim=FAST))
    wrong = f"{(int(phone.code) + 1) % 10 ** 6:06d}"
    assert ask(phone, code=wrong)[0] == ask(phone, "state", code=wrong)[0] == ask(phone, "tap/stop", "POST", wrong)[0] == 404
    assert post(phone, "tap/fly") == post(phone, "hold/x") == ask(phone, "../phone.py")[0] == 404
    assert phone._taps == [] and not phone.connected


# --- the title and the tracks ------------------------------------------------------------------------

def test_the_title_on_the_phone(phone):
    title = Title(LiveCar(lambda: _NoCar(), lambda camera: None))
    phone.update_title(title)
    shown = state(phone)
    assert shown["screen"] == "title" and [c["name"] for c in shown["choices"]] == ["LIVE", "TRACKS"]
    post(phone, "tap/live")
    phone.update_title(title)
    assert title.waiting and state(phone)["waiting"]
    press_title(title, "tracks")
    assert title.waiting and title.chosen is None                      # the car is waited for, as on the window
    press_title(title, "back")
    assert not title.waiting
    press_title(title, "tracks")
    assert title.chosen == "tracks" and title_screen(title)["selected"] == 1
    title.close()


class _NoCar:
    """A camera of the car that never shows a picture."""
    start = lambda self: self
    latest = close = lambda self: None


def test_the_tracks_on_the_phone(phone, tmp_path):
    picker = TrackPicker(folder=tmp_path)
    phone.update_tracks(picker, race=False, home=True)
    assert all(card["picture"] is None for card in state(phone)["cards"])     # nobody looked: no time spent on pictures
    for n in (1, 2):
        phone.update_tracks(picker, race=False, home=True)
        cards = state(phone)["cards"]
        assert sum(card["picture"] is not None for card in cards) == n         # one in each frame
    assert [c["title"] for c in cards[:2]] == ["Real mat", "Real mat 2"] and cards[-1]["random"]
    assert size_of(ask(phone, f"picture/{cards[0]['picture']}")[1]) == (360, 200) and "lap" in cards[0]["facts"]
    seed = picker.random_seed
    post(phone, "tap/kind/1")
    post(phone, "tap/new")
    assert not phone.update_tracks(picker, race=False, home=True)
    assert picker.random_kind == 1 and picker.random_seed != seed and state(phone)["kinds"][1] == RANDOM_KINDS[1][0]
    for button, race, home, goes in (("home", True, True, "home"), ("back", True, True, "back"),
                                     ("back", False, True, None), ("home", True, False, None)):      # nowhere to go
        post(phone, f"tap/{button}")
        assert phone.update_tracks(picker, race, home) == goes
    picker.begin_save()                                                # a name is being typed on the computer
    post(phone, "tap/card/1")
    phone.update_tracks(picker, race=False, home=True)
    assert picker.chosen is None and state(phone)["busy"]
    picker.cancel()
    post(phone, "tap/card/99")
    post(phone, "tap/card/1")
    phone.update_tracks(picker, race=False, home=True)
    assert picker.chosen == "real_mat2"


def test_from_the_title_to_a_race_and_back_from_the_phone_alone(phone, tmp_path, monkeypatch):
    """The window's own loop, with nobody at the computer."""
    made, screens, wishes = [], [], {"title": "tap/tracks", "tracks": "tap/card/0", "drive": "tap/menu"}

    def make(name):
        made.append(Session(name, FAST))
        return made[-1]

    def flip():
        now = phone.state()
        if not screens or screens[-1] != now["screen"]:
            screens.append(now["screen"])
            phone.tap(*_tap(wishes[now["screen"]]))
        elif now.get("menu") and len(screens) == 3:
            phone.tap("item", now["menu"].index("Main menu"))
        elif len(screens) == 4 and not phone._taps:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(pygame.display, "flip", flip)
    run_app(make, TrackPicker(folder=tmp_path), size=SIZE, max_frames=200, title=Title(), build_scene=lambda progress: None,
            phone=phone)
    assert screens == ["title", "tracks", "drive", "title"] and made[0].track_name == "real_mat"


def _tap(what):
    _, button, *i = what.split("/")
    return button, int(i[0]) if i else 0


# --- the drive ---------------------------------------------------------------------------------------

def test_a_race_on_the_phone(phone):
    s = Session(sim=FAST)
    for _ in range(4):
        s.tick(Held())
    frame = s.last.frame.copy()
    phone.update_drive(s)
    shown = state(phone)
    assert shown["screen"] == "drive" and shown["mode"] == "auto" and shown["simulator"] and shown["menu"] is None
    assert shown["chips"][:3] == ["Lap 1", "Best -", "Exits 0"] and shown["doing"]["text"] and shown["battery"] is None
    assert shown["speed"] == round(s.wanted.speed) and shown["wheel"] == round(s.wanted.wheel)
    assert size_of(ask(phone, "live")[1]) == (640, 360) and ask(phone, "above")[0] == 200
    assert np.array_equal(s.last.frame, frame)                         # drawn on a copy: the driver's frame stays clean
    w, h = size_of(ask(phone, f"picture/{shown['map']['picture']}")[1])
    x, y = np.array(shown["map"]["trail"][-1]) * s.race.track.sheet_cm
    assert abs(x - s.last.state.x) < 1 and abs(y - s.last.state.y) < 1 and max(w / 480, h / 300) == 1


def test_each_race_has_its_own_map():
    screen, s = DriveScreen(), Session(sim=FAST)
    first = screen.screen(s)[0]["map"]["picture"]
    assert screen.screen(s)[0]["map"]["picture"] == first
    s.handle(Action.RESTART)
    assert screen.screen(s)[0]["map"]["picture"] != first


def test_auto_and_stop_the_real_car(phone):
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.tick(Held())
    phone.update_drive(s)
    shown = state(phone)
    assert shown["mode"] == "manual" and shown["map"] is None and shown["chips"][1].startswith("VIDEO")
    assert post(phone, "tap/auto") == 200 and s.mode == "manual"       # only the window's loop touches the car
    phone.update_drive(s)
    assert s.mode == "auto" and s.driver_drives
    press_drive(s, "auto")
    assert s.mode == "auto"                                            # a second tap is not a switch back
    post(phone, "tap/stop")
    s.tick(phone.update_drive(s))
    assert s.mode == "manual" and link.stops == 1 and link.sent[-1] == Command.stop()


def test_no_auto_without_video(phone):
    """Else the car would drive off by itself when the video comes back."""
    s, cam, link, now = setup()
    press_drive(s, "auto")
    assert s.mode == "manual"
    phone.update_drive(s)
    assert {"text": "NO VIDEO", "calm": False} in state(phone)["banners"]


def test_fingers_drive_like_the_keys(phone):
    s = Session(sim=FAST)
    press_drive(s, "stop")
    post(phone, "hold/wd")
    assert phone.update_drive(s) == Held(faster=True, right=True)
    assert phone.update_drive(s) == Held(faster=True, right=True)      # still held
    post(phone, "hold/-")
    assert phone.update_drive(s) == Held()
    post(phone, "hold/a")                                              # a touch that is shorter than a frame counts for one
    post(phone, "hold/-")
    assert phone.update_drive(s) == Held(left=True) and phone.update_drive(s) == Held()


def test_a_finger_of_which_nothing_is_heard_is_gone(phone, monkeypatch):
    s = Session(sim=FAST)
    post(phone, "hold/w")
    phone.update_drive(s)
    monkeypatch.setattr(phone_module, "HOLD_LIVES_S", 0.0)
    assert phone.update_drive(s) == Held()


@pytest.mark.parametrize("by_hand", [True, False])
def test_a_silent_phone_stops_only_the_car_that_it_drives_by_hand(phone, by_hand):
    s = Session(sim=FAST)
    if by_hand:
        press_drive(s, "manual")
        post(phone, "hold/w")
    else:
        post(phone, "tap/auto")
    for _ in range(3):
        s.tick(phone.update_drive(s))
    assert s.wanted.speed > 0
    phone._asked -= phone_module.SILENT_S
    phone._fingers_t -= phone_module.SILENT_S
    phone.update_drive(s)
    s.tick(Held())
    assert (s.wanted.speed == 0) == by_hand and s.mode == ("manual" if by_hand else "auto")
    s.manual.speed = 5.0                                               # the keyboard goes on where the phone left
    for _ in range(3):
        s.tick(phone.update_drive(s))
    assert s.mode == "auto" or s.wanted.speed == 5.0


@pytest.mark.parametrize("key", [Action.TOGGLE_MENU, Action.TOGGLE_PAUSE])
def test_stop_also_from_the_menu_and_the_pause(key):
    s, cam, link, now = setup()
    feed(cam, now, 0)
    s.handle(key)
    press_drive(s, "stop")
    assert s.mode == "manual" and link.stops == 1 and not s.menu_open


def test_the_menu_on_the_phone(phone):
    s = Session(sim=FAST)
    post(phone, "tap/item/3")                                          # no menu is open: its lines do nothing
    post(phone, "tap/menu")
    phone.update_drive(s)
    assert s.menu_open and not s.quit and state(phone)["menu"] == list(s.menu_items)
    press_drive(s, "item", 99)
    press_drive(s, "record")                                           # as with the keys: first leave the menu
    assert s.menu_open and not s.recording
    press_drive(s, "item", s.menu_items.index("Tracks"))
    assert s.want_tracks


@pytest.mark.parametrize("button, done", [("view", lambda s: s.show_view), ("pause", lambda s: s.paused),
                                          ("record", lambda s: s.recording), ("restart", lambda s: s.race.index == 0),
                                          ("manual", lambda s: s.mode == "manual"), ("bump", lambda s: s.turned)])
def test_the_drives_other_buttons(button, done, tmp_path, monkeypatch):
    s = Session(sim=FAST, out_dir=str(tmp_path))
    s.tick(Held())
    s.turned = False
    monkeypatch.setattr(s.race, "push", lambda degrees: setattr(s, "turned", True))
    assert not done(s)
    press_drive(s, button)
    assert done(s)
    s.close()


def test_taps_do_not_wait_for_a_later_drive(phone):
    s = Session(sim=FAST)
    s.handle(Action.EMERGENCY_STOP)
    now = phone_module.time.monotonic()
    phone._taps = [(now - 5.0, "auto", 0)]                             # the window was busy for 5 s
    phone.update_drive(s)
    assert s.mode == "manual"
    phone.tap("auto", 0)
    phone.update_title(Title())                                        # the race was closed in between
    phone.update_drive(s)
    assert s.mode == "manual"
    s.handle(Action.TOGGLE_MODE)
    phone._taps = [(now - 5.0, "stop", 0)]                             # a late stop is still a stop
    phone.update_drive(s)
    assert s.mode == "manual"


def test_auto_after_the_race_is_a_new_race():
    s = Session(sim=SimParams(effects=False, race_seconds=0.2))
    while not s.race_over:
        s.tick(Held())
    assert DriveScreen().screen(s)[0]["over"]
    press_drive(s, "auto")
    assert not s.race_over and s.driver_drives


# --- the code on the window ------------------------------------------------------------------------------

def codes(monkeypatch, run, part=np.s_[:, :]):
    """What a phone reads in each picture that the window shows during run(), when it is held before this part of it.
    OpenCV misses up to a quarter of the codes at one size (120 perfect ones, 2026-12-28), so it looks at a few."""
    read = lambda picture: cv2.QRCodeDetector().detectAndDecode(picture)[0]
    seen = []

    def flip():
        picture = pygame.surfarray.array3d(pygame.display.get_surface()).transpose(1, 0, 2)[:, :, ::-1]
        part_of_it = np.ascontiguousarray(picture[part])
        sizes = (cv2.resize(part_of_it, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for k in (1, 0.75, 1.3, 1.6, 2))
        seen.append(next(filter(None, map(read, sizes)), ""))

    monkeypatch.setattr(pygame.display, "flip", flip)
    run()
    return seen


def test_the_code_comes_with_the_titles_choices(phone, monkeypatch, tmp_path):
    title = Title()

    def run():
        run_app(Session, TrackPicker(folder=tmp_path), size=SIZE, max_frames=2, title=title, phone=phone,
                build_scene=lambda progress: None)

    assert codes(monkeypatch, run) == ["", ""]                         # the start lights are on
    title.go()
    title.run_s = 5.0
    assert codes(monkeypatch, run)[-1] == phone.url
    phone.state()                                                      # a phone has it open: the code is gone
    assert codes(monkeypatch, run)[-1] == ""


def test_the_code_is_a_card_on_the_track_screen_and_never_in_a_race(phone, monkeypatch, tmp_path):
    def run(session=None):
        run_app(Session, TrackPicker(folder=tmp_path), session=session, size=SIZE, max_frames=2, phone=phone)

    first_card = np.s_[70:370, :330]
    assert codes(monkeypatch, run, first_card)[-1] == phone.url
    s = Session(sim=FAST)
    s.handle(Action.TOGGLE_MENU)
    monkeypatch.setattr("sim.broadcast.draw_invitation", lambda *a: pytest.fail("a code in a race"))
    run(s)


def test_the_cars_own_window_shows_the_code_only_in_its_menu(phone, monkeypatch):
    """`--car` opens on the drive: there is no other screen for it."""
    def run(menu):
        s, cam, link, now = setup()
        feed(cam, now, 0)
        if menu:
            s.handle(Action.TOGGLE_MENU)
        run_window(s, size=SIZE, max_frames=2, phone=phone)

    assert codes(monkeypatch, lambda: run(False)) == ["", ""]
    assert codes(monkeypatch, lambda: run(True))[-1] == phone.url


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


def test_without_a_network_for_the_phone_the_window_says_what_to_do(phone, monkeypatch, tmp_path):
    monkeypatch.setattr(phone_module, "phone_address", lambda: None)
    assert phone.url is None
    run = lambda: run_app(Session, TrackPicker(folder=tmp_path), size=SIZE, max_frames=2, phone=phone)
    assert codes(monkeypatch, run) == ["", ""]
