"""The title screen (sim/title.py, title_view.py, title_scene.py) and the way from it and back in the window."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np                                                  # noqa: E402
import pygame                                                       # noqa: E402
import pytest                                                       # noqa: E402

from core.car_link import Frame                                     # noqa: E402
from core.controls import Command                                   # noqa: E402
from sim import broadcast                                           # noqa: E402
from sim.broadcast import run_app                                   # noqa: E402
from sim.car_session import CarSession                              # noqa: E402
from sim.params import SimParams                                    # noqa: E402
from sim.picker import TrackPicker                                  # noqa: E402
from sim.session import MAIN_MENU, Action, Session                  # noqa: E402
from sim.title import LIGHTS, NO_PICTURE, LiveCar, Title            # noqa: E402
from sim.title_view import TitleLayout, TitleView                   # noqa: E402

SIZE = (960, 540)
FAST = SimParams(effects=False, race_seconds=3.0)
ENTER, ESC, DOWN, UP = pygame.K_RETURN, pygame.K_ESCAPE, pygame.K_DOWN, pygame.K_UP


class Camera:
    def __init__(self, picture=True):
        self.picture, self.closed = picture, False

    def start(self):
        return self

    def latest(self):
        return Frame(0, 0.0, np.zeros((360, 640, 3), np.uint8)) if self.picture else None

    def wait_newer(self, index, timeout_s):
        return False

    def close(self):
        self.closed = True


class Link:
    def __init__(self):
        self.sent, self.closed = [], False

    def send(self, cmd):
        self.sent.append(cmd)

    def stop(self):
        self.sent.append(Command.stop())

    def close(self):
        self.closed = True


def live(picture=True, clock=lambda: 0.0):
    cameras, cars = [], []

    def camera():
        cameras.append(Camera(picture))
        return cameras[-1]

    def session(cam):
        cars.append(CarSession(cam, Link()))
        return cars[-1]

    return LiveCar(camera, session, clock=clock), cameras, cars


def no_scene(progress):
    raise RuntimeError("no picture in this test")


def window(monkeypatch, tmp_path, title, frames, make=None):
    """run_app with one list of keys (or a function to call) for each frame."""
    queue = list(frames)

    def get():
        keys = queue.pop(0) if queue else pygame.event.Event(pygame.QUIT)
        if isinstance(keys, pygame.event.EventType):
            return [keys]
        if callable(keys):
            keys()
            return []
        return [pygame.event.Event(pygame.KEYDOWN, key=k) for k in keys]

    monkeypatch.setattr(broadcast.pygame.event, "get", get)
    make = make or (lambda name: Session(track=name, sim=FAST))
    return run_app(make, TrackPicker(folder=tmp_path, rng=np.random.default_rng(1)), size=SIZE, max_frames=60,
                   title=title, build_scene=no_scene)


# --- the title by itself -------------------------------------------------------------------

def test_the_lights_wait_for_the_picture_and_then_go_out():
    title = Title()
    for _ in range(100):
        title.update(0.1, built=0.5)
    assert title.lights == 2 and title.run_s is None            # half built: two of five
    for _ in range(100):
        title.update(0.1, built=1.0)
    assert title.lights == 0 and title.run_s > 0 and LIGHTS == 5


def test_live_waits_for_the_cars_first_picture_and_gives_up_after_a_while():
    now = [0.0]
    car, cameras, cars = live(picture=False, clock=lambda: now[0])
    title = Title(car)
    title.choose()
    assert title.waiting and title.poll_car() is None
    title.move(1)
    assert title.selected == 0                                  # no other choice while it waits
    now[0] = 5.1
    assert title.poll_car() is None and not title.waiting and title.message == NO_PICTURE
    title.close()
    assert cameras[0].closed and not cars
    title.choose()                                              # and it can be tried again
    assert title.waiting and title.message is None and len(cameras) == 2
    assert title.back() is False and not title.waiting and title.back() is True


def test_a_click_opens_the_choice_under_it():
    pygame.init()
    title = Title()
    view = TitleView(title, SIZE, no_scene)
    title.go()
    spot = view.layout.plates[1].center
    assert view.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=spot)) is None
    assert title.chosen == "tracks" and view.layout.hit((SIZE[0] - 2, 2)) is None


@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (1920, 1080), (900, 1000), (1600, 500)])
def test_the_title_fits_every_window(size):
    layout = TitleLayout(size)
    everything = pygame.Rect((0, 0), size)
    for box in (*layout.plates, layout.big_name.get_rect(topleft=layout.big_at)):
        assert everything.contains(box), box
    assert layout.plates[0].bottom < layout.plates[1].top and layout.message_at[1] < layout.hint_at[1]


def test_the_scene_is_a_lit_picture_with_the_car_and_from_above():
    from sim.title_scene import TitleScene
    parts = []
    scene = TitleScene(parts.append)
    assert parts == sorted(parts) and parts[-1] == 1.0
    for over in (0.0, 0.5, 1.0):
        picture = scene.picture((640, 360), 3.0, 3.0, over)
        assert picture.shape == (360, 640, 3) and 10 < picture.mean() < 200 and picture.std() > 15
    assert np.abs(scene.picture((640, 360), 3.0, 3.0, 0.0).astype(int) - scene.picture((640, 360), 3.5, 3.5, 0.0)).mean() > 1


# --- in the window --------------------------------------------------------------------------

@pytest.mark.parametrize("race_waits", [False, True])
def test_the_track_screens_button_leads_to_the_title(monkeypatch, tmp_path, race_waits):
    from sim.picker_view import PickerLayout
    press = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=PickerLayout(SIZE).home_button.center)
    shown, tracks, night = [], broadcast.render_picker, TitleView.render
    monkeypatch.setattr(broadcast, "render_picker", lambda *a: shown.append("tracks") or tracks(*a))
    monkeypatch.setattr(TitleView, "render", lambda *a: shown.append("title") or night(*a))
    race = [[ENTER], [], [pygame.K_t], []] if race_waits else []
    last = window(monkeypatch, tmp_path, Title(), [[DOWN], [ENTER], [], *race, press, [], [], [ESC]])
    assert last is None and shown[-1] == "title" and "tracks" in shown           # and a race that waited is closed


def test_tracks_and_escape_go_there_and_back(monkeypatch, tmp_path):
    title = Title()
    seen = []
    real = broadcast.render_picker
    monkeypatch.setattr(broadcast, "render_picker", lambda *a: seen.append(1) or real(*a))
    assert window(monkeypatch, tmp_path, title, [[DOWN], [ENTER], [], [], [ESC], [], [ESC]]) is None
    assert len(seen) == 3                                       # the ESC frame still draws the track screen
    assert title.chosen is None


def test_main_menu_ends_the_race_and_shows_the_title(monkeypatch, tmp_path):
    made = []

    def make(name):
        made.append(Session(track=name, sim=FAST))
        return made[-1]

    title = Title()
    # TRACKS, the first track, its menu, up twice (Quit, Main menu), and ESC on the title closes the window
    last = window(monkeypatch, tmp_path, title, [[DOWN], [ENTER], [ENTER], [], [ESC], [UP, UP], [ENTER], [], [ESC]], make)
    assert last is None and len(made) == 1 and made[0].want_title and not made[0].quit
    assert made[0].menu_items == ("Resume", "Restart", "Tracks", MAIN_MENU, "Quit")


def test_live_drives_in_the_same_window_and_comes_back(monkeypatch, tmp_path):
    car, cameras, cars = live()
    title = Title(car)
    seen = {}

    def driving():                                              # the first frame of the car's own window
        seen.update(mode=cars[0].mode, items=cars[0].menu_items, open=not cameras[0].closed)

    def back():                                                 # the title again: the car is stopped, its camera closed
        car._end_closing()
        seen.update(stopped=cars[0].link.closed, closed=cameras[0].closed)

    window(monkeypatch, tmp_path, title, [[ENTER], driving, [ESC], [UP, UP], [ENTER], back, [ESC]])
    assert seen == dict(mode="manual", items=("Resume", "Restart", MAIN_MENU, "Quit"), open=True, stopped=True, closed=True)
    assert cars[0].want_title and not cars[0].quit and set(cars[0].link.sent) == {Command.stop()}


def test_quit_while_driving_live_closes_the_window(monkeypatch, tmp_path):
    car, cameras, cars = live()
    window(monkeypatch, tmp_path, Title(car), [[ENTER], []])     # then the window's own close button
    assert cars[0].quit and cars[0].link.closed and cameras[0].closed and len(cars) == 1


def test_a_drive_that_breaks_still_stops_the_car(monkeypatch, tmp_path):
    car, cameras, cars = live()

    def broken():
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError):
        window(monkeypatch, tmp_path, Title(car), [[ENTER], broken])
    assert cars[0].link.closed and cameras[0].closed


def test_a_recording_that_cannot_be_finished_is_said_on_the_title(monkeypatch, tmp_path):
    car, cameras, cars = live()
    title, said = Title(car), []

    class FullDisk:
        error = None

        def write(self, *row):
            pass

        def close(self):
            raise OSError("No space left on device")

    def recording():
        cars[0]._recorder, cars[0]._rec_size = FullDisk(), (640, 360)

    window(monkeypatch, tmp_path, title, [[ENTER], recording, [ESC], [UP, UP], [ENTER], lambda: said.append(title.message), [ESC]])
    assert "No space left on device" in said[0]
    assert cars[0].want_title and cars[0].link.closed and cameras[0].closed


def test_without_a_title_there_is_no_main_menu():
    s = Session(sim=FAST)
    s.handle(Action.TOGGLE_MENU)
    s.handle(Action.MENU_UP)
    s.handle(Action.MENU_SELECT)
    assert s.quit and not s.want_title and MAIN_MENU not in s.menu_items
