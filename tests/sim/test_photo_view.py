"""The photo screen: where its parts are, what clicks and keys do, and the way from the card to a race."""
import os

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"          # no screen needed
pygame = pytest.importorskip("pygame")

from sim import broadcast, library                                  # noqa: E402
from sim.broadcast import run_app                                   # noqa: E402
from sim.params import SimParams                                    # noqa: E402
from sim.photo_import import PhotoImport                            # noqa: E402
from sim.photo_view import PhotoLayout, photo_event, render_photo   # noqa: E402
from sim.picker import TrackPicker                                  # noqa: E402
from sim.picker_view import PickerLayout                            # noqa: E402
from sim.session import Session                                     # noqa: E402
from sim.track import load_track                                    # noqa: E402
from tests.sim.phone import photograph, write_picture               # noqa: E402

SIZE = (1280, 720)


@pytest.fixture(scope="module")
def file(tmp_path_factory):
    return write_picture(tmp_path_factory.mktemp("photos") / "board.jpg", photograph(load_track("real_mat2"))[0])


def opened(file):
    pygame.init()
    photo = PhotoImport(file, "Board")
    photo.work()
    photo.work()
    return photo, PhotoLayout(SIZE)


def mouse(kind, pos, button=1):
    if kind == pygame.MOUSEMOTION:
        return pygame.event.Event(kind, pos=pos, rel=(0, 0), buttons=(1, 0, 0))
    return pygame.event.Event(kind, pos=pos, button=button)


def click(pos):
    return mouse(pygame.MOUSEBUTTONDOWN, pos)


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k)


def typed(text):
    return pygame.event.Event(pygame.TEXTINPUT, text=text)


def picture_of(photo, layout):
    screen = pygame.Surface(layout.size)
    render_photo(screen, photo, layout)
    return pygame.surfarray.array3d(screen).transpose(1, 0, 2).astype(int)


def clockwise(track):
    p, q = track.points, np.roll(track.points, -1, axis=0)
    return float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()) > 0


def blue(pixels):
    return int(((pixels[:, :, 2] > 180) & (pixels[:, :, 0] < 90)).sum())


@pytest.mark.parametrize("size", [(1280, 720), (640, 360), (1920, 1080), (900, 900), (2000, 700)])
def test_all_parts_are_in_the_window_and_apart(file, size):
    photo = opened(file)[0]
    layout = PhotoLayout(size)
    parts = [layout.add_button, layout.back_button, layout.photo_panel, layout.board_panel, layout.name_box, layout.shorter,
             layout.long_text, layout.longer, layout.turn_button, *layout.size_rects(photo)]
    window = pygame.Rect((0, 0), size)
    assert all(window.contains(r) for r in parts) and layout.message_y < size[1]
    assert all(not a.colliderect(b) for i, a in enumerate(parts) for b in parts[i + 1:])
    for panel, shape in ((layout.photo_panel, photo.photo.shape), (layout.board_panel, photo.flat.shape)):
        assert panel.contains(layout.picture_rect(panel, shape))


def test_a_corner_is_dragged_with_the_mouse(file):
    photo, layout = opened(file)
    rect = layout.picture_rect(layout.photo_panel, photo.photo.shape)
    k = rect.w / photo.photo.shape[1]
    before = photo.corners.copy()
    at = (round(rect.left + before[1][0] * k) + 3, round(rect.top + before[1][1] * k) - 2)
    assert layout.hit(photo, at) == ("corner", 1)
    photo_event(click(at), photo, layout)
    photo_event(mouse(pygame.MOUSEMOTION, (at[0] - 50, at[1] + 40)), photo, layout)
    assert photo.grabbed == 1 and not photo.looking
    photo_event(mouse(pygame.MOUSEBUTTONUP, (at[0] - 50, at[1] + 40)), photo, layout)
    assert photo.grabbed is None and photo.looking
    assert np.abs((photo.corners[1] - before[1]) * k - (-47, 38)).max() < 1.5             # px in the window
    assert np.array_equal(photo.corners[[0, 2, 3]], before[[0, 2, 3]])
    photo_event(mouse(pygame.MOUSEMOTION, (400, 400)), photo, layout)                      # let go: it stays
    assert np.abs((photo.corners[1] - before[1]) * k - (-47, 38)).max() < 1.5


def test_the_buttons_change_the_size_and_the_direction(file):
    photo, layout = opened(file)
    assert photo.sheet_cm == (100, 70)
    photo_event(click(layout.longer.center), photo, layout)
    assert photo.sheet_cm[0] == 105
    for _ in range(3):
        photo_event(click(layout.shorter.center), photo, layout)
    assert photo.sheet_cm[0] == 90
    photo_event(click(layout.size_rects(photo)[0].center), photo, layout)
    assert photo.sheet_cm == (100, 70)
    before = clockwise(photo.track)
    photo_event(click(layout.turn_button.center), photo, layout)
    assert clockwise(photo.track) != before
    assert photo_event(click(layout.add_button.center), photo, layout) == "add"
    assert photo_event(click(layout.back_button.center), photo, layout) == "back"
    assert photo_event(click((5, 5)), photo, layout) is None
    assert photo_event(mouse(pygame.MOUSEBUTTONDOWN, layout.longer.center, button=3), photo, layout) is None
    assert photo.sheet_cm == (100, 70)                                                     # the right button does nothing


def test_the_name_is_typed_and_keys_add_or_go_back(file):
    photo, layout = opened(file)
    for event in (*[key(pygame.K_BACKSPACE)] * 5, typed("הלוח"), typed(" 2")):
        assert photo_event(event, photo, layout) is None
    assert photo.name == "הלוח 2"
    assert photo_event(key(pygame.K_RETURN), photo, layout) == "add"
    assert photo_event(key(pygame.K_ESCAPE), photo, layout) == "back"


def test_every_state_is_drawn(file, tmp_path):
    photo, layout = opened(file)
    found = picture_of(photo, layout)
    panel = layout.board_panel
    board = lambda pixels: pixels[panel.top:panel.bottom, panel.left:panel.right]
    assert blue(board(found)) > 1500                                                       # the road that was found
    photo.grab(0)
    assert not np.array_equal(picture_of(photo, layout), found)                            # the lens over the corner
    photo.drop()
    assert blue(board(picture_of(photo, layout))) == 0                                     # looking again
    photo.corners[[0, 1]] = photo.corners[[1, 0]]
    photo.work(), photo.work()
    crossed = picture_of(photo, layout)
    assert photo.message and blue(board(crossed)) == 0
    new = PhotoImport(file)
    picture_of(new, layout)                                                                # no corners yet
    wall = PhotoImport(write_picture(tmp_path / "wall.png", np.full((300, 400, 3), 200, np.uint8)))
    wall.work(), wall.work()
    picture_of(wall, layout)
    for what in ("longer", "shorter", "turn", "size"):                                     # nothing to change without a road
        assert all((layout.hit(wall, (x, layout.name_box.centery)) or ("",))[0] != what for x in range(0, SIZE[0], 7))


def test_buttons_rise_under_the_mouse(file):
    photo, layout = opened(file)
    layout.update_hover(photo, layout.turn_button.center, 1.0)
    assert layout.buttons_hover.value(("turn", -1)) == 1.0
    layout.update_hover(photo, None, 1.0)
    assert layout.buttons_hover.value(("turn", -1)) == 0.0


# ---- from the card to a race -------------------------------------------------------------------

def play(monkeypatch, tmp_path, frames, ask_photo, size=SIZE):
    """Run the program's window with these events, one list per frame; (the picker, the tracks that were raced)."""
    queue, raced = list(frames), []
    monkeypatch.setattr(broadcast.pygame.event, "get", lambda: queue.pop(0) if queue else [])

    def make(name):
        raced.append(name)
        return Session(track=name, sim=SimParams(effects=False, race_seconds=3.0))

    p = TrackPicker(folder=tmp_path / "tracks", rng=np.random.default_rng(1))
    run_app(make, p, size=size, max_frames=len(frames) + 1, ask_photo=ask_photo)
    return p, raced


def card(tmp_path):
    """Where the photo card is once the screen has scrolled to it."""
    p, layout = TrackPicker(folder=tmp_path / "tracks"), PickerLayout(SIZE)
    i = next(i for i, c in enumerate(p.cards) if c.kind == "photo")
    layout.scroll_to(i)
    return i, layout.card_rect(i).center


def test_from_a_photo_to_a_race(file, tmp_path, monkeypatch):
    i, _ = card(tmp_path)
    to_card = [[key(pygame.K_RIGHT)]] * i
    frames = [*to_card, [key(pygame.K_RETURN)], [], [], [typed("!")], [key(pygame.K_RETURN)], [], [key(pygame.K_RETURN)], []]
    p, raced = play(monkeypatch, tmp_path, frames, lambda: str(file))
    saved = library.list_saved(tmp_path / "tracks")
    assert [s.title for s in saved] == ["Photo track!"] and raced == [str(saved[0].path)]
    assert p.photo is None and p.message == "Added: Photo track!"
    assert library.load(saved[0].path)[0].picture is not None


def test_a_click_on_the_card_asks_for_the_photo_and_esc_leaves_it(file, tmp_path, monkeypatch):
    i, pos = card(tmp_path)
    asked = []
    down = [[key(pygame.K_DOWN)]] * 3 + [[key(pygame.K_LEFT)]] * 1                         # scrolls to the last row
    frames = [*down, [click(pos)], [], [], [key(pygame.K_ESCAPE)], []]
    p, raced = play(monkeypatch, tmp_path, frames, lambda: asked.append(1) or str(file))
    assert asked == [1] and p.photo is None and raced == [] and p.cards[p.selected].kind == "photo"
    assert library.list_saved(tmp_path / "tracks") == []


def test_no_file_and_a_bad_file(tmp_path, monkeypatch):
    i, _ = card(tmp_path)
    frames = [*[[key(pygame.K_RIGHT)]] * i, [key(pygame.K_RETURN)], []]
    p, _ = play(monkeypatch, tmp_path, frames, lambda: None)
    assert p.photo is None and p.message is None
    bad = tmp_path / "bad.jpg"
    bad.write_text("no picture")
    p, _ = play(monkeypatch, tmp_path, frames, lambda: str(bad))
    assert p.photo is None and "cannot be read as a picture" in p.message


def test_new_photos_get_names_of_their_own(tmp_path, file):
    p = TrackPicker(folder=tmp_path)
    for want in ("Photo track", "Photo track 2", "Photo track 3"):
        p.open_photo(file)
        assert p.photo.name == want
        p.work(), p.work()
        p.add_photo()
        assert p.photo is None and p.cards[p.selected].title == want
