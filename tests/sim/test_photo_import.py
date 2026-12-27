"""A track from a photo, step by step and without a window: corners, road, size, direction, name (sim/photo_import.py)."""
import cv2
import numpy as np
import pytest

from sim import library, photo_import
from sim.photo_import import NO_NAME, NOT_AROUND, UNREADABLE, PhotoImport
from sim.photo_track import PhotoError
from sim.track import load_track
from tests.sim.phone import photograph, write_picture


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    """(file of a photo of the real pink mat, the board's corners in it)."""
    picture, corners = photograph(load_track("real_mat"))
    return write_picture(tmp_path_factory.mktemp("photos") / "לוח.jpg", picture), corners


def distance_cm(points, line):
    """How far each point is from a closed line."""
    ends = np.vstack([line, line[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ends, axis=0), axis=1))]
    at = np.arange(0, s[-1], 0.1)
    dense = np.c_[np.interp(at, s, ends[:, 0]), np.interp(at, s, ends[:, 1])]
    return np.linalg.norm(points[:, None] - dense[None], axis=2).min(axis=1)


def opened(shot, name="Mat"):
    photo = PhotoImport(shot[0], name)
    photo.work()
    photo.work()
    return photo


@pytest.fixture(scope="module")
def done(shot):
    """The photo with its road found: for the tests that only look."""
    return opened(shot)


def test_the_board_and_its_road_are_found(shot, done):
    assert np.abs(done.corners - shot[1]).max() < 6                       # px, on a board 1000 px long
    assert done.message is None and done.sheet_cm == (100, 70)
    true = load_track("real_mat")
    assert done.track.length == pytest.approx(true.length, rel=0.02)
    for found, line in ((done.track.left_line, true.left_line), (done.track.right_line, true.right_line)):
        far = distance_cm(found, line)
        assert np.median(far) < 0.2 and far.max() < 0.5                   # measured: 0.07 and 0.16
    assert done.track.picture.shape == (560, 800, 3)


def test_the_road_is_looked_for_one_frame_later(shot):
    photo = PhotoImport(shot[0])
    assert photo.looking and photo.track is None
    photo.work()                                                          # this frame says that it is looked for
    assert photo.looking and photo.track is None
    photo.work()
    assert not photo.looking and photo.track is not None


def test_a_moved_corner_is_read_when_it_is_let_go(shot):
    photo = opened(shot)
    first, corner = photo.track, photo.corners[2].copy()
    photo.grab(2)
    photo.move_to(corner[0] - 40, corner[1] - 30)
    assert not photo.looking and photo.track is first
    photo.drop()
    assert photo.looking and np.allclose(photo.corners[2], corner - [40, 30])
    photo.grab(2)
    photo.move_to(1e6, -50)                                               # stays in the picture
    h, w = photo.photo.shape[:2]
    assert tuple(photo.corners[2]) == (w, 0)
    photo.drop()
    photo.move_to(3, 3)                                                   # nothing is held
    assert tuple(photo.corners[2]) == (w, 0)


def test_corners_that_cross_say_so_and_can_be_put_right(shot):
    photo = opened(shot)
    good = photo.corners.copy()
    photo.corners[[0, 1]] = photo.corners[[1, 0]]
    photo.drop()
    photo.work(), photo.work()
    assert photo.track is None and photo.message == NOT_AROUND and photo.save(None) is None
    photo.corners[:] = good
    photo.drop()
    photo.work(), photo.work()
    assert photo.track is not None and photo.message is None


def test_corners_almost_on_each_other_say_so(shot):
    photo = opened(shot)
    good = photo.corners.copy()
    photo.grab(0)
    photo.move_to(good[1][0] - 3, good[1][1] + 1)                         # still clockwise, around half the board
    photo.drop()
    photo.work(), photo.work()
    assert photo.track is None and photo.flat is None and photo.message == NOT_AROUND
    photo.corners[:] = good
    photo.drop()
    photo.work(), photo.work()
    assert photo.track is not None and photo.message is None


@pytest.mark.parametrize("size", [(3, 2000), (2000, 3), (1, 1)])
def test_a_picture_that_is_a_strip_is_a_message(tmp_path, size):
    photo = opened((write_picture(tmp_path / "strip.png", np.full((*size, 3), 200, np.uint8)),))
    assert photo.track is None and photo.message


@pytest.mark.parametrize("step", ["find_board", "straighten", "find_road", "guess_size", "to_track", "floor_picture"])
@pytest.mark.parametrize("error", [cv2.error("!dsize.empty()"), IndexError("out of bounds"), ZeroDivisionError()])
def test_no_error_in_reading_a_photo_closes_the_window(shot, monkeypatch, step, error):
    def fails(*args):
        raise error
    photo = PhotoImport(shot[0], "Mat")
    with monkeypatch.context() as broken:
        broken.setattr(photo_import, step, fails)
        photo.work(), photo.work()
        assert photo.track is None and photo.message == UNREADABLE and photo.corners is not None
    photo.corners[:] = shot[1]                                            # the corners put right, another try
    photo.drop()
    photo.work(), photo.work()
    assert photo.track is not None and photo.message is None


def test_the_size_can_be_chosen(shot):
    photo = opened(shot)
    length = photo.track.length
    assert photo.sizes() == [(100, 70)]                                   # not 160 x 60: another shape
    photo.lengthen(20)
    assert photo.sheet_cm[0] == 120 and photo.sheet_cm[1] == pytest.approx(84, abs=2)
    assert photo.track.length == pytest.approx(1.2 * length, rel=0.02) and photo.track.picture.shape[1] == 960
    photo.drop()                                                          # a chosen size stays when a corner moves
    photo.work(), photo.work()
    assert photo.track.sheet_cm[0] == 120
    photo.set_size(*photo.sizes()[0])
    assert photo.track.sheet_cm == (100, 70)
    photo.lengthen(9999)
    assert photo.sheet_cm[0] == 400 and photo.track is not None
    photo.lengthen(-9999)
    assert photo.sheet_cm[0] == 40


def test_only_the_long_side_is_chosen_with_plus_and_minus(shot):
    photo = opened(shot)
    good = photo.corners.copy()
    photo.corners[[1, 2]] += 0.1 * (good[[1, 2]] - good[[0, 3]])          # the right corners too far out
    photo.drop()
    photo.work(), photo.work()
    photo.lengthen(5)
    long, short = photo.sheet_cm
    photo.corners[:] = good
    photo.drop()
    photo.work(), photo.work()
    assert photo.sheet_cm[0] == long and photo.sheet_cm[1] > short + 2    # the board is less long than it looked
    assert photo.sheet_cm[0] / photo.sheet_cm[1] == pytest.approx(photo.road.aspect, rel=0.01)


def test_the_car_can_drive_the_other_way(shot):
    photo = opened(shot)
    area = lambda t: float(np.sum(t.points[:, 0] * np.roll(t.points[:, 1], -1) - np.roll(t.points[:, 0], -1) * t.points[:, 1]))
    first = area(photo.track)
    photo.turn_around()
    assert area(photo.track) * first < 0
    photo.drop()                                                          # and still does after a corner moved
    photo.work(), photo.work()
    assert area(photo.track) * first < 0


def test_it_is_saved_under_its_name(shot, tmp_path):
    photo = opened(shot, "")
    assert photo.save(tmp_path) is None and photo.message == NO_NAME and not list(tmp_path.iterdir())
    photo.type("Pink")
    photo.type("yy")
    photo.backspace()
    photo.backspace()
    photo.type("x" * 100)
    assert photo.name == ("Pink" + "x" * 100)[:40]
    photo.name = " הלוח הוורוד "
    track, warnings = library.load(photo.save(tmp_path))
    assert track.name == "הלוח הוורוד" and track.picture is not None and track.surface == "mat"
    assert np.allclose(track.points, photo.track.points, atol=0.01)


def test_a_track_that_cannot_be_written_is_a_message(shot, tmp_path):
    photo = opened(shot)
    (tmp_path / "tracks").write_text("a file where the folder should be")
    assert photo.save(tmp_path / "tracks") is None and "cannot be saved" in photo.message
    assert photo.track is not None and photo.save(tmp_path) is not None


def test_a_file_that_is_no_picture(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("not a picture")
    with pytest.raises(PhotoError, match="cannot be read as a picture"):
        PhotoImport(path)


def test_a_picture_without_a_road_says_what_to_do(tmp_path):
    photo = opened((write_picture(tmp_path / "wall.png", np.full((300, 400, 3), 200, np.uint8)),))
    assert photo.track is None and "road" in photo.message and photo.flat is not None
    h, w = 300, 400
    assert np.allclose(photo.corners, [[0, 0], [w, 0], [w, h], [0, h]], atol=1)       # no board: the whole picture
