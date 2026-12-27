"""Reading a track from a phone's picture of a board (sim/photo_track.py), on simulated pictures whose truth is known."""
import dataclasses

import cv2
import numpy as np
import pytest

from sim import draw, library
from sim.draw import render_texture
from sim.photo_track import (MAX_PX, NO_CLOSED_ROAD, NO_ROAD, PhotoError, find_board, find_road, floor_picture,
                             guess_size, read_picture, straighten, to_track, turned_around, whole_picture)
from sim.track import load_track
from tests.sim.phone import photograph, write_picture

REAL = ("real_mat", "real_mat2", "real_board", "real_board2")


def distance_cm(points, line):
    """How far each point is from a closed line."""
    ends = np.vstack([line, line[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ends, axis=0), axis=1))]
    at = np.arange(0, s[-1], 0.1)
    dense = np.c_[np.interp(at, s, ends[:, 0]), np.interp(at, s, ends[:, 1])]
    return np.linalg.norm(points[:, None] - dense[None], axis=2).min(axis=1)


def read(picture, corners=None):
    """(flat, road) of a picture."""
    corners = find_board(picture) if corners is None else corners
    flat = straighten(picture, corners)
    return flat, find_road(flat)


def from_above(track, ppc=12.0):
    """The board alone, seen from straight above."""
    texture = render_texture(track, ppc)
    x, y = np.round(texture.world_to_px(np.zeros(2))).astype(int)
    w, h = np.round(np.array(track.sheet_cm) * ppc).astype(int)
    return texture.image[y:y + h, x:x + w].copy()


def turns_right(track):
    """Whether a lap goes clockwise as seen from above (y points down)."""
    p, q = track.points, np.roll(track.points, -1, axis=0)
    return float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()) > 0


# ---- the board in the picture ----------------------------------------------------------------

@pytest.mark.parametrize("name, tilt, spin", [("real_mat", 0, 0), ("real_mat2", 20, -15), ("real_board", 12, 10), ("board:3", 8, 25)])
def test_the_boards_corners_are_found(name, tilt, spin):
    track = load_track(name)
    picture, true = photograph(track, tilt, spin)
    found = find_board(picture)
    long_side = np.linalg.norm(true - np.roll(true, 1, axis=0), axis=1).max()
    assert np.linalg.norm(found - true, axis=1).max() < 0.005 * long_side                  # half a cm on a board of 100
    flat = straighten(picture, found)
    assert flat.shape[1] / flat.shape[0] == pytest.approx(track.sheet_cm[0] / track.sheet_cm[1], rel=0.02)


def test_a_picture_that_is_the_board_itself_has_no_board_in_it():
    flat = from_above(load_track("real_mat"))
    assert find_board(flat) is None
    _, road = read(flat, whole_picture(flat))
    assert guess_size(road) == (100, 70)


def test_a_large_picture_is_made_smaller_and_any_path_can_be_read(tmp_path):
    path = write_picture(tmp_path / "צילום.png", np.full((1000, 4000, 3), 120, np.uint8))
    assert read_picture(path).shape == (MAX_PX // 4, MAX_PX, 3)
    small = write_picture(tmp_path / "small.png", np.full((30, 40, 3), 120, np.uint8))
    assert read_picture(small).shape == (30, 40, 3)
    for bad in (tmp_path / "none.jpg", tmp_path):
        with pytest.raises(PhotoError, match="cannot be read as a picture"):
            read_picture(bad)


# ---- the road --------------------------------------------------------------------------------

@pytest.fixture(scope="module", params=REAL)
def board(request):
    """(the traced track, the flat picture, the road, the track read from it) of a real board."""
    true = load_track(request.param)
    flat, road = read(photograph(true)[0])
    return true, flat, road, to_track(road, guess_size(road), "read")


def test_a_real_boards_lines_are_read_where_they_are(board):
    true, _, road, track = board
    assert track.sheet_cm == true.sheet_cm and road.kind == "dark" and not road.solid
    for found, line in ((track.left_line, true.left_line), (track.right_line, true.right_line)):      # left is left:
        far = distance_cm(found, line)                                                                # driven the same way
        assert np.median(far) < 0.15 and far.max() < 0.5
    assert track.length == pytest.approx(true.length, rel=0.02)            # its centre points were set by hand, 0.5 cm off
    assert np.median(track.widths) == pytest.approx(np.median(true.widths), abs=0.4)
    assert abs(len(track.dashes) - len(true.dashes)) <= 2
    assert track.style == true.style and track.surface == "mat"


def test_its_track_can_be_saved_and_driven(board, tmp_path):
    *_, track = board
    back, _ = library.load(library.save(track, "board", tmp_path))
    assert np.allclose(back.left_line, track.left_line) and back.start_cm == track.start_cm
    i = back.locate(back.pose_at(back.start_cm)[:2])[0]
    ahead = np.arange(-8, 9) + i
    p = back.points[ahead % len(back.points)]
    heading = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    assert np.ptp(np.degrees(heading)) < 15                                                # it starts on a straight


def test_the_floor_shows_the_board_as_the_cars_camera_sees_it(board):
    true, flat, road, track = board
    floor = floor_picture(flat, road, track.sheet_cm)
    assert floor.shape == (round(8 * true.sheet_cm[1]), round(8 * true.sheet_cm[0]), 3)
    at = lambda points: floor[tuple(np.clip(np.round(points * 8 - 0.5).astype(int), 0, np.array(floor.shape[1::-1]) - 1).T[::-1])]
    for line in (track.left_line, track.right_line):                                       # as black as on the real boards
        assert np.percentile(at(line).max(axis=1), 90) < 70
    pink = true.style == "pink_paper"
    paper = np.mean(draw.MAT_RANGE, axis=1) if pink else np.array(draw.BOARD_WHITE)
    beside = track.points + 0.25 * track.widths[:, None] * np.c_[-np.sin(headings(track)), np.cos(headings(track))]
    assert np.abs(np.median(at(beside), axis=0) - paper).max() < 8
    half = floor.shape[1] // 2                                                             # the light of the room is gone
    left, right = (np.median(part.reshape(-1, 3), axis=0) for part in (floor[:, :half], floor[:, half:]))
    assert np.abs(left - right).max() < 6


def headings(track):
    d = np.roll(track.points, -1, axis=0) - np.roll(track.points, 1, axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


@pytest.mark.parametrize("name", ["board:2", "random:4", "oval", "narrow:3"])
def test_other_boards_are_read_too(name):
    true = load_track(name)
    flat, road = read(photograph(true, 10, -5)[0])
    track = to_track(road, true.sheet_cm, name)
    far = distance_cm(track.points, true.points)
    assert np.median(far) < 0.4 and far.max() < 1.2
    assert library.check(track, name) is not None


def test_a_dark_road_with_white_lines_is_read():
    true = load_track("dark_mat")
    flat, road = read(photograph(true, 5, 0)[0])
    assert road.kind == "light" and road.solid
    k = true.sheet_cm[0]
    far = distance_cm(to_track(road, true.sheet_cm, "mat").points, true.points)
    assert np.median(far) < 0.005 * k
    floor = floor_picture(flat, road, (100, 143))
    assert floor.shape == (1144, 800, 3)                                                   # its own colours, no black lines on it


def test_the_tightest_turns_go_to_the_right():
    """The car turns right in a smaller circle than left, so a U-turn is driven to the right."""
    true = load_track("real_mat")
    for flat in (from_above(true), from_above(true)[:, ::-1]):                             # the same board in a mirror
        road = read(flat, whole_picture(flat))[1]
        track = to_track(road, (100, 70), "t")
        turn = np.diff(np.unwrap(headings(track)))
        tight = np.abs(turn) > np.percentile(np.abs(turn), 95)
        assert turn[tight].sum() > 0


def test_turned_around_drives_the_same_road_the_other_way(board):
    _, _, road, track = board
    back = turned_around(road)
    other = to_track(back, track.sheet_cm, "back")
    assert turns_right(other) != turns_right(track)
    assert np.median(distance_cm(other.left_line, track.right_line)) < 0.05
    again = turned_around(back)
    assert all(np.array_equal(getattr(again, k), getattr(road, k)) for k in ("left", "right", "middle"))


# ---- things on the board, and boards without a road ------------------------------------------

def test_a_car_on_the_line_hides_it_but_does_not_move_it():
    true = load_track("real_mat")
    flat = from_above(true)
    x, y = (true.left_line[len(true.left_line) // 3] * 12).astype(int)
    cv2.rectangle(flat, (x - 36, y - 18), (x + 36, y + 18), (40, 185, 240), -1)            # a yellow car, 6 x 3 cm
    _, road = read(flat, whole_picture(flat))
    track = to_track(road, (100, 70), "t")
    line = track.left_line if turns_right(track) == turns_right(true) else track.right_line
    assert distance_cm(line, true.left_line).max() < 1.0
    floor = floor_picture(flat, road, (100, 70))
    near = floor[int(y / 12 * 8) - 10:int(y / 12 * 8) + 10, int(x / 12 * 8) - 20:int(x / 12 * 8) + 20].astype(int)
    assert (near[:, :, 1] - near[:, :, 0]).max() < 60                                      # nothing yellow is left


def test_a_board_without_a_road_says_what_to_do():
    paper = np.full((700, 1000, 3), 190, np.uint8)
    with pytest.raises(PhotoError) as nothing:
        find_road(paper)
    assert str(nothing.value) == NO_ROAD
    for i in range(6):                                                                      # much is drawn, but no closed road
        cv2.line(paper, (60, 80 + 100 * i), (940, 80 + 100 * i), (20, 20, 20), 5, cv2.LINE_AA)
    with pytest.raises(PhotoError) as open_lines:
        find_road(paper)
    assert str(open_lines.value) in (NO_CLOSED_ROAD, NO_ROAD)


def test_the_size_is_guessed_from_the_shape_and_the_road():
    flat = from_above(load_track("real_mat"))
    _, road = read(flat, whole_picture(flat))
    assert guess_size(road) == (100, 70)
    assert guess_size(dataclasses.replace(road, aspect=0.7)) == (70, 100)                  # the same board, standing
    square = dataclasses.replace(road, aspect=1.0)                                         # no board of the project: a 12 cm road
    size = guess_size(square)
    assert size[0] == size[1] and np.median(to_track(square, size, "t").widths) == pytest.approx(12, abs=0.8)
