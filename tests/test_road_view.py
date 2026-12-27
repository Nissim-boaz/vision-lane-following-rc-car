"""The road of the overlay lies on the lines that the camera sees (driver/road_view.py)."""
import math

import cv2
import numpy as np
import pytest

from driver.birdseye import BirdsEye
from driver.camera import CAR_MOUNT, car_calibration
from driver.params import CAR_PARAMS, load_params
from driver.road_view import RoadOnLines

P = load_params(CAR_PARAMS)
EYE = BirdsEye(P, car_calibration(CAR_MOUNT))
PPC, WIDE = EYE.px_per_cm, 12.0                 # the real boards' road: 10 to 13 cm wide
GREY = np.full((360, 640, 3), 150, np.uint8)
AHEAD = np.arange(4.0, 34.0, 0.25)


def px(line_cm):
    """(to the right, ahead) in cm -> pixels of the bird's-eye view."""
    line = np.asarray(line_cm, float)
    return np.stack([EYE.width_px / 2 + line[:, 0] * PPC, EYE.height_px - (line[:, 1] - EYE.near_cm) * PPC], axis=1)


def beside(line_cm, aside):
    """The line `aside` cm to the right of this one."""
    way = np.gradient(line_cm, axis=0)
    way /= np.hypot(way[:, 0], way[:, 1])[:, None]
    return line_cm + np.stack([way[:, 1], -way[:, 0]], axis=1) * np.reshape(aside, (-1, 1))


def dashed(line_cm, dash=4.0, gap=3.0):
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line_cm, axis=0).T))])
    return [line_cm[(s >= a) & (s < a + dash)] for a in np.arange(1.0, s[-1] - dash, dash + gap)]


def ink(*lines, thick_cm=0.8):
    img = np.zeros((EYE.height_px, EYE.width_px), np.uint8)
    for line in lines:
        cv2.polylines(img, [np.round(px(line)).astype(np.int32)], False, 1, int(thick_cm * PPC))
    return img.astype(bool)


def away(drawn, line_cm):
    """How far (cm) the drawn line's points in the view lie from this line."""
    q, line = drawn[(drawn[:, 1] < EYE.height_px) & (drawn[:, 1] >= 0)], px(line_cm)
    assert len(q) > 10
    return np.hypot(q[:, 0, None] - line[:, 0], q[:, 1, None] - line[:, 1]).min(axis=1) / PPC


def straight(aside=0.0):
    return np.stack([np.full_like(AHEAD, aside), AHEAD], axis=1)


def bend(radius=16.0, begins=12.0):
    """A road that runs straight on and then turns right."""
    turn = np.radians(np.arange(0.0, 90.0, 1.0))
    arc = np.stack([radius - radius * np.cos(turn), begins + radius * np.sin(turn)], axis=1)
    return np.vstack([np.stack([np.zeros(32), np.linspace(4.0, begins - 0.25, 32)], axis=1), arc])


def test_a_hand_drawn_road_is_drawn_on_its_lines():
    """Its borders wave, and its dashes are 1.2 cm off its middle: the center line with half the road's width to each
    side would lie up to 2 cm beside them."""
    left, right = straight() + [-6.0, 0], straight() + [6.5, 0]
    left[:, 0] += 0.6 * np.sin(AHEAD / 3)
    middle = straight(1.2)
    seen = RoadOnLines(P, EYE).view((px(straight()),), WIDE * PPC, ink(left, right, *dashed(middle)), GREY)
    for drawn, line in ((seen.left, left), (seen.right, right), (seen.center, middle)):
        assert away(drawn, line).max() < 0.35


def test_a_road_that_bends_away_from_the_drivers_idea_is_drawn_on_its_lines():
    """The driver's center line is smooth: here it cuts the corner."""
    road = bend()
    lines = beside(road, -6.0), beside(road, 6.0), road
    idea = np.stack([(AHEAD - 8.0).clip(0) ** 2 / 40.0, AHEAD], axis=1)
    seen = RoadOnLines(P, EYE).view((px(idea[AHEAD < 26]),), WIDE * PPC, ink(*lines[:2], *dashed(road)), GREY)
    for drawn, line in zip((seen.left, seen.right, seen.center), lines):
        assert np.percentile(away(drawn, line), 90) < 0.4


def test_a_border_that_is_not_seen_runs_beside_the_others():
    road = bend()
    lines = ink(beside(road, -6.0), *dashed(road))
    view = RoadOnLines(P, EYE)
    view.view((px(road),), WIDE * PPC, ink(beside(road, -6.0), beside(road, 5.0), *dashed(road)), GREY)
    seen = view.view((px(road),), WIDE * PPC, lines, GREY)
    assert np.percentile(away(seen.left, beside(road, -6.0)), 90) < 0.4
    assert np.percentile(away(seen.right, beside(road, 6.0)), 90) < 1.0


def test_the_border_is_the_nearest_line_not_the_next_roads():
    """The driver's idea lies 1.5 cm to the right, and there the line behind the border is nearer to where half the road's
    width says."""
    left, right, next_road = straight(-6.0), straight(4.5), straight(8.0)
    seen = RoadOnLines(P, EYE).view((px(straight(1.5)),), WIDE * PPC, ink(left, right, next_road, *dashed(straight())), GREY)
    assert away(seen.right, right).max() < 0.35 and away(seen.left, left).max() < 0.35


def test_dashes_that_blur_into_one_line_are_no_border():
    """In a turn the dashes far ahead run into one another (2026-12-25, run 132601: the road was drawn half its width
    aside there)."""
    left, middle = straight(-7.0), straight()
    near = [d for d in dashed(middle, 4.0, 1.5) if d[-1, 1] < 15.0]
    seen = RoadOnLines(P, EYE).view((px(straight(-1.0)),), WIDE * PPC, ink(left, *near, middle[AHEAD > 16.5]), GREY)
    assert away(seen.center, middle).max() < 0.35 and away(seen.left, left).max() < 0.35


def test_the_road_does_not_jump_to_the_one_beside_it():
    """Of the driver's two ideas one runs along the next road, which shows more line (run 134705, 2026-12-25)."""
    ours = (straight(-6.0)[AHEAD < 18], straight(6.0), *dashed(straight())[:2])
    others = (straight(18.0), *dashed(straight(12.0)))
    view, lines = RoadOnLines(P, EYE), ink(*ours, *others)
    first = view.view((px(straight()[AHEAD < 14]),), WIDE * PPC, lines, GREY)
    assert away(first.center, straight()).max() < 0.35
    both = view.view((px(straight()[AHEAD < 14]), px(straight(12.0))), WIDE * PPC, lines, GREY)
    assert away(both.center, straight()).max() < 0.35


def test_without_lines_the_road_is_the_drivers_idea():
    seen = RoadOnLines(P, EYE).view((px(straight(2.0)),), WIDE * PPC, None, GREY)
    assert away(seen.center, straight(2.0)).max() < 0.2
    assert away(seen.left, straight(-4.0)).max() < 0.2 and away(seen.right, straight(8.0)).max() < 0.2


def test_without_an_idea_there_is_no_road_and_the_dots_stay():
    view = RoadOnLines(P, EYE)
    view.view((px(straight()),), WIDE * PPC, None, GREY)
    seen = view.view((np.zeros((0, 2)), np.zeros((0, 2))), WIDE * PPC, None, GREY)
    assert len(seen.left) == len(seen.right) == len(seen.center) == 0
    assert (view.with_center(np.array([[100.0, 200.0]])) == [100.0, 200.0]).all()


def test_a_dot_beside_the_center_line_is_drawn_on_it_and_one_far_from_it_is_not_moved():
    view = RoadOnLines(P, EYE)
    view.view((px(straight()),), WIDE * PPC, ink(straight(-6.0), straight(6.0), *dashed(straight(0.4))), GREY)
    dots = px([[0.0, 15.0], [3.0, 15.0]])
    moved = view.with_center(dots)
    assert moved[0, 0] == pytest.approx(px([[0.4, 15.0]])[0, 0], abs=1.5)
    assert (moved[1] == dots[1]).all()


def test_the_road_is_drawn_down_to_the_pictures_bottom_on_its_lines():
    """The view begins 6.5 cm ahead of the lens, the picture 5.2: in between the lines are looked for in the picture."""
    left, right, wave = straight(-6.0), straight(6.0), straight()
    left[:, 0] += (8.0 - AHEAD).clip(0) * 0.8                   # it comes nearer below the view
    picture = np.full((360, 640, 3), 200, np.uint8)
    for line in (left, right):
        on = EYE.bev_to_image(px(line))
        cv2.polylines(picture, [np.round(on[line[:, 1] > 5.0]).astype(np.int32)], False, (30, 30, 30), 14)
    seen = RoadOnLines(P, EYE).view((px(wave),), WIDE * PPC, ink(left, right, *dashed(wave)), picture)
    below = seen.left[(seen.left[:, 1] > EYE.height_px) & (EYE.bev_to_image(seen.left)[:, 1] < 355)]
    assert len(below) >= 2
    assert np.interp(below[:, 1], px(left)[::-1, 1], px(left)[::-1, 0]) == pytest.approx(below[:, 0], abs=0.5 * PPC)


@pytest.mark.parametrize("name", ["real_mat", "real_board"])
def test_on_the_real_boards_the_drawn_road_lies_on_the_roads_lines(name):
    """Driven in the simulator. Drawn from the center line and the road's width, a quarter of the borders' points lay
    more than 1.5 cm beside their line on the real boards (four drives of 2026-12-25)."""
    from sim.params import sim_for
    from sim.race import Race
    from sim.track import load_track
    track = load_track(name)
    race = Race(track, sim_for(track, dict(race_seconds=9.0)), P, seed=1)
    eye, delay = race.driver.birdseye, race.sim.video_delay_frames
    was, off = [], []
    for i in range(int(8.0 * race.sim.fps)):
        st = race.car.state
        was.append((st.x, st.y, st.heading))
        road = race.step().result.road_bev
        if i < 30 or len(road.left) == 0:
            continue
        x, y, h = was[i - delay]
        x, y = x + race.sim.camera_to_rear_axle_cm * math.cos(h), y + race.sim.camera_to_rear_axle_cm * math.sin(h)
        for drawn, line in ((road.left, track.left_line), (road.right, track.right_line)):
            on = eye.bev_to_image(drawn)
            q = drawn[((on >= 0) & (on <= (639, 359))).all(axis=1)]
            right, ahead = (q[:, 0] - eye.width_px / 2) / eye.px_per_cm, eye.near_cm + (eye.height_px - q[:, 1]) / eye.px_per_cm
            at = np.stack([x + ahead * math.cos(h) - right * math.sin(h), y + ahead * math.sin(h) + right * math.cos(h)], axis=1)
            edge = np.vstack([line, line[:1]]).astype(np.float32).reshape(-1, 1, 2)
            off += [abs(cv2.pointPolygonTest(edge, (float(a), float(b)), True)) for a, b in at]
    assert len(off) > 5000
    assert np.median(off) < 0.15 and np.mean(np.array(off) > 1.5) < 0.08       # 0.07-0.08 cm, 2.5 % (step 13) and 5 % (14)
