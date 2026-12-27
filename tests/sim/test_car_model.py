import math

import numpy as np
import pytest

from sim import car_model
from sim.car_model import LAMPS, draw_car

SIZE = (640, 480)
BG = (78, 46, 92)


def camera(azimuth, elevation=25.0, dist=40.0, car_px=300.0, target=(0.0, 0.0, 2.0), size=SIZE):
    """(3x4 matrix, eye): looking at target from `azimuth` degrees right of a car at heading 0."""
    a, e = math.radians(azimuth), math.radians(elevation)
    t = np.array(target, float)
    eye = t + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ahead = (t - eye) / np.linalg.norm(t - eye)
    right = np.array([-ahead[1], ahead[0], 0.0])
    right /= np.linalg.norm(right)
    down = ahead * ahead[2] - (0, 0, 1)
    down /= np.linalg.norm(down)
    rot = np.stack([right, down, ahead])
    focal = car_px * dist / 6.2
    k = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    return k @ np.column_stack([rot, -rot @ eye]), eye


def blank():
    return np.full((SIZE[1], SIZE[0], 3), BG, np.uint8)


def draw(azimuth=40.0, elevation=25.0, x=0.0, y=0.0, heading=0.0, target=(0.0, 0.0, 2.0), **kwargs):
    img = blank()
    matrix, eye = camera(azimuth, elevation, target=target)
    return img, draw_car(img, matrix, eye, x, y, heading, **kwargs)


def pixel(matrix, point):
    p = matrix @ np.append(point, 1.0)
    return np.round(p[:2] / p[2]).astype(int)


def amber(img):
    b, g, r = (img[..., i].astype(int) for i in range(3))
    return (r > 130) & (g > 80) & (r - b > 90)


@pytest.mark.parametrize("side", [90.0, -90.0])
def test_the_flank_is_amber_and_the_box_on_the_roof_is_dark(side):
    img = blank()
    matrix, eye = camera(side, 5.0)
    draw_car(img, matrix, eye, 0.0, 0.0, 0.0, glow=0.0)
    u, v = pixel(matrix, (-0.3, math.copysign(1.45, side), 1.25))       # the door under the window
    assert amber(img)[v, u]
    u, v = pixel(matrix, (-0.3, math.copysign(1.16, side), 3.0))        # the camera box
    assert img[v, u].max() < 110 and int(img[v, u].max()) - int(img[v, u].min()) < 30


def test_the_box_returned_holds_every_changed_pixel():
    for azimuth in (0.0, 55.0, 130.0, 180.0, -90.0):
        img, box = draw(azimuth)
        x0, y0, x1, y1 = box
        changed = np.any(img != blank(), axis=2)
        assert changed.sum() > 10000
        changed[y0:y1, x0:x1] = False
        assert not changed.any()
        assert 0 <= x0 < x1 <= SIZE[0] and 0 <= y0 < y1 <= SIZE[1]


def test_nothing_is_drawn_behind_the_camera():
    img = blank()
    matrix, eye = camera(0.0)
    assert draw_car(img, matrix, eye, 200.0, 0.0, 0.0) is None
    assert np.array_equal(img, blank())


def test_nothing_is_drawn_far_to_the_side_of_the_picture():
    img, box = draw(0.0, y=60.0)
    assert box is None and np.array_equal(img, blank())


def test_a_car_half_outside_the_picture_is_drawn_to_the_edge():
    img, box = draw(90.0, x=0.0, y=0.0, target=(6.2 / 300 * SIZE[0] / 2, 0.0, 2.0))
    assert box[0] == 0
    assert amber(img)[:, :3].any()
    assert amber(img).sum() > 2000


def test_the_front_wheels_turn_and_the_rear_ones_do_not():
    matrix, eye = camera(90.0, 5.0)
    straight, turned = blank(), blank()
    draw_car(straight, matrix, eye, 0, 0, 0, glow=0.0)
    draw_car(turned, matrix, eye, 0, 0, 0, steer_deg=25.0, glow=0.0)
    changed = np.any(straight != turned, axis=2)

    def around(axle):
        u, v = pixel(matrix, (axle, 1.4, 0.6))
        return int(changed[v - 25:v + 26, u - 25:u + 26].sum())

    assert around(1.9) > 150 and around(-1.9) == 0


def test_the_wheels_roll_with_the_way_travelled():
    first, _ = draw(90.0, 5.0)
    rolled, _ = draw(90.0, 5.0, travelled_cm=0.2)
    assert not np.array_equal(first, rolled)


def test_it_looks_the_same_from_a_turned_world():
    matrix, eye = camera(50.0)
    plain, turned = blank(), blank()
    draw_car(plain, matrix, eye, 0.0, 0.0, 0.0, steer_deg=15.0)
    heading, x, y = 2.1, 13.0, -7.0
    c, s = math.cos(heading), math.sin(heading)
    world = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
    draw_car(turned, matrix @ np.linalg.inv(world)[:4], world[:3, :3] @ eye + (x, y, 0), x, y, heading,
             steer_deg=15.0)
    differ = np.abs(plain.astype(int) - turned.astype(int)).max(axis=2) > 12
    assert differ.sum() < 0.003 * amber(plain).sum()


def test_the_light_brightens_the_car_and_the_glow_lights_the_floor_blue():
    dim, _ = draw(light=0.5, glow=0.0)
    bright, _ = draw(light=1.3, glow=0.0)
    assert bright[amber(bright)].astype(int).sum() > dim[amber(bright)].astype(int).sum() * 1.3
    lit, _ = draw(glow=1.0)
    blue = lit[..., 0].astype(int) - lit[..., 2].astype(int)
    assert (blue > 70).sum() > 2000 and (bright[..., 0].astype(int) - bright[..., 2] > 70).sum() < 50


def test_the_lamps_are_at_the_two_ends_and_on_both_sides():
    head, tail = LAMPS[:2], LAMPS[2:]
    for (left, right), end in ((head, car_model.FRONT), (tail, car_model.REAR)):
        assert abs(left[0] - end) < 0.2 and left[1] < 0 < right[1] and left[0] == right[0]
