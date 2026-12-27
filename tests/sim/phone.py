"""A phone's picture of a simulated board, with its true corners: for the tests of the track from a photo."""
import math

import cv2
import numpy as np

from sim.draw import render_texture


def photograph(track, tilt_deg=12.0, spin_deg=8.0, long_px=1200, seed=0):
    """(picture BGR, the board's corners in px in the order (0, 0), (w, 0), (w, h), (0, h) of its sheet): the board on
    its floor, seen by a hand-held phone that leans tilt_deg off straight down and is turned spin_deg, in light that
    falls from one side, a little blurred and noisy."""
    rng = np.random.default_rng(seed)
    texture = render_texture(track, 8.0, seed=seed)
    w, h = track.sheet_cm
    size = (long_px, round(0.75 * long_px)) if w >= h else (round(0.75 * long_px), long_px)
    focal = 0.78 * long_px                                    # a phone's wide lens
    lens = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
    toward = rng.uniform(0, 2 * math.pi)
    lean = cv2.Rodrigues(math.radians(tilt_deg) * np.array([math.cos(toward), math.sin(toward), 0.0]))[0]
    turn = lean @ cv2.Rodrigues(np.array([0.0, 0.0, math.radians(spin_deg)]))[0]
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)

    def view(distance):
        """The homography from the sheet (cm) to the picture (px), from this far above the board's middle."""
        across = np.column_stack([turn[:, 0], turn[:, 1], -turn @ np.array([w / 2, h / 2, 0.0])])
        across[2, 2] += distance
        return lens @ across

    def seen(cm_to_px):
        q = np.c_[box, np.ones(4)] @ cm_to_px.T
        return q[:, :2] / q[:, 2:]

    distance = 0.8 * max(w, h)
    while seen(view(distance)).min() < 0.03 * long_px or (seen(view(distance)) > np.array(size) - 0.03 * long_px).any():
        distance *= 1.02
    to_cm = np.array([[1 / texture.ppc, 0, texture.origin_cm[0]], [0, 1 / texture.ppc, texture.origin_cm[1]], [0, 0, 1.0]])
    twice = np.diag([2, 2, 1.0]) @ view(distance) @ to_cm      # drawn twice as large, then averaged down
    picture = cv2.warpPerspective(texture.image, twice, (2 * size[0], 2 * size[1]), borderValue=texture.floor_bgr)
    picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    picture *= np.linspace(0.8, 1.0, size[0], dtype=np.float32)[None, :, None]
    picture = cv2.GaussianBlur(picture, (0, 0), 0.8) + rng.normal(0, 2.0, picture.shape).astype(np.float32)
    return np.clip(picture, 0, 255).astype(np.uint8), seen(view(distance))


def write_picture(path, picture):
    """The picture as a .jpg or .png file, also at a Hebrew path."""
    path.write_bytes(cv2.imencode(path.suffix, picture)[1].tobytes())
    return path
