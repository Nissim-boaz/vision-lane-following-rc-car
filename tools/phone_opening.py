"""
Makes the moving pictures behind the title on the phone's page (sim/phone_page/night_*.webp), from the title screen's own scene.

    python -m tools.phone_opening

They are made once and kept with the page: while the car drives, the computer has no time to draw them for a phone.
Run it again only when the scene (sim/title_scene.py) changes.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import List, Tuple

import cv2
import numpy as np

from sim.phone import PAGE
from sim.title_scene import Shot, TitleScene

# for each way to hold the phone: the picture's size, how far (cm) the camera is from the car, its height (cm), and the car's
# place in the picture (upright the name is above it and the choices are below, sideways both are on the left)
CLIPS = {"night_upright": ((432, 936), 27.0, 8.5, (0.50, 0.47)), "night_sideways": ((936, 432), 16.0, 6.0, (0.70, 0.62))}
FPS = 15
LONG_S, FADE_S = 5.0, 0.8       # the clip begins again without a jump: its end fades into its beginning
FROM_S = 3.0                    # on the first long straight of the lap
QUALITY = 50                    # about 1 MB for each clip


class PhoneScene(TitleScene):
    """The title's scene with the camera placed for one of the phone's clips."""

    def frame(self, t: float, size: Tuple[int, int], away: float, up: float, at: Tuple[float, float]) -> np.ndarray:
        """The picture (BGR) at t seconds, with the car at this place (shares of the picture)."""
        self._at_car = (away, up, at)
        return self.picture(size, t, t)

    def shots(self, t: float, driven_s: float) -> Tuple[Shot, Shot]:
        """The camera behind and beside the car; the page does not show the board from above."""
        away, up, at = self._at_car
        x, y, _, late, _, _ = self.way.at(driven_s)
        around = late + math.radians(38)
        shot = Shot(np.array([x + away * math.cos(around), y + away * math.sin(around), up]), np.array([x, y, 1.9]), at)
        return shot, shot

    def _grading(self, size: Tuple[int, int]) -> np.ndarray:
        """No darkening here: the page lays its own over the picture, where its words are."""
        return np.full((size[1], size[0], 3), 255, np.uint8)


def webp_clip(frames: List[np.ndarray], frame_ms: int, quality: int) -> bytes:
    """An endless WebP animation (RIFF container) in which every picture is whole. OpenCV's own animation keeps the parts
    of a picture that hardly change, and on the dark floor that showed as squares."""
    h, w = frames[0].shape[:2]
    three = lambda n: int(n).to_bytes(3, "little")
    chunk = lambda name, data: name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)
    size = three(w - 1) + three(h - 1)
    out = b"WEBP" + chunk(b"VP8X", b"\x02\0\0\0" + size) + chunk(b"ANIM", b"\0\0\0\xff\0\0")       # it moves; endless
    for frame in frames:
        picture = cv2.imencode(".webp", frame, [cv2.IMWRITE_WEBP_QUALITY, quality])[1].tobytes()[12:]    # without its RIFF head
        out += chunk(b"ANMF", three(0) + three(0) + size + three(frame_ms) + b"\x02" + picture)          # not laid over the last
    return b"RIFF" + struct.pack("<I", len(out)) + out


def main() -> int:
    """Draw both clips and save them beside the page."""
    scene = PhoneScene()
    n, fade = round(LONG_S * FPS), round(FADE_S * FPS)
    for name, how in CLIPS.items():
        frames = [scene.frame(FROM_S + i / FPS, *how) for i in range(n + fade)]
        for i in range(fade):
            part = i / fade
            frames[i] = cv2.addWeighted(frames[i], part, frames[n + i], 1 - part, 0)
        path = PAGE / f"{name}.webp"
        path.write_bytes(webp_clip(frames[:n], round(1000 / FPS), QUALITY))
        print(f"{path.name}: {n} pictures, {path.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
