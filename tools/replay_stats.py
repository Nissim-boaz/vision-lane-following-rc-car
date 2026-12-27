"""
What the driver sees and how fast it wants to go on a recorded video (open loop: the
video does not follow the commands).

    python -m tools.replay_stats --video output/car_20261213_143821_original.mp4 [--params p.json]
    python -m tools.replay_stats --video output/car_X_original.mp4 --params p.json --commands output/car_X.csv

With --commands each frame has its own time from the CSV, as the driver on the car had; without it the frames come at the
video's frame rate. A car's video up to 2026-12-25 says 20 a second, which is wrong (tools/true_times.py).

Prints the share of frames per confidence, the median curvature on frames that saw only the
dashes, and the mean commanded speed (on those frames and on all frames).
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Union

import cv2
import numpy as np

from core import car_specs
from core.controls import Command
from driver.camera import car_calibration, load_camera
from driver.driver import Driver
from driver.lane import Confidence
from driver.params import Calibration, Params, load_params
from driver.recording import read_commands, read_times


def _mean(values) -> float:
    """The mean, NaN for no values."""
    return float(np.mean(values)) if len(values) else math.nan


def replay_stats(frames: Iterable[np.ndarray], params: Params, fps: float,
                 camera: Optional[str] = None, commands: Optional[List[Command]] = None,
                 calibration: Optional[Calibration] = None, times: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Run a fresh driver over the frames and summarize what it saw.
    times: when each frame was taken (s); without them the frames came at fps.
    commands: the recorded run's commands: they moved the car, so the driver's memory of the
    path (along_path) moves by them and not by what this driver would have done.
    calibration: the camera the run drove with (from its camera file), else the named one."""
    driver = Driver(params, camera)
    if calibration is not None:
        driver.set_calibration(calibration)
    counts = {c: 0 for c in Confidence}
    dash_curv, dash_speed, speeds = [], [], []
    n = 0
    when = times if times is not None else (i / fps for i in itertools.count())
    for i, (t, frame) in enumerate(zip(when, frames)):
        if commands is not None and 0 < i <= len(commands):
            driver.ran(commands[i - 1])
        r = driver.step(frame, t)
        n += 1
        counts[r.confidence] += 1
        speeds.append(r.command.speed)
        if r.confidence == Confidence.DASHES:
            dash_curv.append(r.lane.curvature)
            dash_speed.append(r.command.speed)
    stats: Dict[str, float] = {"frames": n}
    for c in Confidence:
        stats[f"share_{c.name}"] = counts[c] / n if n else 0.0
    stats["dashes_median_curvature"] = float(np.median(dash_curv)) if dash_curv else math.nan
    stats["dashes_mean_speed"] = _mean(dash_speed)
    stats["mean_speed"] = _mean(speeds)
    return stats


def camera_file_for(video: Union[str, Path]) -> Optional[Path]:
    """The camera file a car recording keeps next to its videos (car_X_camera.json), if any."""
    video = Path(video)
    stem = video.stem
    for tail in ("_original", "_overlay"):
        if stem.endswith(tail):
            stem = stem[: -len(tail)]
    path = video.with_name(f"{stem}_camera.json")
    return path if path.exists() else None


def _video_frames(path: str) -> Iterator[np.ndarray]:
    """The video's frames one by one."""
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def main(argv=None) -> int:
    """The command line: replay a recording with its own times, commands and camera, and print the statistics."""
    ap = argparse.ArgumentParser(description="What the driver sees on a recorded video.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--params", help="driver parameters (JSON); default: the built-in ones")
    ap.add_argument("--camera", help="camera calibration (default: the default camera)")
    ap.add_argument("--fps", type=float, help="frame rate of the recording (default: the times in --commands, else what "
                                              "the video says)")
    ap.add_argument("--commands", help="the recorded run's CSV: when each frame was taken, and what the car did: the memory "
                                       "of the path (along_path) moves by it")
    ap.add_argument("--camera-file", help="the run's camera (mount and lens); default: the car_X_camera.json "
                                          "next to the video, when there is one")
    args = ap.parse_args(argv)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"error: cannot open {args.video}", file=sys.stderr)
        return 2
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or car_specs.VIDEO_FPS
    cap.release()
    params = load_params(args.params) if args.params else Params()
    commands = read_commands(args.commands) if args.commands else None
    times = read_times(args.commands) if args.commands and not args.fps else None
    camera_file = args.camera_file or camera_file_for(args.video)
    calibration = None
    if camera_file:
        mount, lens = load_camera(camera_file)
        calibration = car_calibration(mount, lens)
        print(f"camera from {camera_file}: horizon row {mount.horizon_row:.1f}, yaw {mount.yaw_deg:+.2f} deg, "
              f"{'with' if lens else 'no'} lens")
    stats = replay_stats(_video_frames(args.video), params, fps, args.camera, commands, calibration, times)
    for key, value in stats.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
