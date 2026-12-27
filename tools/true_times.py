"""
Older recordings of the car at the speed it drove.

    python -m tools.true_times output/car_20261225_132601.csv [more .csv files]

The car's window used to save its videos as if they had 20 pictures a second. They have 20 to 25 from 2026-12-24/25, and 10
to 23 from the drives before, so they play up to a quarter too slowly, or too fast. When each picture was taken is in the
recording's CSV; this puts it into the two videos beside it (_original.mp4, _overlay.mp4). Only their list of contents
changes (core/mp4.py), not the pictures. Recordings made after the drives of 2026-12-25 have the right times already.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from core import car_specs
from core.mp4 import set_durations
from driver.recording import durations, read_times


def main(argv: Optional[List[str]] = None) -> int:
    """The command line: put each recording's own picture times into its two videos (1: one could not be done)."""
    ap = argparse.ArgumentParser(description="Make the videos of the car's older recordings play as fast as it drove.")
    ap.add_argument("recordings", nargs="+", type=Path, help="the recordings' .csv files")
    failed = False
    for path in ap.parse_args(argv).recordings:
        if not path.is_file():
            print(f"{path.name}: not found")
            failed = True
            continue
        lasted = durations(read_times(path), car_specs.VIDEO_FPS)
        for video in (path.with_name(f"{path.stem}_{name}.mp4") for name in ("original", "overlay")):
            try:
                set_durations(video, lasted)
                print(f"{video.name}: {sum(lasted):.1f} s, {len(lasted) / sum(lasted):.1f} pictures a second")
            except (OSError, ValueError) as exc:
                print(f"{video.name}: not changed: {exc}")
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
