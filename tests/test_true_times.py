"""tools/true_times.py: an older recording of the car plays as fast as the car drove."""
import csv

import cv2
import numpy as np
import pytest

from tools.true_times import main

TIMES = [5.0, 5.033, 5.1, 5.133, 5.45]


def old_recording(tmp_path, stem="car_1", pictures=len(TIMES)):
    """As the car's window wrote it before 2026-12-25: 20 pictures a second, the true times only in the CSV."""
    for name in ("original", "overlay"):
        out = cv2.VideoWriter(str(tmp_path / f"{stem}_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48))
        for i in range(pictures):
            out.write(np.full((48, 64, 3), 40 * i, np.uint8))
        out.release()
    with open(tmp_path / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["time", "frame", "wheel", "speed", "center_offset"])
        rows.writerows([t, i, 50, 0, ""] for i, t in enumerate(TIMES))
    return tmp_path / f"{stem}.csv"


def played(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while cap.read()[0]:
        out.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release()
    return out


def test_both_videos_get_the_times_of_the_csv(tmp_path, capsys):
    path = old_recording(tmp_path)
    assert main([str(path)]) == 0
    for name in ("original", "overlay"):
        assert played(tmp_path / f"car_1_{name}.mp4") == pytest.approx(np.array(TIMES) - 5.0, abs=0.001)
    assert "car_1_overlay.mp4: 0.5 s, 10.0 pictures a second" in capsys.readouterr().out


def test_a_recording_that_does_not_fit_is_said_and_the_others_are_done(tmp_path, capsys):
    wrong, right = old_recording(tmp_path, "car_1", pictures=3), old_recording(tmp_path, "car_2")
    was = (tmp_path / "car_1_original.mp4").read_bytes()
    assert main([str(wrong), str(right), str(tmp_path / "car_3.csv")]) == 1
    assert (tmp_path / "car_1_original.mp4").read_bytes() == was
    assert played(tmp_path / "car_2_original.mp4")[-1] == pytest.approx(0.45, abs=0.001)
    said = capsys.readouterr().out
    assert "car_1_original.mp4: not changed" in said and "car_3.csv: not found" in said
