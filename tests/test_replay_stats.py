import math

from driver.birdseye import BirdsEye
from tests.synth import make_bev, render_frame
from tests.traced_world import traced_params as Params
from tools.replay_stats import replay_stats

P = Params()


def test_replay_counts_confidences_and_speed():
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    stats = replay_stats([frame] * 30, P, 20.0)
    assert stats["frames"] == 30
    assert stats["share_BOTH_EDGES"] > 0.5
    assert 0 < stats["mean_speed"] <= 70
    assert abs(sum(stats[f"share_{c}"] for c in ("BOTH_EDGES", "DASHES", "ONE_EDGE", "LOST")) - 1) < 1e-9


def test_replay_of_no_frames_is_empty():
    stats = replay_stats([], P, 20.0)
    assert stats["frames"] == 0
    assert math.isnan(stats["mean_speed"])


def test_replay_uses_the_recorded_camera(monkeypatch):
    import numpy as np
    import tools.replay_stats as rs
    from core.lens import Lens
    from driver.camera import Mount, car_calibration
    made = []
    real = rs.Driver
    monkeypatch.setattr(rs, "Driver", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    K = np.array([[610.0, 0, 640.0], [0, 610.0, 360.0], [0, 0, 1]])
    lens = Lens((1280, 720), K, np.array([-0.3, 0.1, 0, 0, 0]), 0.4)
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    replay_stats([frame] * 3, P, 20.0, calibration=car_calibration(Mount(204.0), lens))
    assert made[0].birdseye.lens is not None


def test_replay_moves_the_memory_by_the_recorded_commands(monkeypatch):
    """The car moved under the recorded commands, not under what this driver would have done."""
    import tools.replay_stats as rs
    from core.controls import Command
    told = []
    monkeypatch.setattr(rs.Driver, "ran", lambda self, cmd: told.append(cmd))
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    recorded = [Command(60, 40), Command(40, 30), Command(50, 20)]
    replay_stats([frame] * 3, P, 20.0, commands=recorded)
    assert told == recorded[:2]              # before each frame, the command that ran since the last one


def test_the_frames_come_at_the_times_of_the_csv_or_else_at_the_videos_rate(tmp_path, monkeypatch):
    """A car's recording: 20-25 pictures a second, unevenly. At 20 a second the driver's clock ran up to a quarter too slowly."""
    import cv2
    import numpy as np
    import tools.replay_stats as rs
    out = cv2.VideoWriter(str(tmp_path / "car_1_original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for _ in range(4):
        out.write(np.full((360, 640, 3), 120, np.uint8))
    out.release()
    (tmp_path / "car_1.csv").write_text("time,frame,wheel,speed,center_offset\n"
                                        "5.0,0,50,8,\n5.033,1,50,8,\n5.1,2,50,8,\n5.14,3,50,8,\n", encoding="utf-8")
    came, step = [], rs.Driver.step
    monkeypatch.setattr(rs.Driver, "step", lambda self, frame, t: came.append(t) or step(self, frame, t))
    video, csv = str(tmp_path / "car_1_original.mp4"), str(tmp_path / "car_1.csv")
    for more, times in ((["--commands", csv], [5.0, 5.033, 5.1, 5.14]), ([], [0, 0.04, 0.08, 0.12]),
                        (["--commands", csv, "--fps", "10"], [0, 0.1, 0.2, 0.3])):
        came.clear()
        assert rs.main(["--video", video, *more]) == 0
        assert np.allclose(came, times), more


def test_the_camera_file_next_to_a_recording_is_found(tmp_path):
    from driver.camera import camera_file_for
    video = tmp_path / "car_20261216_101010_original.mp4"
    assert camera_file_for(video) is None
    (tmp_path / "car_20261216_101010_camera.json").write_text("{}")
    assert camera_file_for(video) == tmp_path / "car_20261216_101010_camera.json"


def test_two_versions_are_compared_frame_by_frame(tmp_path, capsys):
    import cv2
    import tools.replay_stats as rs
    video, before = str(tmp_path / "car_1_original.mp4"), str(tmp_path / "before.csv")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360))
    frame = render_frame(make_bev(P, style="white"), BirdsEye(P, P.calibration()))
    for _ in range(10):
        out.write(frame)
    out.release()
    assert rs.main(["--video", video, "--csv", before]) == 0
    assert rs.main(["--video", video, "--compare", before]) == 0
    assert "the same command in all 10 frames" in capsys.readouterr().out
    slower = tmp_path / "slower.json"
    slower.write_text('{"speed_max": 5.0}')
    assert rs.main(["--video", video, "--params", str(slower), "--compare", before]) == 1
    assert "another command in " in capsys.readouterr().out
    lines = (tmp_path / "before.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "other.csv").write_text("".join(lines[:6]), encoding="utf-8")
    assert rs.main(["--video", video, "--compare", str(tmp_path / "other.csv")]) == 2
    assert "not the same video" in capsys.readouterr().err
