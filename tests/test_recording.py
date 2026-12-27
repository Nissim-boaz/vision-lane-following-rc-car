import csv, time, cv2, numpy as np, pytest
from core.controls import Command
from driver.driver import DriveResult
from driver.lane import Confidence, LaneEstimate
from driver import recording
from driver.recording import BackgroundRecorder, Recorder

def result(offset):
    lane = LaneEstimate(np.zeros((0, 2)), Confidence.DASHES, offset, (0.0, 25.0), 0.0, 30.0)
    return DriveResult(Command(55, 60), np.array([[320, 350], [330, 200]], float), offset,
                       Confidence.DASHES, np.zeros((400, 320, 3), np.uint8), lane)

def test_writes_original_overlay_and_csv(tmp_path):
    frame = np.full((360, 640, 3), 90, np.uint8)
    with Recorder(tmp_path, "race", 25.0, (640, 360), original=True) as rec:
        for i in range(10):
            shown = rec.write(frame, result(0.1 if i % 2 else None), i / 25, i)
    assert shown.shape == frame.shape and not np.array_equal(shown, frame)
    rows = list(csv.DictReader(open(tmp_path / "race.csv")))
    assert len(rows) == 10 and rows[0]["center_offset"] == "" and float(rows[1]["center_offset"]) == 0.1
    for name in ("race_original.mp4", "race_overlay.mp4"):
        assert int(cv2.VideoCapture(str(tmp_path / name)).get(cv2.CAP_PROP_FRAME_COUNT)) == 10

def test_no_original_video_unless_asked(tmp_path):
    with Recorder(tmp_path, "clip", 25.0, (640, 360)) as rec:
        rec.write(np.zeros((360, 640, 3), np.uint8), result(None), 0.0, 0)
    assert not (tmp_path / "clip_original.mp4").exists()


def test_a_background_recording_is_the_same_recording(tmp_path):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), np.uint8) for _ in range(6)]
    with Recorder(tmp_path, "now", 25.0, (640, 360), original=True) as rec:
        for i, f in enumerate(frames):
            rec.write(f, result(i / 10), i / 25, i)
    with BackgroundRecorder(Recorder(tmp_path, "later", 25.0, (640, 360), original=True)) as rec:
        for i, f in enumerate(frames):
            rec.write(f, result(i / 10), i / 25, i)
    assert (tmp_path / "now.csv").read_text() == (tmp_path / "later.csv").read_text()
    for name in ("original", "overlay"):
        a, b = (cv2.VideoCapture(str(tmp_path / f"{stem}_{name}.mp4")) for stem in ("now", "later"))
        for _ in frames:
            assert np.array_equal(a.read()[1], b.read()[1])


class SlowRecorder:
    """Takes 50 ms a frame; fails on the frame numbered fail_at."""
    def __init__(self, fail_at=None):
        self.rows, self.fail_at, self.closed = [], fail_at, 0

    def write(self, frame, result, t, index):
        time.sleep(0.05)
        if index == self.fail_at:
            raise OSError("disk full")
        self.rows.append(index)

    def close(self):
        self.closed += 1


def test_the_driving_does_not_wait_for_the_background_recording():
    slow = SlowRecorder()
    rec = BackgroundRecorder(slow)
    at = time.perf_counter()
    for i in range(6):
        rec.write(None, None, 0.0, i)
    assert time.perf_counter() - at < 0.1
    rec.close()                                      # every frame is saved before the files close
    rec.close()
    assert slow.rows == list(range(6)) and slow.closed == 1


def test_a_failed_background_recording_does_not_stop_the_driving_and_says_so_at_the_end():
    slow = SlowRecorder(fail_at=1)
    rec = BackgroundRecorder(slow, max_waiting=2)
    for i in range(8):                               # more than may wait: the failure must not block these
        rec.write(None, None, 0.0, i)
    with pytest.raises(OSError, match="disk full"):
        rec.close()
    assert slow.rows == [0] and slow.closed == 1


def played(path):
    """When a player shows each picture of the video (s)."""
    cap, out = cv2.VideoCapture(str(path)), []
    while cap.read()[0]:
        out.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release()
    return out


def record(tmp_path, times, fps=20.0):
    with Recorder(tmp_path, "car", fps, (640, 360), original=True) as rec:
        for i, t in enumerate(times):
            rec.write(np.full((360, 640, 3), 10 * i, np.uint8), result(None), t, i)
    return [tmp_path / "car_original.mp4", tmp_path / "car_overlay.mp4"]


def test_a_live_recording_plays_as_fast_as_the_car_drove(tmp_path):
    """The camera's pictures come unevenly, 20-25 a second, and the videos said 20: a lap of 16.6 s took 20 s."""
    times = [3.0, 3.033, 3.1, 3.133, 3.4, 3.433]
    for path in record(tmp_path, times):
        assert played(path) == pytest.approx(np.array(times) - 3.0, abs=0.001)


def test_an_outage_of_the_video_is_cut_out(tmp_path):
    times = [8.0, 8.04, 38.04, 38.08]
    for path in record(tmp_path, times):
        assert played(path) == pytest.approx([0.0, 0.04, 0.09, 0.13], abs=0.001)


def test_every_picture_is_shown_even_at_the_time_of_the_last_one():
    assert recording.durations([1.0, 1.0, 1.04], fps=20.0) == pytest.approx([0.05, 0.04, 0.05])


def test_a_recording_at_one_frame_rate_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setattr(recording, "set_durations", lambda *a: pytest.fail("the file is right as it is"))
    for path in record(tmp_path, [i / 25 for i in range(6)], fps=25.0):
        assert cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) == 25


@pytest.mark.parametrize("why, again", [(OSError("disk full"), True), (ValueError("40 times for 41 pictures"), False)])
def test_a_video_whose_times_cannot_be_set_is_kept(tmp_path, monkeypatch, capsys, why, again):
    def fails(path, lasted):
        raise why
    monkeypatch.setattr(recording, "set_durations", fails)
    for path in record(tmp_path, [0.0, 0.03, 0.1]):
        assert len(played(path)) == 3
    said = capsys.readouterr().out
    assert "car_original.mp4 plays at 20 pictures a second" in said and str(why) in said
    assert ("tools.true_times" in said) == again                # the tool has the same times: no help when they do not fit


def test_a_recording_without_a_picture_can_be_closed(tmp_path):
    record(tmp_path, [])
