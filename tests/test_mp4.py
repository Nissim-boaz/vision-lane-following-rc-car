"""The times of the pictures in a saved mp4 (core/mp4.py): each is shown for as long as it lasted."""
import io
import struct

import cv2
import numpy as np
import pytest

from core import mp4
from core.mp4 import set_durations


def video(path, n=8, fps=20.0):
    """n different grey pictures at one frame rate, as the recorder writes them."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n):
        out.write(np.full((48, 64, 3), 20 + 25 * i, np.uint8))
    out.release()
    return path


def shown(path):
    """[(the time a picture comes, its grey)] as a player reads them."""
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return out
        out.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, float(frame.mean())))


def contents(path):
    """The file's list of contents, and where it is and ends."""
    with open(path, "rb") as f:
        at, _, content = mp4._contents(f)
    return content, at, at + 8 + len(content)


def lengths(path):
    """How long the file says it is (s): the whole, its track, its pictures."""
    def box(name, content=contents(path)[0]):
        for n, inside in mp4._boxes(content):
            found = inside if n == name else box(name, inside) if n in mp4.HOLDERS else None
            if found:
                return found
    (whole_s, whole), (pictures_s, pictures) = (struct.unpack(">II", box(name)[12:20]) for name in (b"mvhd", b"mdhd"))
    return [whole / whole_s, struct.unpack(">I", box(b"tkhd")[20:24])[0] / whole_s, pictures / pictures_s]


LASTED = [0.033, 0.067, 0.033, 0.4, 0.033, 0.033, 0.071, 0.05]


def test_each_picture_comes_at_its_own_time(tmp_path):
    path = video(tmp_path / "a.mp4")
    before = shown(path)
    set_durations(path, LASTED)
    after = shown(path)
    assert [t for t, _ in after] == pytest.approx(np.r_[0, np.cumsum(LASTED)[:-1]], abs=0.001)
    assert [grey for _, grey in after] == [grey for _, grey in before]          # the same pictures
    assert cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) == pytest.approx(8 / sum(LASTED), rel=0.01)
    assert lengths(path) == pytest.approx([sum(LASTED)] * 3, abs=0.001)


def test_the_times_can_be_set_again(tmp_path):
    path = video(tmp_path / "a.mp4")
    set_durations(path, [0.5] * 8)
    set_durations(path, LASTED)
    assert [t for t, _ in shown(path)] == pytest.approx(np.r_[0, np.cumsum(LASTED)[:-1]], abs=0.001)


@pytest.mark.parametrize("lasted", [LASTED[:-1], LASTED + [0.1], []])
def test_another_number_of_pictures_leaves_the_file_as_it_was(tmp_path, lasted):
    path = video(tmp_path / "a.mp4")
    was = path.read_bytes()
    with pytest.raises(ValueError):
        set_durations(path, lasted)
    assert path.read_bytes() == was


@pytest.mark.parametrize("content", [b"", b"no video at all, just a text", b"\0\0\0\x10ftypisom\0\0\2\0"])
def test_a_file_that_is_no_such_video_is_left_as_it_was(tmp_path, content):
    path = tmp_path / "a.mp4"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        set_durations(path, LASTED)
    assert path.read_bytes() == content


@pytest.mark.parametrize("change, said", [
    (lambda c: c + b"".join(mp4._box(n, b) for n, b in mp4._boxes(c) if n == b"trak"), "more than one track"),
    (lambda c: c.replace(b"mvhd\0", b"mvhd\1"), "64-bit"),
    (lambda c: c.replace(b"stsc", b"ctts"), "another order"),       # as in an H.264 file of another program
])
def test_a_video_of_another_kind_is_left_as_it_was(tmp_path, change, said):
    path = video(tmp_path / "a.mp4")
    (content, at, end), data = contents(path), path.read_bytes()
    path.write_bytes(data[:at] + mp4._box(b"moov", change(content)) + data[end:])
    was = path.read_bytes()
    assert was != data
    with pytest.raises(ValueError, match=said):
        set_durations(path, LASTED)
    assert path.read_bytes() == was


def test_a_full_disk_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    class FullDisk(io.FileIO):
        def write(self, data):
            return super().write(data[:300])

    path = video(tmp_path / "a.mp4")
    was = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(mp4, "open", lambda p, mode, **k: FullDisk(p, "r+") if "+" in mode else open(p, mode), raising=False)
        with pytest.raises(OSError, match="disk is full"):
            set_durations(path, LASTED)
    assert path.read_bytes() == was
    set_durations(path, LASTED)
    assert len(shown(path)) == 8


def test_a_file_with_half_a_list_at_its_end_is_left_as_it_was(tmp_path):
    """The power went while the new list was written. A list behind that half would not be found, and the old one would be gone."""
    path = video(tmp_path / "a.mp4")
    path.write_bytes(path.read_bytes() + struct.pack(">I4s", 5000, b"moov") + b"\0" * 700)
    was = path.read_bytes()
    with pytest.raises(ValueError, match="not a complete"):
        set_durations(path, LASTED)
    assert path.read_bytes() == was and len(shown(path)) == 8
