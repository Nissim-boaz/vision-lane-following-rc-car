"""
The times of the pictures in a saved mp4: each is shown for as long as it lasted.

OpenCV writes a video at one frame rate, which has to be known before the first picture. The recordings of the car hold 20
to 25 pictures a second, which came unevenly (40 drives of 2026-12-24/25), and they said 20: they played up to a quarter
too slowly, and a lap of 16.6 s took 20 s on the screen. So the times are put in when the video is complete.

Only the list of contents (the box "moov") is written anew, behind the old one. The pictures stay where they are.
"""

from __future__ import annotations

import errno
import struct
from itertools import groupby
from pathlib import Path
from typing import BinaryIO, Iterator, List, Sequence, Tuple, Union

import numpy as np

HOLDERS = (b"moov", b"trak", b"edts", b"mdia", b"minf", b"stbl")      # the boxes that hold the boxes below
TICKS_S = 10000             # a picture's time is written in ticks of 0.1 ms


def set_durations(path: Union[str, Path], seconds: Sequence[float]) -> None:
    """Show each picture of the video for so long (one number per picture, in order). ValueError, and the file stays as
    it was, when it has another number of pictures, is not complete, or is no video as OpenCV writes it (one track, no
    sound, the pictures stored in the order they are shown)."""
    if not len(seconds):
        raise ValueError("no times")
    ends = np.rint(np.cumsum(seconds) * TICKS_S).astype(int)                 # (rounded once: small errors do not add up)
    try:
        with open(path, "rb") as f:
            at, end, content = _contents(f)
        new = _box(b"moov", _timed(content, np.maximum(1, np.diff(ends, prepend=0)).tolist()))
    except struct.error as exc:
        raise ValueError(f"not a video as expected: {exc}") from exc
    # the new list first, then the old one becomes free space: the file can be played at every moment
    with open(path, "r+b", buffering=0) as f:
        f.seek(end)
        try:
            if f.write(new) < len(new):
                raise OSError(errno.ENOSPC, "the disk is full")
        except OSError:
            f.truncate(end)                             # (half a list there would spoil the next try)
            raise
        f.seek(at + 4)
        f.write(b"free")


def _contents(f: BinaryIO) -> Tuple[int, int, bytes]:
    """Where the file's "moov" box is, where the file ends, and what is in the box. ValueError when the file is not
    complete.

        walk the boxes of the file from its start, each one: 4 bytes size, 4 bytes name, content
            size 1: the real size is the 8 bytes behind the name
            a size too small or past the end of the file: stop
            keep the first "moov" box
            jump ahead by the size
        fail when no "moov" was found or the boxes do not end exactly at the end of the file"""
    end, at, found = f.seek(0, 2), 0, None
    while at < end:
        f.seek(at)
        size, name = struct.unpack(">I4s", f.read(8))
        if size == 1:                                   # a long box (over 4 GB) has its size behind its name
            size = struct.unpack(">Q", f.read(8))[0]
        if size < 8 or at + size > end:
            break
        if name == b"moov" and found is None:
            found = f.read(size - 8), at
        at += size
    if found is None or at != end:                      # (a list behind a box that was cut off is not found)
        raise ValueError("not a complete mp4 file")
    return found[1], end, found[0]


def _boxes(content: bytes) -> Iterator[Tuple[bytes, bytes]]:
    """(name, content) of each box in a box."""
    at = 0
    while at < len(content):
        size, name = struct.unpack_from(">I4s", content, at)
        if size < 8 or at + size > len(content):
            raise ValueError("a broken mp4 file")
        yield name, content[at + 8:at + size]
        at += size


def _box(name: bytes, content: bytes) -> bytes:
    """A box: its size (with the 8 bytes of the header), its name and its content."""
    return struct.pack(">I4s", len(content) + 8, name) + content


def _timed(content: bytes, ticks: List[int]) -> bytes:
    """What is in "moov" (or in a box in it), with the times of the pictures in ticks.

        for each box inside:
            a box that holds other boxes (HOLDERS): rewrite what is in it, the same way
            any other box: _changed gives its new content
        fail when there is more than one track"""
    out, tracks = b"", 0
    for name, box in _boxes(content):
        tracks += name == b"trak"
        out += _box(name, _timed(box, ticks) if name in HOLDERS else _changed(name, box, ticks))
    if tracks > 1:
        raise ValueError("more than one track")
    return out


def _changed(name: bytes, box: bytes, ticks: List[int]) -> bytes:
    """The four boxes that hold a length, the one with the times and all others, which stay."""
    if name in (b"mvhd", b"tkhd", b"mdhd") and box[0] != 0:
        raise ValueError("a file with 64-bit times")
    if name == b"ctts":                                 # (an H.264 file, as other programs write them)
        raise ValueError("pictures stored in another order than they are shown")
    millis = round(sum(ticks) * 1000 / TICKS_S)
    if name == b"stsz" and struct.unpack_from(">I", box, 8)[0] != len(ticks):
        raise ValueError(f"{len(ticks)} times for {struct.unpack_from('>I', box, 8)[0]} pictures")
    if name == b"mvhd":
        return box[:12] + struct.pack(">II", 1000, millis) + box[20:]
    if name == b"tkhd":
        return box[:20] + struct.pack(">I", millis) + box[24:]
    if name == b"elst":
        return struct.pack(">IIIII", 0, 1, millis, 0, 1 << 16)
    if name == b"mdhd":
        return box[:12] + struct.pack(">II", TICKS_S, sum(ticks)) + box[20:]
    if name == b"stts":
        runs = [(len(list(same)), lasted) for lasted, same in groupby(ticks)]
        return struct.pack(">II", 0, len(runs)) + b"".join(struct.pack(">II", *run) for run in runs)
    return box
