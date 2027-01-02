"""File and dataset adapters for the two-pane app. No emotion labels are needed."""

from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import MANIFESTS, ROOT, read_csv
from .runtime import IMAGE_EXT, VIDEO_EXT, Clip, frame_paths

# CAS(ME)^2code_final.xlsx / naming rule2: recording prefix -> clip prefix.
RECORDINGS = {
    "0101": "disgust1",
    "0102": "disgust2",
    "0401": "anger1",
    "0402": "anger2",
    "0502": "happy1",
    "0503": "happy2",
    "0505": "happy3",
    "0507": "happy4",
    "0508": "happy5",
}


@dataclass(frozen=True)
class Event:
    sample_id: str
    onset: int
    offset: int
    path: str

    @property
    def fold(self):
        return self.subject if self.sample_id.startswith("casme2/") else ""

    @property
    def short(self):
        return self.sample_id.split("/")[-1]

    @property
    def subject(self):
        return self.sample_id.split("/")[1]

    @property
    def dataset(self):
        return "CASME II" if self.sample_id.startswith("casme2/") else "CAS(ME)²"


def catalog():
    events = []
    for filename in ("casme2.csv", "partb_inputs.csv"):
        path = MANIFESTS / filename
        if path.is_file():
            for r in read_csv(path):
                events.append(
                    Event(
                        r["sample_id"],
                        int(r["onset"]),
                        int(r["offset"]),
                        Path(r["onset_path"]).parent.as_posix(),
                    )
                )
    return events


def fingerprint(path):
    # Match a copied recording by full contents. Only known sizes need hashing.
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def recording_info(path, items):
    if not path.is_file() or path.suffix.lower() not in VIDEO_EXT:
        return {}
    size = path.stat().st_size
    candidates = local_recordings().get(size, ())
    if not candidates:
        return {}
    signature = fingerprint(path)
    records = [r for r in candidates if fingerprint(r) == signature]
    if not records:
        return {}
    info = {"events": [e.sample_id for r in records for e in known_events(r, items)]}
    recording = records[0]
    if recording.parent.parent.name.lower() == "casme2_compressed":
        ref = recording.parents[2] / "CASME2-RAW" / recording.parent.name / recording.name
        rate = 200.0
        if ref.is_file():
            cap = cv2.VideoCapture(str(ref))
            try:
                actual = cap.get(cv2.CAP_PROP_FPS)
                if 1 <= actual <= 1000:
                    rate = actual
            finally:
                cap.release()
        info["original_fps"] = rate
    return info


@lru_cache(maxsize=1)
def local_recordings():
    by_size = {}
    for directory in ("CASME Ⅱ/CASME2-RAW", "CASME Ⅱ/CASME2_compressed", "CAS(ME)^2/rawvideo"):
        for p in (ROOT / directory).glob("*/*"):
            if p.suffix.lower() in VIDEO_EXT and p.is_file():
                by_size.setdefault(p.stat().st_size, []).append(p)
    return by_size


def known_events(path, items, keys=()):
    """Prefer a recording match; never resolve ambiguous subject IDs by a basename alone."""
    if keys:
        found = sorted([i for i in items if i.sample_id in keys], key=lambda i: i.onset)
        if len(found) > 1 and found[0].subject.startswith("sub"):
            exact = [
                i
                for i in found
                if i.short.lower().replace("_", "") == path.stem.lower().replace("_", "")
            ]
            if len(exact) == 1:
                return exact
        return found
    basename = path.stem.lower()
    pattern = re.fullmatch(r"(\d+)_(\d{4}).*", basename)
    if pattern and pattern[2] in RECORDINGS:
        sub = "s" + pattern[1]
        name = RECORDINGS[pattern[2]]
        return sorted(
            [i for i in items if i.subject == sub and i.short.split("_")[0] == name],
            key=lambda i: i.onset,
        )
    parent = path.parent.name.lower()
    if parent.isnumeric():
        parent = "s" + parent
    match = re.fullmatch(r"(sub\d{2}|s\d+)[_-](.+)", basename)
    if match:
        parent, basename = match.groups()
    if parent.startswith("sub") or re.fullmatch(r"s\d+", parent):
        return [
            i
            for i in items
            if i.subject == parent and i.short.lower().replace("_", "") == basename.replace("_", "")
        ]
    return []


@dataclass(frozen=True)
class Source:
    path: Path
    frames: dict[int, Path] | None
    numbers: tuple[int, ...] | range
    fps: float
    events: tuple[Event, ...]
    original_fps: float | None = None

    @property
    def video(self):
        return self.frames is None

    def frame_no(self, index, first=1):
        return index + first if self.video else self.numbers[index]

    def index(self, number, first=1):
        idx = number - first if self.video else bisect.bisect_left(self.numbers, number)
        if idx < 0 or idx >= len(self.numbers) or self.frame_no(idx, first) != number:
            raise ValueError(f"片段中没有第 {number} 帧，请重新选择。")
        return idx

    def bounds(self, event):
        """First video number, inclusive start/end and whether both boundaries match."""
        first = 1
        if event:
            start, end = event.onset, event.offset
            if self.original_fps:
                start, end = (
                    1 + round((v - 1) * self.fps / self.original_fps) for v in (start, end)
                )
                end = min(len(self.numbers), end)
            elif (
                self.video
                and len(self.numbers) == end - start + 1
                and (self.path.parent.parent.name.lower() != "casme2-raw")
            ):
                first = start
            if start < end:
                try:
                    self.index(start, first)
                    self.index(end, first)
                except ValueError:
                    pass
                else:
                    return first, start, end, True
        return first, self.frame_no(0, first), self.frame_no(len(self.numbers) - 1, first), False

    def clip(self, event, first, onset, current):
        """Exact input pair for exporting a selected frame at native resolution."""
        self.index(onset, first)
        self.index(current, first)
        if onset >= current:
            raise ValueError("当前帧应晚于起始帧。")
        paths = (self.frames[onset], self.frames[current]) if self.frames else None
        return Clip(
            self.path, onset, current, first, indexed_paths=paths
        ), event.fold if event else ""


def open_source(path, items):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ValueError("找不到该文件或目录，请重新选择。")
    if path.is_file() and path.suffix.lower() in IMAGE_EXT:
        path = path.parent
    info = recording_info(path, items)
    events = tuple(known_events(path, items, info.get("events", ())))
    if path.is_dir():
        frames = frame_paths(path)
        if len(frames) < 2:
            raise ValueError("帧目录至少需要两张按帧号命名的图片。")
        fps = (200.0 if events[0].sample_id.startswith("casme2/") else 30.0) if events else 0.0
        return Source(path, frames, tuple(sorted(frames)), fps, events)
    if path.suffix.lower() not in VIDEO_EXT:
        raise ValueError("请选择视频、编号图片或图片序列目录。")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频，请检查格式或文件。")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if count <= 0 or count > 10_000_000:
            count = 0
            while cap.grab():
                count += 1
        if count < 2:
            raise ValueError("视频应至少包含两个可读取的画面。")
        if not np.isfinite(fps) or fps <= 0:
            fps = 0.0
    finally:
        cap.release()
    original_fps = info.get("original_fps")
    if (
        not info
        and events
        and path.parent.parent.name.lower() == "casme2_compressed"
        and 29 <= fps <= 31
    ):
        original_fps = 200.0
    return Source(path, None, range(count), fps, events, original_fps)


class Player:
    """Decode on demand. Long recordings do not accumulate raw frames in memory."""

    def __init__(self, source):
        self.source = source
        self.cap = cv2.VideoCapture(str(source.path)) if source.video else None
        self.last = -1
        self.frame = None

    def read(self, index):
        if not 0 <= index < len(self.source.numbers):
            raise ValueError("播放位置超出片段范围。")
        if index == self.last:
            return self.frame
        if self.cap is None:
            path = self.source.frames[self.source.numbers[index]]
            with Image.open(path) as f:
                rgb = np.array(f.convert("RGB"))
        else:
            if index < self.last or index - self.last > 12:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            else:
                for _ in range(self.last + 1, index):
                    if not self.cap.grab():
                        raise ValueError("视频帧读取失败。")
            ok, img = self.cap.read()
            if not ok:
                raise ValueError("无法定位视频帧，请检查片段是否损坏。")
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.frame = rgb
        self.last = index
        return rgb

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.frame = None
        self.last = -1
