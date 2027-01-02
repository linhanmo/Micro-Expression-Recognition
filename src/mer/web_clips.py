"""Bounded, per-browser clip storage and input adapters for the browser app."""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image

from .clip_source import Player, catalog, known_events, open_source
from .common import MANIFESTS, ROOT, read_csv
from .runtime import IMAGE_EXT, P6, VIDEO_EXT

MAX_UPLOAD = 256 * 1024 * 1024
MAX_FILES = 2000
MAX_SCAN = 600
MAX_PIXELS = 4096 * 2304
TTL = 30 * 60


def frame_signatures():
    """Identify a sequence by onset pixels only; scanning never requires an annotated apex."""
    return {
        row["sample_id"]: row["onset_sha256"]
        for filename in ("casme2.csv", "partb_inputs.csv")
        if (MANIFESTS / filename).exists()
        for row in read_csv(MANIFESTS / filename)
    }


class Library:
    def __init__(self):
        self.items = catalog()
        self.signatures = frame_signatures()
        by_id = {e.sample_id: e for e in self.items}
        self.samples = {}
        for example in P6["examples"]:
            event = by_id.get(example["id"])
            if event and (ROOT / event.path).is_dir():
                self.samples[event.sample_id] = (event, example["title"])

    def identify(self, source):
        # Browsers usually omit the subject directory. Filenames alone are ambiguous.
        hits = []
        cache = {}

        def digest(number):
            if number not in cache:
                with Image.open(source.frames[number]) as im:
                    cache[number] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            return cache[number]

        for e in self.items:
            sig = self.signatures.get(e.sample_id)
            if sig and e.onset in source.frames and digest(e.onset) == sig:
                hits.append(e)
        if hits:
            fps = 200 if hits[0].subject.startswith("sub") else 30
            return replace(source, events=tuple(hits), fps=fps)
        return source


def numbered(value, label, upper=10_000_000):
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"{label}必须是 0 到 {upper} 之间的整数。")
    return value


def check_image(path):
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("图片分辨率过高，请使用不超过 4096 × 2304 像素的图片。")


def save_upload(files, folder, library):
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"请选择一个视频或 2 至 {MAX_FILES} 张编号图片。")
    # Never turn an incoming name into a server path. Only numeric frame IDs and
    # an allowlisted suffix are used on disk. Keep the display name separately.
    names = [Path((f.filename or "").replace("\\", "/")).name for f in files]
    ext = Path(names[0]).suffix.lower()
    if len(files) == 1 and ext in VIDEO_EXT:
        path = folder / ("clip" + ext)
        files[0].save(path)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("视频无法解码，请检查文件或改用 MP4、AVI 或帧序列。")
            if (
                cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > MAX_PIXELS
                or cap.get(cv2.CAP_PROP_FRAME_COUNT) > 50000
            ):
                raise ValueError("请上传 4K 以内、不超过 50,000 帧的短片段。")
        finally:
            cap.release()
        src = open_source(path, library.items)
        if not src.events or len(src.events) > 1:
            events = known_events(Path(names[0]), library.items, [e.sample_id for e in src.events])
            src = replace(src, events=tuple(events))
        if len(src.numbers) > 50000:
            raise ValueError("视频过长，请截取动作所在片段后重试。")
        return src, names[0][:160]
    if len(files) < 2:
        raise ValueError("请上传一段视频，或同时选择至少两张带有帧号的图片。")
    numbers = set()
    for f, name in zip(files, names, strict=True):
        suffix = Path(name).suffix.lower()
        match = re.search(r"(\d+)$", Path(name).stem)
        if suffix not in IMAGE_EXT or not match:
            raise ValueError("请只选择同一片段的编号图片，例如 img46.jpg 和 img59.jpg。")
        n = numbered(int(match[1]), "帧号")
        if n in numbers:
            raise ValueError(f"第 {n} 帧有多张图片，请只导入一个片段。")
        numbers.add(n)
        path = folder / f"img{n}{suffix}"
        f.save(path)
        check_image(path)
    source = library.identify(open_source(folder, []))
    return source, source.events[0].short if source.events else f"图片序列 · {len(numbers)} 帧"


class OpenClip:
    def __init__(self, owner, source, name, temp=None):
        self.owner = owner
        self.key = secrets.token_urlsafe(20)
        self.source = source
        self.name = name
        self.temp = temp
        self.guard = threading.Lock()
        self.loaded = time.monotonic()
        self.player = Player(source)
        try:
            self.width, self.height = self.player.read(0).shape[1::-1]
        except Exception:
            self.player.close()
            raise

    def description(self):
        s = self.source
        options = []
        for e in s.events or [None]:
            origin, a, b, matched = s.bounds(e)
            options.append(
                {
                    "title": e.short if e else "自选片段",
                    "dataset": e.dataset if e else "",
                    "subject": e.subject if e else "",
                    "matched": matched,
                    "original": [e.onset, e.offset] if e else None,
                    "first": origin,
                    "onset": a,
                    "offset": b,
                }
            )
        return {
            "id": self.key,
            "name": self.name,
            "video": s.video,
            "fps": s.fps,
            "width": self.width,
            "height": self.height,
            "count": len(s.numbers),
            "numbers": None if s.video else list(s.numbers),
            "events": options,
            "compressed": bool(s.original_fps),
        }

    def interval(self, data):
        s = self.source
        i = numbered(data.get("event", 0), "片段序号", max(0, len(s.events) - 1))
        event = s.events[i] if s.events else None
        first = numbered(data.get("first", 1), "首帧号") if s.video else 1
        start = s.index(numbered(data.get("onset"), "起始帧"), first)
        end = s.index(numbered(data.get("offset"), "结束帧"), first)
        if start >= end:
            raise ValueError("起始帧应早于结束帧。")
        if end - start + 1 > MAX_SCAN:
            raise ValueError(f"单次最多分析 {MAX_SCAN} 帧，请缩小起止范围。")
        return event, first, start, end

    def view_pair(self, data):
        event, first, start, end = self.interval(data)
        current = numbered(data.get("current"), "当前帧")
        if not start < self.source.index(current, first) <= end:
            raise ValueError("请选取分析范围内、晚于起始帧的画面。")
        return self.source.clip(event, first, self.source.frame_no(start, first), current)

    def close(self):
        self.player.close()
        if self.temp:
            self.temp.cleanup()


class ClipStore:
    """Keep readers open for playback, and release uploads on clear, expiry or exit."""

    def __init__(self, library, base=None, capacity=12):
        self.library = library
        self.base = base
        self.capacity = capacity
        self.lock = threading.Lock()
        self.clips = {}
        self.stop = threading.Event()
        self.reaper = threading.Thread(target=self._cleanup, daemon=True)
        self.reaper.start()

    def _cleanup(self):
        while not self.stop.wait(60):
            self.expire()

    def expire(self):
        with self.lock:
            now = time.monotonic()
            stale = [
                i for i, c in self.clips.items() if now - c.loaded > TTL and not c.guard.locked()
            ]
            for key in stale:
                self.clips.pop(key).close()

    def upload(self, owner, files):
        temp = TemporaryDirectory(prefix="mer-clip-", dir=self.base)
        try:
            source, name = save_upload(files, Path(temp.name), self.library)
            return self.add(OpenClip(owner, source, name, temp))
        except Exception:
            temp.cleanup()
            raise

    def sample(self, owner, value):
        if not isinstance(value, str) or value not in self.library.samples:
            raise ValueError("样例不可用，请选择其他片段或导入本地文件。")
        e, _ = self.library.samples[value]
        source = open_source(ROOT / e.path, [e])
        return self.add(OpenClip(owner, source, e.short))

    def add(self, item):
        with self.lock:
            if len(self.clips) >= self.capacity:
                item.close()
                raise ValueError("已达到同时打开片段的数量上限，请先移除闲置片段。")
            self.clips[item.key] = item
            return item.description()

    @contextmanager
    def get(self, owner, key, *, remove=False):
        with self.lock:
            item = self.clips.get(key)
            if item is None or item.owner != owner:
                raise LookupError("片段已移除或过期，请重新打开。")
            if remove:
                del self.clips[key]
            item.loaded = time.monotonic()
        with item.guard:
            if not remove and key not in self.clips:
                raise LookupError("片段已移除或过期，请重新打开。")
            try:
                yield item
            finally:
                item.loaded = time.monotonic()
                if remove:
                    item.close()

    def close(self):
        self.stop.set()
        with self.lock:
            for item in self.clips.values():
                with item.guard:
                    item.close()
            self.clips.clear()
