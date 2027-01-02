"""Offline Web input, local video matching and original-frame projection."""

import cv2
import numpy as np
import pytest
from PIL import Image

from src.mer import clip_source as cs
from src.mer.app_engine import back_project
from src.mer.runtime import read_pair


def test_projection_is_inverse_and_handles_roll():
    m = cv2.getRotationMatrix2D((195.0, 128.0), 10.5, 0.23)
    x = np.array([[155, 102], [213, 129], [224, 191]], dtype=float)
    projected = x @ m[:, :2].T + m[:, 2]
    np.testing.assert_allclose(back_project(m, projected), x, atol=1e-10)


def test_sparse_folder_selects_true_frame_identifiers(tmp_path):
    for n in (5, 12, 100):
        Image.new("RGB", (12, 18), (0, n, 33)).save(tmp_path / f"图像{n}.png")
    src = cs.open_source(tmp_path / "图像100.png", [])
    assert src.frame_no(1) == 12 and src.index(100) == 2
    with pytest.raises(ValueError, match="第 6 帧"):
        src.index(6)
    clip, fold = src.clip(None, 1, 5, 100)
    assert not fold and not clip.sample_id
    player = cs.Player(src)
    try:
        for i, frame in zip([0, 2], read_pair(clip), strict=True):
            np.testing.assert_array_equal(player.read(i), frame)
    finally:
        player.close()


def test_same_basename_and_multiple_partb_events(tmp_path):
    events = [
        cs.Event("casme2/sub19/EP02_01", 91, 151, ""),
        cs.Event("casme2/sub23/EP02_01", 36, 130, ""),
        cs.Event("partb/s24/anger1_2", 201, 211, ""),
        cs.Event("partb/s24/anger1_1", 120, 130, ""),
    ]
    assert cs.known_events(tmp_path / "EP02_01.avi", events) == []
    assert cs.known_events(tmp_path / "sub23" / "EP0201.avi", events) == [events[1]]
    assert cs.known_events(tmp_path / "24_0401girlcrashing.avi", events) == events[2:][::-1]


def test_moved_recording_and_numbering(tmp_path, monkeypatch):
    p = tmp_path / "随意改名.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (96, 64))
    assert writer.isOpened()
    for n in range(8):
        writer.write(np.full((64, 96, 3), 15 + n * 20, dtype=np.uint8))
    writer.release()
    event = cs.Event("casme2/sub19/EP02_01", 120, 127, "")
    original = tmp_path / "sub19/EP02_01.avi"
    original.parent.mkdir()
    original.write_bytes(p.read_bytes())
    monkeypatch.setattr(cs, "local_recordings", lambda: {original.stat().st_size: [original]})
    src = cs.open_source(p, [event])
    assert src.events == (event,)
    assert src.bounds(event) == (120, 120, 127, True)
    clip, fold = src.clip(event, 120, 120, 125)
    assert fold == "sub19"
    player = cs.Player(src)
    try:
        a, b = read_pair(clip)
        np.testing.assert_array_equal(player.read(5), b)
        np.testing.assert_array_equal(player.read(0), a)
    finally:
        player.close()


def test_compressed_timebase_retains_original_event_identity(tmp_path):
    event = cs.Event("casme2/sub19/EP02_01", 91, 151, "")
    src = cs.Source(tmp_path / "EP02_01.avi", None, range(26), 30.0, (event,), 200.0)
    first, a, b, matched = src.bounds(event)
    assert matched and (first, a, b) == (1, 15, 23)
    assert src.clip(event, first, a, b)[1] == "sub19"


def test_compressed_copy_uses_recording_timebase(tmp_path, monkeypatch):
    path = tmp_path / "重命名.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (96, 64))
    assert writer.isOpened()
    for n in range(29):
        writer.write(np.full((64, 96, 3), 5 * n, dtype=np.uint8))
    writer.release()
    event = cs.Event("casme2/sub13/EP03_01", 31, 115, "")
    compressed = tmp_path / "CASME2_compressed/sub13/EP03_01.avi"
    compressed.parent.mkdir(parents=True)
    compressed.write_bytes(path.read_bytes())
    original = tmp_path / "CASME2-RAW/sub13/EP03_01.avi"
    original.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(original), cv2.VideoWriter_fourcc(*"MJPG"), 140.964, (96, 64))
    assert writer.isOpened()
    writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(cs, "local_recordings", lambda: {compressed.stat().st_size: [compressed]})
    source = cs.open_source(path, [event])
    assert source.events == (event,)
    assert source.bounds(event) == (1, 7, 25, True)
