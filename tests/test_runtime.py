"""Checks on input numbering, real E0/E3 cost terms and per-clip summaries."""

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.mer.benchmark import model_cost
from src.mer.paper import summarize
from src.mer.regions import build_model
from src.mer.runtime import STAGES, Clip, Predictor, frame_paths, read_pair


def test_numeric_ids_missing_frames_and_ambiguity(tmp_path):
    for i in [2, 10, 11]:
        Image.new("RGB", (24, 12), (i, 7, 8)).save(tmp_path / f"图像{i:03d}.png")
    a, b = read_pair(Clip(tmp_path, 2, 10))
    assert a[0, 0, 0] == 2 and b[0, 0, 0] == 10
    with pytest.raises(ValueError, match="缺少第 3 帧"):
        read_pair(Clip(tmp_path, 2, 3))
    with pytest.raises(ValueError, match="起始帧"):
        read_pair(Clip(tmp_path, 10, 2))
    Image.new("RGB", (24, 12)).save(tmp_path / "img2.jpg")
    with pytest.raises(ValueError, match="多张图片"):
        frame_paths(tmp_path)


def test_video_offset_and_failed_decode(tmp_path):
    path = tmp_path / "trimmed.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (96, 64))
    assert writer.isOpened()
    for val in (20, 60, 100, 140, 180):
        writer.write(np.full((64, 96, 3), val, dtype=np.uint8))
    writer.release()
    a, b = read_pair(Clip(path, 124, 127, first=123))
    assert a.mean() == pytest.approx(60, abs=2) and b.mean() == pytest.approx(180, abs=2)
    with pytest.raises(ValueError, match="视频首帧"):
        read_pair(Clip(path, 122, 124, first=123))
    with pytest.raises(ValueError, match="视频已结束"):
        read_pair(Clip(path, 124, 128, first=123))


def test_same_frame_and_malformed_index(tmp_path):
    for i in (1, 2):
        Image.new("RGB", (15, 13)).save(tmp_path / f"img{i}.png")
    with pytest.raises(ValueError, match="完全相同"):
        read_pair(Clip(tmp_path, 1, 2))
    with pytest.raises(ValueError, match="不匹配"):
        read_pair(
            Clip(tmp_path, 1, 2, indexed_paths=(tmp_path / "img2.png", tmp_path / "img1.png"))
        )


def test_recurrent_macs_and_roundtrip(tmp_path):
    costs = {}
    for m in ["E0", "E3"]:
        net = build_model(m).eval()
        predictor = Predictor(m, 42, "", net, torch.zeros(1), torch.ones(1), "test")
        file = tmp_path / (m + ".pt")
        costs[m] = model_cost(predictor, file)
        assert file.stat().st_size == costs[m]["weights_bytes"]
        state = torch.load(file, weights_only=True, map_location="cpu")
        torch.testing.assert_close(state, net.state_dict(), rtol=0, atol=0)
    a, b = costs.values()
    conv = 56**2 * 16 * 3 * 25 + 28**2 * 16 * 16 * (1 + 2 * 9)
    assert a["macs"] == conv + 2 * (5 * 5 * 16 * 3)
    assert b["macs"] - a["macs"] == 4 * 16 * 14 * 14 + 4 * 16 * 3 + 4 * 16 + 4 * 3
    assert b["parameters"] - a["parameters"] == 220
    assert b["tensor_bytes"] - a["tensor_bytes"] == 4 * (220 + 4 * 14 * 14)


def test_paired_timings_not_differences_of_percentiles():
    trials = []
    net = []
    for name, values in [("E0", [1.0, 9.0, 14.0]), ("E3", [12.0, 10.0, 3.0])]:
        for i, v in enumerate(values):
            trials.append(
                {
                    "model": name,
                    "sample_id": str(i),
                    "round": 1,
                    "total_ms": v,
                    **{k + "_ms": v / len(STAGES) for k in STAGES},
                }
            )
            net.append(
                {
                    "model": name,
                    "sample_id": str(i),
                    "round": 1,
                    "call": 1,
                    "network_ms": v / len(STAGES),
                }
            )
    specs = {
        key: {
            "parameters": 1,
            "macs": 1,
            "weights_bytes": 2,
            "tensor_bytes": 1,
            "peak_rss_bytes": 50,
            "warm_rss_bytes": 44,
        }
        for key in ["E0", "E3"]
    }
    result, stages, deltas = summarize(pd.DataFrame(trials), pd.DataFrame(net), specs)
    assert result[0]["total_median_ms"] == 9
    assert deltas[0]["median_ms"] == np.median([11.0, 1.0, -11.0])
    assert sum(r["share"] for r in stages if r["model"] == "E3") == pytest.approx(1.0)
