"""Online onset-to-current inference and local deformation peak selection for the Web UI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
import torch

from .clip_source import Player
from .motion import SETTINGS, aligned, motion_channels
from .regions import REGIONS, forward_scores, geometry
from .runtime import LABELS, STAGES


@lru_cache(maxsize=1)
def region_pixels():
    # Motion lives on the 60x60 template, not on the pooled 14x14 classifier grid.
    y, x = np.indices((SETTINGS["size"], SETTINGS["size"]))
    return tuple(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1 for cx, cy, rx, ry in geometry())


def local_strength(strain):
    """Strongest regional 90th percentile; exclude face boundaries and single-pixel spikes."""
    return max(float(np.percentile(strain[m], 90)) for m in region_pixels())


def estimate_peak(frames, fps):
    """Filter a score curve, without reading labels, known apex or predicted classes."""
    # A short triangular window suppresses isolated spikes. A missing observation
    # never becomes a peak, and sparse frames retain their actual time separation.
    radius = max(1, round((fps or 30) * 0.015))
    usable = [row for row in frames if row["status"] == "ok"]
    observations = [row for row in frames if row["strength"] is not None]
    for row in usable:
        neighborhood = [
            (radius + 1 - abs(row["frame"] - other["frame"]), other["strength"])
            for other in observations
            if abs(row["frame"] - other["frame"]) <= radius
        ]
        row["smoothed"] = sum(w * v for w, v in neighborhood) / sum(w for w, _ in neighborhood)
    if not usable or max(row["strength"] for row in usable) <= 1e-7:
        return None
    return max(usable, key=lambda r: (r["smoothed"], r["strength"]))


@dataclass
class Registered:
    raw: np.ndarray
    face: np.ndarray
    matrix: np.ndarray


def register(rgb, detector):
    face, matrix, error = aligned(rgb, detector)
    if not np.isfinite(error):
        raise ValueError("配准残差无效。")
    return Registered(rgb, face, matrix)


@torch.inference_mode()
def classify(reference, current, flow, predictor, times):
    start = perf_counter()
    motion = motion_channels(flow.calc(reference.face, current.face, None))
    t1 = perf_counter()
    inputs = (torch.from_numpy(motion)[None] - predictor.mean) / predictor.std
    t2 = perf_counter()
    output = forward_scores(predictor.model, inputs)
    t3 = perf_counter()
    probs = output.logits[0].softmax(0).tolist()
    weights = output.weights[0].tolist() if output.weights is not None else None
    if (
        not np.isfinite(motion).all()
        or not np.isfinite(probs).all()
        or (weights and not np.isfinite(weights).all())
    ):
        raise ValueError("模型输出异常，请检查画面。")
    info = {
        "status": "ok",
        "strength": local_strength(motion[2]),
        "prediction": LABELS[int(np.argmax(probs))],
        "probabilities": dict(zip(LABELS, probs, strict=True)),
        "region_weights": dict(zip(REGIONS, weights, strict=True)) if weights else None,
    }
    times["motion"] += t1 - start
    times["normalize"] += t2 - t1
    times["forward"] += t3 - t2
    times["output"] += perf_counter() - t3
    return info, motion[2]


def scan_frames(source, first, start, end, engine, predictor, lock, render):
    """Yield matched display pairs as each frame is processed, then a clip decision."""
    times = dict.fromkeys(STAGES, 0.0)
    frames = []
    reader = Player(source)
    reference = None
    try:
        # Start at decoder frame zero as in read_pair; it also avoids approximate
        # keyframe seeks on long recordings. Decode the interval in a single pass.
        if reader.cap is not None:
            tick = perf_counter()
            for _ in range(start):
                if not reader.cap.grab():
                    raise ValueError("无法定位起始帧，请检查视频长度。")
            reader.last = start - 1
            times["read"] += perf_counter() - tick
        for idx in range(start, end + 1):
            tick = perf_counter()
            number = source.frame_no(idx, first)
            raw = reader.read(idx)
            times["read"] += perf_counter() - tick
            row = {"frame": number, "strength": None, "smoothed": None}
            current = field = None
            if reference is not None and raw.shape != reference.raw.shape:
                raise ValueError(f"第 {number} 帧的分辨率与起始帧不一致。")
            if reference is not None and np.array_equal(raw, reference.raw):
                row.update(status="unchanged", strength=0.0)
            else:
                with lock:
                    tick = perf_counter()
                    try:
                        current = register(raw, engine.landmarker.detector)
                    except (ValueError, cv2.error) as exc:
                        if reference is None:
                            raise ValueError(
                                f"起始帧 {number} 未检测到可对齐的人脸，请调整范围。"
                            ) from exc
                        row["status"] = "untracked"
                    times["align"] += perf_counter() - tick
                    if current is not None:
                        if reference is None:
                            reference = current
                            row.update(status="reference", strength=0.0)
                        else:
                            values, field = classify(
                                reference, current, engine.flow, predictor, times
                            )
                            row.update(values)
            frames.append(row)
            images = render(raw, reference, current, field, row.get("region_weights"))
            yield {"type": "frame", "index": idx, "data": row, "images": images}
    finally:
        reader.close()
    tick = perf_counter()
    peak = estimate_peak(frames, source.fps)
    times["output"] += perf_counter() - tick
    times["total"] = sum(times.values())
    yield {
        "type": "complete",
        "result": {
            "onset": frames[0]["frame"],
            "offset": frames[-1]["frame"],
            "apex": peak["frame"] if peak else None,
            "prediction": peak["prediction"] if peak else None,
            "probabilities": peak["probabilities"] if peak else None,
            "region_weights": peak["region_weights"] if peak else None,
            "frames": frames,
            "valid_frames": sum(row["status"] == "ok" for row in frames),
            "model": predictor.name,
            "seed": predictor.seed,
            "held_out": predictor.fold or None,
            "video_first": first if source.video else None,
            "checkpoint_sha256": predictor.checksum,
            "resolution": list(reference.raw.shape[1::-1]),
            "selection": "max_regional_strain_p90_triangular",
            "fps": source.fps or None,
            "smoothing_radius": max(1, round((source.fps or 30) * 0.015)),
            "milliseconds": {name: value * 1000 for name, value in times.items()},
        },
    }
