"""Local clip input and CPU inference, shared by the desktop app and P6 measurement."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from .common import CONFIG, MANIFESTS, REPORTS, ROOT, digest, read_csv, read_json
from .motion import SETTINGS, aligned, make_flow, motion_channels
from .regions import REGIONS, build_model, forward_scores

P6 = yaml.safe_load((ROOT / "configs/p6.yaml").read_text(encoding="utf-8-sig"))
LABELS = tuple(CONFIG["labels"])
NAMES = ("正性", "负性", "惊讶")
PARTS = ("左眉眼", "右眉眼", "鼻部", "口部")
STAGES = {
    "read": "帧读取",
    "align": "人脸对齐",
    "motion": "运动估计",
    "normalize": "标准化",
    "forward": "网络前向",
    "output": "类别输出",
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".avi", ".mp4", ".mkv", ".mov", ".m4v", ".wmv"}


@dataclass(frozen=True)
class Clip:
    path: Path
    onset: int
    apex: int
    first: int = 1
    sample_id: str = ""
    indexed_paths: tuple[Path, Path] | None = None

    def check(self):
        if not self.path.exists():
            raise FileNotFoundError(f"找不到输入：{self.path}")
        if min(self.onset, self.apex, self.first) < 0 or self.onset >= self.apex:
            raise ValueError("起始帧必须小于峰值帧，帧号不能为负。")
        if self.indexed_paths:
            for p, i in zip(self.indexed_paths, (self.onset, self.apex), strict=True):
                match = re.search(r"(\d+)$", p.stem)
                if p.parent != self.path or not match or int(match[1]) != i:
                    raise ValueError("内置样例的帧号与文件名不匹配。")
        if self.path.is_file():
            if self.path.suffix.lower() not in VIDEO_EXT:
                raise ValueError("请选择视频文件或包含连续图片的目录。")
            if self.onset < self.first:
                raise ValueError("起始帧早于视频首帧，请核对原始帧号。")


def clip_from_row(row):
    a, b = (ROOT / row[name + "_path"] for name in ("onset", "apex"))
    if a.parent != b.parent:
        raise ValueError("两个关键帧不在同一目录。")
    return Clip(
        a.parent,
        int(row["onset"]),
        int(row["apex"]),
        sample_id=row["sample_id"],
        indexed_paths=(a, b),
    )


def examples():
    inputs = {}
    for name in ("casme2.csv", "partb_inputs.csv"):
        if (MANIFESTS / name).exists():
            inputs.update({r["sample_id"]: clip_from_row(r) for r in read_csv(MANIFESTS / name)})
    return [(r["title"], inputs[r["id"]]) for r in P6["examples"] if r["id"] in inputs]


def frame_paths(path: Path):
    """Use the last numeric run, not alphabetical order, and reject ambiguous IDs."""
    paths = {}
    for file in path.iterdir():
        if file.suffix.lower() not in IMAGE_EXT or not file.is_file():
            continue
        match = re.search(r"(\d+)$", file.stem)
        if not match:
            continue
        i = int(match[1])
        if i in paths:
            raise ValueError(f"帧号 {i} 对应多张图片，请保留一套编号。")
        paths[i] = file
    if not paths:
        raise ValueError("目录没有带帧号的图片，请选择包含 img46.jpg 等文件的片段目录。")
    return paths


def read_pair(clip: Clip):
    clip.check()
    indices = (clip.onset, clip.apex)
    if clip.path.is_dir():
        # Manifest inputs already have audited, unambiguous paths. Always decode the two images.
        files = (
            dict(zip(indices, clip.indexed_paths, strict=True))
            if clip.indexed_paths
            else frame_paths(clip.path)
        )
        frames = []
        for idx in indices:
            if idx not in files:
                raise ValueError(f"目录缺少第 {idx} 帧，现有帧号范围 {min(files)}–{max(files)}。")
            try:
                with Image.open(files[idx]) as im:
                    frames.append(np.array(im.convert("RGB")))
            except OSError as exc:
                raise ValueError(f"无法解码图片：{files[idx].name}") from exc
    else:
        # Decode in presentation order from frame zero. Keyframe seeking can be off by one.
        cap = cv2.VideoCapture(str(clip.path))
        try:
            if not cap.isOpened():
                raise ValueError("无法打开视频，请检查编码或文件是否可读。")
            start, end = (n - clip.first for n in indices)
            frames = []
            for i in range(end + 1):
                if not cap.grab():
                    raise ValueError(f"无法读取第 {clip.first + i} 帧，视频已结束或帧损坏。")
                if i in (start, end):
                    ok, pixels = cap.retrieve()
                    if not ok:
                        raise ValueError(f"无法解码第 {clip.first + i} 帧。")
                    frames.append(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    if frames[0].shape != frames[1].shape:
        raise ValueError("两张关键帧的分辨率不同。")
    if np.array_equal(*frames):
        raise ValueError("两帧像素完全相同，请检查起始帧和峰值帧。")
    return tuple(frames)


def set_threads():
    cfg = P6["benchmark"]
    torch.set_num_threads(cfg["torch_threads"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cv2.setNumThreads(cfg["opencv_threads"])
    cv2.ocl.setUseOpenCL(False)


def detector():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    import mediapipe as mp

    weights = ROOT / SETTINGS["model"]
    if not weights.is_file() or digest(weights) != SETTINGS["model_sha256"]:
        raise ValueError("缺少正确的人脸关键点模型，请按 README 准备 face_landmarker.task。")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=weights.read_bytes()), num_faces=1
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


@dataclass
class Predictor:
    name: str
    seed: int
    fold: str
    model: torch.nn.Module
    mean: torch.Tensor
    std: torch.Tensor
    checksum: str

    @property
    def description(self):
        return ("留出 " + self.fold if self.fold else "全源库训练") + f"   /   种子 {self.seed}"


def load_predictor(model_id="E3", seed=42, fold=""):
    """Select without using any evaluation labels. Check the identity before loading."""
    from .loso import RUN
    from .transfer import frozen_models, load_net, source_protocol

    if model_id not in ("E0", "E3") or seed not in CONFIG["experiment"]["seeds"]:
        raise ValueError("请选择已训练的模型和随机种子。")
    if fold:
        proto = source_protocol()
        candidates = [
            r
            for r in read_csv(RUN / "selection.csv")
            if r["experiment"] == model_id and int(r["seed"]) == seed and r["held_out"] == fold
        ]
        if len(candidates) != 1:
            raise ValueError(f"未找到 {fold} 对应的折外模型。")
        record = candidates[0]
        path = ROOT / record["directory"] / "best.pt"
        if digest(path) != record["checkpoint_sha256"]:
            raise ValueError("折外权重摘要不匹配。")
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["metadata"]
        if (
            meta["protocol_id"] != proto["protocol_id"]
            or meta["held_out"] != fold
            or meta["subjects"]["test"] != [fold]
            or fold in meta["subjects"]["train"] + meta["subjects"]["val"]
            or meta["seed"] != seed
            or meta["experiment"] != model_id
            or state["epoch"] != int(record["best_epoch"])
        ):
            raise ValueError("折外权重与受试者或训练协议不匹配。")
        model = build_model(model_id)
        model.load_state_dict(state["model"], strict=True)
        mean, std = state["mean"], state["std"]
    else:
        ref, frozen = frozen_models()
        record = next(
            r for r in frozen["models"] if r["experiment"] == model_id and r["seed"] == seed
        )
        model, mean, std = load_net(record, "cpu", ref)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("模型中的标准化参数无效。")
    return Predictor(model_id, seed, fold, model.eval(), mean, std, record["checkpoint_sha256"])


@dataclass
class Result:
    clip: Clip
    model: str
    seed: int
    fold: str
    checksum: str
    faces: tuple[np.ndarray, np.ndarray]
    motion: np.ndarray
    inputs: torch.Tensor
    prediction: int
    probabilities: list[float]
    weights: list[float] | None
    times: dict[str, float]

    def record(self):
        return {
            "input": self.clip.sample_id or self.clip.path.name,
            "onset": self.clip.onset,
            "apex": self.clip.apex,
            "video_first": self.clip.first if self.clip.path.is_file() else None,
            "model": self.model,
            "seed": self.seed,
            "held_out": self.fold or None,
            "checkpoint_sha256": self.checksum,
            "prediction": LABELS[self.prediction],
            "probabilities": dict(zip(LABELS, self.probabilities, strict=True)),
            "region_weights": dict(zip(REGIONS, self.weights, strict=True))
            if self.weights
            else None,
            "milliseconds": self.times,
        }


class Engine:
    """Reuse a detector and a flow solver; never reuse decoded frames or motion maps."""

    def __init__(self):
        self.flow = make_flow()
        self.landmarker = detector()

    def close(self):
        self.landmarker.close()

    @torch.inference_mode()
    def run(self, clip: Clip, model: Predictor):
        stamps = [perf_counter_ns()]
        frames = read_pair(clip)
        stamps.append(perf_counter_ns())
        faces = []
        for idx, rgb in zip((clip.onset, clip.apex), frames, strict=True):
            try:
                face, _, error = aligned(rgb, self.landmarker)
                if not np.isfinite(error):
                    raise ValueError("Invalid alignment")
                faces.append(face)
            except (ValueError, cv2.error) as exc:
                raise ValueError(f"第 {idx} 帧无法检测或对齐人脸，请检查画面与帧号。") from exc
        stamps.append(perf_counter_ns())
        motion = motion_channels(self.flow.calc(*faces, None))
        stamps.append(perf_counter_ns())
        inputs = (torch.from_numpy(motion)[None] - model.mean) / model.std
        stamps.append(perf_counter_ns())
        output = forward_scores(model.model, inputs)
        stamps.append(perf_counter_ns())
        probs = output.logits[0].softmax(0).tolist()
        weights = None if output.weights is None else output.weights[0].tolist()
        if not np.isfinite(probs).all() or (weights and not np.isfinite(weights).all()):
            raise ValueError("检测到无效运动或模型输出，请检查输入。")
        prediction = int(np.argmax(probs))
        stamps.append(perf_counter_ns())
        times = {name: (stamps[i + 1] - stamps[i]) / 1e6 for i, name in enumerate(STAGES)}
        times["total"] = (stamps[-1] - stamps[0]) / 1e6
        return Result(
            clip,
            model.name,
            model.seed,
            model.fold,
            model.checksum,
            tuple(faces),
            motion,
            inputs,
            prediction,
            probs,
            weights,
            times,
        )


def reference(result: Result):
    """Post-inference comparison only: saved scores never feed the engine."""
    key = result.clip.sample_id
    if not key:
        return None
    report = "loso" if result.fold else "partb"
    path = REPORTS / f"{report}_predictions.csv"
    receipt = read_json(REPORTS / f"{report}_receipt.json")
    if digest(path) != receipt["files"][path.name]:
        raise ValueError("离线记录校验失败，请重新运行对应结果汇总。")
    rows = [
        r
        for r in read_csv(path)
        if r["sample_id"] == key
        and r["experiment"] == result.model
        and int(r["seed"]) == result.seed
    ]
    if len(rows) != 1 or rows[0]["checkpoint_sha256"] != result.checksum:
        raise ValueError("预测记录与模型不一致。")
    r = rows[0]
    prob_error = max(
        abs(result.probabilities[i] - float(r["p_" + k])) for i, k in enumerate(LABELS)
    )
    weight_error = (
        max(abs(result.weights[i] - float(r["weight_" + k])) for i, k in enumerate(REGIONS))
        if result.weights
        else 0.0
    )
    return {
        "sample_id": key,
        "match": result.prediction == int(r["prediction"]) and max(prob_error, weight_error) < 1e-5,
        "prediction": result.prediction,
        "target": int(r["target"]),
        "max_probability_error": prob_error,
        "max_weight_error": weight_error,
    }
