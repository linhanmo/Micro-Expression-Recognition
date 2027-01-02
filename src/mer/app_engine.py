"""Web inference and projection of the P6 model outputs onto the original frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .motion import SETTINGS, similarity
from .runtime import Engine, Result, load_predictor


@dataclass
class Analysis:
    result: Result
    raw_onset: np.ndarray
    raw_apex: np.ndarray
    matrices: tuple[np.ndarray, np.ndarray]


class Capture:
    """Keep the exact two frames and transforms seen by the predictor for spatial overlays."""

    def __init__(self, detector):
        self.detector = detector
        self.frames = []
        self.transforms = []

    def detect(self, frame):
        detected = self.detector.detect(frame)
        if len(detected.face_landmarks) == 1:
            pts = detected.face_landmarks[0]
            xy = np.array(
                [
                    (pts[i].x * frame.width, pts[i].y * frame.height)
                    for i in SETTINGS["landmark_ids"]
                ]
            )
            self.transforms.append(similarity(xy, SETTINGS["template"]))
            self.frames.append(frame.numpy_view().copy())
        return detected

    def close(self):
        self.detector.close()


class Analyzer:
    def __init__(self):
        self.engine = Engine()
        self.engine.landmarker = Capture(self.engine.landmarker)
        self.model = None

    def predictor(self, model_id, seed, fold):
        if not self.model or (model_id, seed, fold) != (
            self.model.name,
            self.model.seed,
            self.model.fold,
        ):
            self.model = load_predictor(model_id, seed, fold)
        return self.model

    def analyze(self, clip, model_id, seed, fold):
        clip.check()
        self.predictor(model_id, seed, fold)
        observer = self.engine.landmarker
        observer.frames.clear()
        observer.transforms.clear()
        result = self.engine.run(clip, self.model)
        if len(observer.frames) != 2:
            raise ValueError("关键帧配准不完整。")
        return Analysis(result, *observer.frames, tuple(observer.transforms))

    def close(self):
        self.engine.close()


def overlay_field(base, transform, field):
    """Reproject the template strain to physical pixels on the actual apex frame."""
    matrix = cv2.invertAffineTransform(transform)
    shape = (base.shape[1], base.shape[0])
    s = np.maximum(field, 0)
    # Clip the display at the upper quantile, without changing network inputs.
    scale = max(float(np.percentile(s, 99.5)), 1e-7)
    strength = np.clip(s / scale, 0, 1)
    mapped = cv2.warpAffine(strength, matrix, shape, flags=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(mapped * 255), cv2.COLORMAP_TURBO)[:, :, ::-1]
    alpha = (mapped**0.65 * 0.85)[..., None]
    return np.uint8(base * (1 - alpha) + heat * alpha), scale


def back_project(matrix, points):
    inv = cv2.invertAffineTransform(matrix)
    return np.asarray(points) @ inv[:, :2].T + inv[:, 2]
