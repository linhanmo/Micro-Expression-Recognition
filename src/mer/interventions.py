"""Label-independent geometry for the two P5 interventions (design §9.1 and §9.3)."""

import cv2
import numpy as np
import torch
import yaml

from .common import CONFIG, ROOT
from .motion import motion_channels
from .regions import geometry

SETTINGS = yaml.safe_load((ROOT / "configs/p5.yaml").read_text(encoding="utf-8-sig"))
SIZE = CONFIG["motion"]["size"]
VARIANTS = ("identity", "shift_plus", "shift_minus", "brow_plus", "brow_minus")


def perturbation_maps():
    """Horizontal output-to-input remaps in pixels, with the same valid crop for all."""
    cfg = SETTINGS["brow"]
    cx, cy = cfg["centre"]
    rx, ry = cfg["radii"]
    distance = SETTINGS["translation_px"]
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    w = np.where(d < 1, (1 + np.cos(np.pi * d)) * 0.5, 0)
    dx = (x - cx) * w
    dx *= cfg["max_shift_px"] / np.abs(dx).max()
    margin = int(np.ceil(max(distance, cfg["max_shift_px"])))
    inner = np.s_[:, margin:-margin]
    maps = [
        (x[inner] - offset, y[inner]) for offset in (0, distance, -distance, dx[inner], -dx[inner])
    ]
    if any(mx.min() < 0 or mx.max() > SIZE - 1 for mx, _ in maps):
        raise ValueError("Invalid remap support")
    return maps


def sample_frame(frame, mapping):
    inner = cv2.remap(frame, *mapping, interpolation=cv2.INTER_LINEAR)
    margin = (SIZE - inner.shape[1]) // 2
    return cv2.copyMakeBorder(inner, 0, 0, margin, margin, cv2.BORDER_REFLECT_101)


def movement_variants(onset, apex, maps, flow):
    # The same fixed onset is compared to the five resampled apex frames.
    a = sample_frame(onset, maps[0])
    return torch.from_numpy(
        np.stack([motion_channels(flow.calc(a, sample_frame(apex, m), None)) for m in maps])
    )


def centered_windows():
    cfg = SETTINGS["occlusion"]
    side = cfg["side"]
    if side <= 0 or side % 2 != 1:
        raise ValueError("Expected an odd window side")
    y, x = np.mgrid[:SIZE, :SIZE]
    cx, cy = cfg["face_centre"]
    rx, ry = cfg["face_radii"]
    face = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
    windows = []
    masks = []
    for cx, cy, rx, ry in geometry():
        xx, yy = np.floor([cx + 0.5, cy + 0.5]).astype(int)
        window = (abs(x - xx) <= side // 2) & (abs(y - yy) <= side // 2)
        if window.sum() != side * side or np.any(window & ~face):
            raise ValueError("Every window must have full area and lie inside the face")
        windows.append(window)
        masks.append(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1)
    return np.stack(windows), np.stack(masks)


def zeroed_inputs(x, windows):
    # B x 4 x 3 x H x W. Mask all motion channels before fold normalization.
    return x[:, None].masked_fill(torch.as_tensor(windows, device=x.device)[None, :, None], 0)


def eligible_windows(active, windows, masks):
    marked = np.flatnonzero(active)
    if not len(marked):
        return marked, np.array([], dtype=int)
    occupied = masks[marked].any(0)
    controls = np.flatnonzero(~np.asarray(active, dtype=bool) & ~(windows & occupied).any((1, 2)))
    return marked, controls


def occlusion_effect(p0, window_probs, marked, controls):
    if not len(marked) or not len(controls):
        return None
    ds = float(p0 - np.mean(window_probs[marked]))
    dc = float(p0 - np.mean(window_probs[controls]))
    return ds, dc, ds - dc
