"""Two-frame alignment, unnormalised u/v/strain and source-only input cache."""

import hashlib
import os

import cv2
import numpy as np
from PIL import Image

from .common import (
    ART,
    CONFIG,
    MANIFESTS,
    REPORTS,
    ROOT,
    digest,
    read_csv,
    save_csv,
    save_json,
    stable_id,
)

SETTINGS = CONFIG["motion"]
CACHE = ART / "motion/casme2"
QC = REPORTS / "preprocess_qc"


def similarity(src, dst):
    # Least-squares similarity with no reflection: x'=a*x-b*y+tx, y'=b*x+a*y+ty.
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    s = src - src.mean(0)
    d = dst - dst.mean(0)
    divisor = (s * s).sum()
    if divisor < 1e-10:
        raise ValueError("Degenerate alignment landmarks")
    a = (s * d).sum() / divisor
    b = (s[:, 0] @ d[:, 1] - s[:, 1] @ d[:, 0]) / divisor
    rot = np.array([[a, -b], [b, a]])
    return np.column_stack((rot, dst.mean(0) - rot @ src.mean(0)))


def aligned(rgb, detector):
    import mediapipe as mp

    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if len(result.face_landmarks) != 1:
        raise ValueError("Missing or ambiguous face")
    points = np.array(
        [(pt.x * rgb.shape[1], pt.y * rgb.shape[0]) for pt in result.face_landmarks[0]]
    )
    points = points[SETTINGS["landmark_ids"]]
    if not np.isfinite(points).all() or points[0, 0] >= points[3, 0]:
        raise ValueError("Invalid eye orientation")
    target = np.array(SETTINGS["template"])
    transform = similarity(points, target)
    residual = points @ transform[:, :2].T + transform[:, 2] - target
    rmse = float(np.sqrt((residual**2).sum(axis=1).mean()))
    size = SETTINGS["size"]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    face = cv2.warpAffine(
        gray, transform, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    return face, transform, rmse


def motion_channels(flow):
    u, v = flow.transpose(2, 0, 1)
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    strain = np.sqrt(ux**2 + vy**2 + 0.5 * (uy + vx) ** 2)
    return np.stack((u, v, strain)).astype(np.float32, copy=False)


def make_flow():
    engine = cv2.optflow.DualTVL1OpticalFlow_create()
    for name, value in SETTINGS["tvl1"].items():
        getattr(engine, "set" + name)(value)
    return engine


def original_pair(r):
    for name in ("onset", "apex"):
        with Image.open(ROOT / r[name + "_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        if hashlib.sha256(rgb.tobytes()).hexdigest() != r[name + "_sha256"]:
            raise ValueError("Frame changed since audit: " + r["sample_id"])
        yield rgb


def quality_preview(a, b, x):
    overlay = np.stack([a, b, b], axis=-1)
    heat = cv2.applyColorMap(
        cv2.normalize(x[2], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), cv2.COLORMAP_VIRIDIS
    )
    row = np.concatenate(
        [cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) for img in (a, b)] + [overlay, heat[:, :, ::-1]],
        axis=1,
    )
    return Image.fromarray(row).resize((720, 180), Image.Resampling.NEAREST)


def recipe():
    from importlib.metadata import version

    return {
        "settings": SETTINGS,
        "opencv": cv2.__version__,
        "mediapipe": version("mediapipe"),
        "numpy": np.__version__,
        "pillow": version("Pillow"),
        "implementation": "similarity-gray-bilinear-reflect101-gradient-v1",
    }


def prepare():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    import mediapipe as mp

    from .common import SPLITS, read_json

    src = MANIFESTS / "casme2.csv"
    protocol = read_json(SPLITS)
    if protocol["manifest_sha256"] != digest(src):
        raise ValueError("Run split for this manifest")
    weight = ROOT / SETTINGS["model"]
    if not weight.exists() or digest(weight) != SETTINGS["model_sha256"]:
        raise ValueError(f"Expected verified model at {weight}. Source: {SETTINGS['model_url']}")
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(weight)), num_faces=1
    )
    cv2.setNumThreads(1)
    engine = make_flow()
    description = recipe()
    CACHE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    rows = read_csv(src)
    previews = {"sub03/EP09_03", "sub19/EP01_01f", "sub25/EP10_10"}
    train = protocol["folds"]["sub01"]["train"]
    index = []
    errors = []
    hits = 0
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        for r in rows:
            key = r["sample_id"]
            fingerprint = stable_id([description, key, r["onset_sha256"], r["apex_sha256"]])
            path = CACHE / (fingerprint + ".npz")
            pair = list(original_pair(r))
            if not path.exists():
                try:
                    (a, m1, e1), (b, m2, e2) = [aligned(img, detector) for img in pair]
                    x = motion_channels(engine.calc(a, b, None))
                    if not np.isfinite(x).all():
                        raise ValueError("Non-finite flow")
                    np.savez_compressed(
                        path, x=x, onset=a, apex=b, transforms=np.stack([m1, m2]), rmse=[e1, e2]
                    )
                except (ValueError, cv2.error) as exc:
                    errors.append({"sample_id": key, "reason": str(exc)})
                    continue
            else:
                hits += 1
            with np.load(path, allow_pickle=False) as f:
                x = f["x"]
                if x.shape != (3, 60, 60) or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError(f"Invalid cache entry {path}")
                if key.split("/", 1)[1] in previews and r["subject_id"] in train:
                    quality_preview(f["onset"], f["apex"], x).save(
                        QC / (key.replace("/", "_") + ".png")
                    )
                index.append(
                    {
                        "sample_id": key,
                        "file": path.relative_to(ROOT).as_posix(),
                        "sha256": digest(path),
                        "rmse_onset": round(f["rmse"][0], 4),
                        "rmse_apex": round(f["rmse"][1], 4),
                    }
                )
    save_csv(QC / "failures.csv", errors, ["sample_id", "reason"])
    if errors:
        raise ValueError(
            f"{len(errors)} alignment failures. Inspect {QC} before modifying inclusion."
        )
    save_csv(CACHE / "index.csv", index)
    save_json(
        CACHE / "provenance.json",
        {
            "inputs": description,
            "manifest_sha256": digest(src),
            "index_sha256": digest(CACHE / "index.csv"),
        },
    )
    save_json(ART / "template/face.json", SETTINGS)
    print(
        "Motion:",
        len(index),
        "valid pairs,",
        hits,
        "cache hits, max landmark RMSE:",
        max(max(r["rmse_onset"], r["rmse_apex"]) for r in index),
    )
