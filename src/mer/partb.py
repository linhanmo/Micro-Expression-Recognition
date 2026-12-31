"""Target-domain images -> sealed, label-free predictions -> separate evaluation."""

import os
from itertools import product

import cv2
import numpy as np
import torch

from .common import (
    ART,
    CONFIG,
    MANIFESTS,
    REPORTS,
    ROOT,
    atomic_path,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
    stable_id,
)
from .evaluate import comparisons, plot_confusion, score_batch
from .loso import seal, sealed, writer
from .motion import SETTINGS, aligned, make_flow, motion_channels, original_pair, recipe
from .regions import EXPERIMENTS
from .train import predict_details, prediction_rows, read_motion
from .transfer import TRANSFER, device_name, frozen_models, load_net

CACHE = ART / "motion/partb"
INPUTS = MANIFESTS / "partb_inputs.csv"
PREDICTION_DIR = TRANSFER / "partb"


def unlabeled_inputs():
    rows = read_csv(INPUTS)
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicated Part B input IDs")
    if any(
        r["dataset"] != "partb"
        or r["status"] != "accepted"
        or any(k in r for k in ("label", "target", "au_raw", "au_target"))
        for r in rows
    ):
        raise ValueError("Use the unlabeled Part B input manifest")
    return rows


def prepare():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    import mediapipe as mp

    ref, _ = frozen_models()
    rows = unlabeled_inputs()
    weight = ROOT / SETTINGS["model"]
    if digest(weight) != SETTINGS["model_sha256"]:
        raise ValueError("Face Landmarker weights changed")
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(weight)), num_faces=1
    )
    cv2.setNumThreads(1)
    engine = make_flow()
    description = recipe()
    CACHE.mkdir(parents=True, exist_ok=True)
    index = []
    failures = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        for r in rows:
            key = r["sample_id"]
            stamp = stable_id([description, key, r["onset_sha256"], r["apex_sha256"]])
            path = CACHE / (stamp + ".npz")
            pair = list(original_pair(r))
            if not path.is_file():
                try:
                    (a, t1, e1), (b, t2, e2) = [aligned(frame, detector) for frame in pair]
                    x = motion_channels(engine.calc(a, b, None))
                    if not np.isfinite(x).all():
                        raise ValueError("Non-finite optical flow")
                    with atomic_path(path) as tmp, tmp.open("wb") as fh:
                        np.savez_compressed(
                            fh, x=x, onset=a, apex=b, transforms=np.stack([t1, t2]), rmse=[e1, e2]
                        )
                except (ValueError, cv2.error) as exc:
                    failures.append({"sample_id": key, "reason": str(exc)})
                    continue
            entry = {
                "sample_id": key,
                "file": path.relative_to(ROOT).as_posix(),
                "sha256": digest(path),
            }
            read_motion(entry)
            index.append(entry)
    save_csv(CACHE / "failures.csv", failures, ["sample_id", "reason"])
    if failures:
        raise ValueError("Review Part B preprocessing failures before modifying the denominator")
    save_csv(CACHE / "index.csv", index)
    save_json(
        CACHE / "provenance.json",
        {
            "frozen": stable_id(ref),
            "preprocessing": description,
            "inputs_sha256": digest(INPUTS),
            "index_sha256": digest(CACHE / "index.csv"),
        },
    )
    print(
        "Part B:",
        len(index),
        "pairs,",
        len({r["subject_id"] for r in rows}),
        "subjects,",
        len(failures),
        "failures",
    )


def frozen_index(ref):
    meta = read_json(CACHE / "provenance.json")
    if meta != {
        "frozen": stable_id(ref),
        "preprocessing": recipe(),
        "inputs_sha256": digest(INPUTS),
        "index_sha256": digest(CACHE / "index.csv"),
    }:
        raise ValueError("Part B inputs differ from frozen protocol")
    index = read_csv(CACHE / "index.csv")
    if [r["sample_id"] for r in index] != [r["sample_id"] for r in unlabeled_inputs()]:
        raise ValueError("Part B sample order or coverage changed")
    return index


def predict(device="auto"):
    ref, frozen = frozen_models()
    index = frozen_index(ref)
    device = device_name(device)
    torch.set_num_threads(1)
    ids = [r["sample_id"] for r in index]
    x = torch.stack([read_motion(r) for r in index]).to(device)
    stamp = stable_id([frozen, digest(CACHE / "index.csv"), device])
    with writer(PREDICTION_DIR):
        combined = []
        for record in frozen["models"]:
            net, mean_, std = load_net(record, device, ref)
            output = predict_details(net, x, mean_, std)
            rows = prediction_rows(
                ids, output, record["experiment"], "all_casme2", record["seed"], split="transfer"
            )
            for row in rows:
                row.update(
                    lambda_au=record["lambda_au"],
                    epochs=record["epochs"],
                    checkpoint_sha256=record["checkpoint_sha256"],
                )
            combined.extend(rows)
        fields = list(dict.fromkeys(k for row in combined for k in row))
        save_csv(PREDICTION_DIR / "predictions.csv", combined, fields)
        save_json(
            PREDICTION_DIR / "run.json",
            {"device": device, "stamp": stamp, "n": len(combined), "refit_id": stable_id(ref)},
        )
        seal(PREDICTION_DIR, stamp, ["run.json", "predictions.csv"])
    print(f"{len(combined)} label-free predictions -> {PREDICTION_DIR}")


def score_target(rows, targets, ids, models, seeds, labels):
    truth = {r["sample_id"]: int(r["label"]) for r in targets}
    if (
        len(truth) != len(targets)
        or len(ids) != len(set(ids))
        or set(ids) != truth.keys()
        or set(truth.values()) != {0, 1, 2}
    ):
        raise ValueError("Target labels must match the exact input IDs and cover three classes")
    selected = {(m["experiment"], m["seed"]): m for m in models}
    if len(models) != len(selected) or set(selected) != set(product(EXPERIMENTS, seeds)):
        raise ValueError("Incomplete frozen set")
    groups = {k: {} for k in selected}
    for row in rows:
        key = row["experiment"], int(row["seed"])
        sid = row["sample_id"]
        if (
            "target" in row
            or "label" in row
            or row["split"] != "transfer"
            or row["fold"] != "all_casme2"
        ):
            raise ValueError("Expected unlabeled predictions from full source models")
        if key not in groups or sid in groups[key] or sid not in truth:
            raise ValueError("Unknown or duplicated prediction")
        if any(
            str(selected[key][k]) != str(row[k])
            for k in ["lambda_au", "epochs", "checkpoint_sha256"]
        ):
            raise ValueError("Frozen model mismatch")
        groups[key][sid] = row
    joined = []
    metrics = []
    matrices = []
    for model, seed in product(EXPERIMENTS, seeds):
        group = groups[model, seed]
        if group.keys() != truth.keys():
            raise ValueError("Incomplete Part B predictions")
        results, metric, cm = score_batch(
            [group[k] for k in ids], [truth[k] for k in ids], model, seed, labels
        )
        joined.extend(results)
        metrics.append(metric)
        matrices.extend(cm)
    return joined, metrics, matrices


def write_report(out, joined, metrics, matrices, summary, pairs, deltas, seeds, labels, stamp):
    for name, data in [
        ("predictions", joined),
        ("metrics", metrics),
        ("confusion", matrices),
        ("summary", summary),
        ("paired", pairs),
        ("deltas", deltas),
    ]:
        save_csv(out / f"partb_{name}.csv", data)
    plot_confusion(
        out / "partb_confusion.png",
        matrices,
        seeds,
        labels,
        title="CAS(ME)² Part B   /   Frozen transfer",
    )
    counts = [metrics[0]["n_" + k] for k in labels]
    n = metrics[0]["samples"]
    lines = [
        "# CASME II → CAS(ME)² Part B 跨库评测",
        "",
        f"每组在 {n} 段上独立推理。训练轮次和 AU 系数仅由 CASME II 的验证结果确定，四组使用同一份源库标准化参数。预测保存后按片段编号关联外部标签。",
        "",
        "| 模型 | UF1 | UAR | 正性召回 | 负性召回 | 惊讶召回 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary:
        values = [
            f"{r[k + '_mean']:.2%} ± {r[k + '_std']:.2%}"
            for k in ["uf1", "uar"] + ["recall_" + s for s in labels]
        ]
        lines.append("| " + r["experiment"] + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## 同种子配对差值（百分点）",
        "",
        "| 比较 | ΔUF1 | ΔUAR |",
        "| --- | ---: | ---: |",
    ]
    for r in deltas:
        values = [
            f"{100 * r[k + '_mean']:+.2f} ± {100 * r[k + '_std']:.2f}" for k in ["uf1", "uar"]
        ]
        lines.append("| " + r["comparison"] + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## 各种子识别正确数 / 实际测试数",
        "",
        f"各列按正性、负性、惊讶排列。单个片段分别对应 {100 / counts[0]:.2f}、{100 / counts[1]:.2f}、{100 / counts[2]:.2f} 个召回率百分点。均值和样本标准差按 {len(seeds)} 个种子计算。",
        "",
        "| 模型 | 种子 | UF1 | UAR | 正性 | 负性 | 惊讶 | 合计 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        nums = " | ".join(f"{m['correct_' + k]}/{m['n_' + k]}" for k in labels)
        lines.append(
            f"| {m['experiment']} | {m['seed']} | {m['uf1']:.2%} | {m['uar']:.2%} | {nums} | {m['correct']}/{n} |"
        )
    lines += [
        "",
        "[源库选模](../runs/transfer/selection.csv) · [逐片段预测](partb_predictions.csv) · [配对差值](partb_paired.csv) · [混淆矩阵计数](partb_confusion.csv)",
        "",
        "![逐种子混淆矩阵](partb_confusion.png)",
        "",
        f"预测记录标识：`{stamp}`",
    ]
    with atomic_path(out / "partb_summary.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf8")


def evaluate():
    ref, frozen = frozen_models()
    index = frozen_index(ref)
    with writer(PREDICTION_DIR):
        run = read_json(PREDICTION_DIR / "run.json")
        stamp = stable_id([frozen, digest(CACHE / "index.csv"), run["device"]])
        if (
            not sealed(PREDICTION_DIR, stamp, ["run.json", "predictions.csv"])
            or run["stamp"] != stamp
        ):
            raise ValueError("Expected complete, frozen target predictions")
        rows = read_csv(PREDICTION_DIR / "predictions.csv")
        ids = [r["sample_id"] for r in index]
        seeds, labels = CONFIG["experiment"]["seeds"], CONFIG["labels"]
        label_file = MANIFESTS / "partb_labels.csv"
        joined, metrics, matrices = score_target(
            rows, read_csv(label_file), ids, frozen["models"], seeds, labels
        )
        summary, pairs, deltas = comparisons(metrics, seeds, labels)
        write_report(
            REPORTS, joined, metrics, matrices, summary, pairs, deltas, seeds, labels, stamp
        )
        save_json(
            REPORTS / "partb_receipt.json",
            {
                "refit": stable_id(ref),
                "prediction": stamp,
                "n": len(rows),
                "labels_sha256": digest(label_file),
                "files": {
                    p.name: digest(p)
                    for p in REPORTS.glob("partb_*")
                    if p.suffix in {".csv", ".png", ".md"}
                },
            },
        )
        for v in summary:
            print(
                f"{v['experiment']}: UF1 {v['uf1_mean']:.4f} +/- {v['uf1_std']:.4f}, UAR {v['uar_mean']:.4f} +/- {v['uar_std']:.4f}"
            )
        print("Report:", REPORTS / "partb_summary.md")
