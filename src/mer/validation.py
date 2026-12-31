"""Validate saved scores independently of the training loop."""

import numpy as np
from sklearn.metrics import f1_score, recall_score

from .common import CONFIG, ROOT, read_csv, save_csv, save_json
from .regions import REGIONS, region_masks


def verify_predictions(rows, exp, labels):
    """Reconstruct the class probabilities and fusion from saved branch scores."""

    def values(keys):
        data = np.asarray([[r[key] for key in keys] for r in rows], dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("Non-finite prediction values")
        return data

    logits = values(["logit_" + label for label in labels])
    scores = values(["global_" + label for label in labels])
    if exp != "E0":
        weights = values(["weight_" + r for r in REGIONS])
        regions = values([f"local_{r}_{label}" for r in REGIONS for label in labels]).reshape(
            -1, 4, 3
        )
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
        if np.min(weights) < 0 or (exp == "E1" and not np.all(weights == 0.25)):
            raise ValueError("Invalid regional weights")
        scores += (regions * weights[:, :, None]).sum(1)
    np.testing.assert_allclose(logits, scores, rtol=1e-6, atol=1e-6)
    error = float(np.abs(logits - scores).max())
    probability = np.exp(logits - logits.max(1, keepdims=True))
    probability /= probability.sum(1, keepdims=True)
    saved = values(["p_" + label for label in labels])
    if (saved < 0).any() or (saved > 1).any():
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(saved.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(probability, saved, atol=1e-6)
    pred = probability.argmax(1)
    np.testing.assert_array_equal(pred, [int(r["prediction"]) for r in rows])
    return pred, error


def check_candidates(candidates, fold):
    from .common import digest

    (_, _, train_ids), (_, y, ids), roles = fold
    if len(set(ids)) != len(ids) or set(ids) & set(train_ids):
        raise ValueError("Validation and training samples overlap or repeat")
    if len({c["initial_backbone_sha256"] for c in candidates}) != 1:
        raise ValueError("Initial backbone weights differ")
    if len({c["initial_heads_sha256"] for c in candidates if c["experiment"] != "E0"}) > 1:
        raise ValueError("Initial region classifiers differ")
    labels = CONFIG["labels"]
    reference_schedule = {}
    max_error = 0.0
    for c in candidates:
        path = ROOT / c["directory"]
        history = read_csv(path / "history.csv")
        expected = (
            sum(v["mapped"] for v in c["train_au"]["by_class"].values())
            if c["experiment"] == "E3"
            else 0
        )
        for row in history:
            epoch = row["epoch"]
            if (
                reference_schedule.setdefault(epoch, row["schedule_sha256"])
                != row["schedule_sha256"]
            ):
                raise ValueError(f"Different sample or augmentation schedule at epoch {epoch}")
            if int(row["au_examples"]) != expected:
                raise ValueError("Incorrect number of samples in AU loss")
        if digest(path / "best.pt") != c["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        exp = c["experiment"]
        if c["parameters"] != {"E0": 5107, "E1": 5311, "E2": 5327, "E3": 5327}[exp]:
            raise ValueError(f"Unexpected parameter count: {exp}")
        rows = read_csv(path / "validation.csv")
        if [r["sample_id"] for r in rows] != ids or any(r["split"] != "validation" for r in rows):
            raise ValueError("Validation IDs changed")
        if {k.split("/")[1] for k in ids} != set(roles["val"]):
            raise ValueError("Non-validation subjects in predictions")

        pred, error = verify_predictions(rows, exp, labels)
        max_error = max(max_error, error)
        args = {"average": "macro", "zero_division": 0, "labels": [0, 1, 2]}
        np.testing.assert_allclose(
            [f1_score(y, pred, **args), recall_score(y, pred, **args)], [c["val_uf1"], c["val_uar"]]
        )
    return {
        "matched_initialization": True,
        "matched_batch_order_and_flips": True,
        "max_fusion_error": max_error,
        "validation_rows_per_candidate": len(ids),
        "validated_candidates": len(candidates),
        "held_out_predictions": 0,
    }


def write_report(folder, run, candidates, selected, checks):
    keys = [
        "experiment",
        "lambda_au",
        "parameters",
        "epochs_run",
        "best_epoch",
        "val_uf1",
        "val_uar",
        "reload_max_logit_error",
        "elapsed_seconds",
        "directory",
    ]
    save_csv(folder / "candidates.csv", candidates, keys)
    save_csv(folder / "selection.csv", list(selected.values()), keys)
    save_json(run / "selection.json", {name: c["directory"] for name, c in selected.items()})
    best = selected["E3"]
    counts = best["subjects"]["counts"]
    coverage = best["train_au"]["by_class"]
    support = (region_masks() > 0).sum((1, 2)).tolist()
    lines = [
        "# P3 四区融合首折验证",
        "",
        f"CASME II · 留出 {best['held_out']} · 种子 {best['seed']} · {best['hardware']}",
        "",
        f"训练 {counts['train']} 段，验证 {counts['val']} 段。{counts['test']} 段外层测试样本保留给 P4。以下分数仅用于本折选模。",
        "",
        "| 模型 | AU 系数 | 参数量 | 最佳轮次 / 实际轮次 | 验证 UF1 | 验证 UAR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in candidates:
        lines.append(
            f"| {c['experiment']} | {c['lambda_au'] or '—'} | {c['parameters']} | {c['best_epoch']} / {c['epochs_run']} | {c['val_uf1']:.4f} | {c['val_uar']:.4f} |"
        )
    lines += [
        "",
        f"E3 依次按验证 UF1、UAR、较早轮次和较小系数选模，本折选中 λ = {best['lambda_au']}。",
        "",
        "## 训练与复核",
        "",
        "- 四组使用同一初始骨干，区域头初值一致；逐轮核对样本次序及水平翻转记录。",
        "- 训练集中可映射 AU 的片段："
        + "、".join(f"{name} {v['mapped']}/{v['total']}" for name, v in coverage.items())
        + "。",
        "- 未映射 AU 的出现次数："
        + "、".join(f"{k} × {v}" for k, v in best["train_au"]["unmapped_codes"].items())
        + "。",
        f"- 从保存的区域权重和分类分数重算融合结果，最大绝对误差 {checks['max_fusion_error']:.2e}；各候选权重重载后的最大分数差 {max(c['reload_max_logit_error'] for c in candidates):.2e}。",
        "",
        "## 固定区域与动态权重",
        "",
        "受试者左眉眼、右眉眼、鼻部、口部的有效网格数依次为 "
        + "、".join(map(str, support))
        + "。下图显示固定池化系数；逐片段权重与各区三类分数保存在各候选的 `validation.csv`。",
        "",
        "![训练集起始帧与固定掩膜](masks.png)",
        "",
        "[六个候选](candidates.csv) · [四组选模记录](selection.csv)",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
