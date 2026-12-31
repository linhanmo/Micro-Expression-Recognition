"""Score complete saved LOSO predictions. No model, AU labels or optimizer required."""

import os
from collections import defaultdict
from itertools import product
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .common import (
    MANIFESTS,
    REPORTS,
    ROOT,
    SPLITS,
    atomic_path,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
    stable_id,
)
from .loso import RUN, sealed, writer
from .regions import EXPERIMENTS
from .train import select_best
from .validation import verify_predictions

PAIRS = (("E3", "E0"), ("E3", "E2"), ("E1", "E0"), ("E2", "E1"))


def selections(candidates, selected, subjects, seeds, lambdas):
    """Independently reconstruct each choice using only the validation table."""
    groups = defaultdict(list)
    keep = {}
    required = set(product(EXPERIMENTS, seeds, subjects))
    for r in candidates:
        key = (r["experiment"], int(r["seed"]), r["held_out"])
        values = {k: float(r[k]) for k in ("lambda_au", "val_uf1", "val_uar")}
        values["best_epoch"] = int(r["best_epoch"])
        if not (
            0 <= values["val_uf1"] <= 1
            and 0 <= values["val_uar"] <= 1
            and 1 <= values["best_epoch"] <= int(r["epochs_run"])
        ):
            raise ValueError("Invalid validation measures or epoch")
        groups[key].append({**values, "raw": r})
    if set(groups) != required:
        raise ValueError("Missing or unexpected candidate groups")
    for r in selected:
        key = (r["experiment"], int(r["seed"]), r["held_out"])
        if key in keep or key not in required:
            raise ValueError("Duplicate or unexpected selection")
        choices = groups[key]
        expected = lambdas if key[0] == "E3" else [0.0]
        if sorted(c["lambda_au"] for c in choices) != sorted(expected):
            raise ValueError(f"Candidate list incorrect for {key}")
        if select_best(choices)["raw"] != r:
            raise ValueError(f"Model was not selected by validation for {key}")
        keep[key] = r
    if set(keep) != required:
        raise ValueError("Incomplete model selection")
    return keep


def score(rows, source, selected, seeds, labels):
    """Pool clips across subjects within each seed, never average the individual folds."""
    targets = {r["sample_id"]: (r["subject_id"], int(r["label"])) for r in source}
    if len(source) != len(targets) or {y for _, y in targets.values()} != set(range(len(labels))):
        raise ValueError("Source must contain unique IDs and all three classes")
    grouped = defaultdict(dict)
    for row in rows:
        key = row["sample_id"]
        experiment = row["experiment"]
        seed = int(row["seed"])
        if row["split"] != "test" or key not in targets or "label" in row or "target" in row:
            raise ValueError("Expected unlabeled held-out predictions only")
        if row["fold"] != targets[key][0]:
            raise ValueError(f"{key} is not held out in fold {row['fold']}")
        choice = selected.get((experiment, seed, row["fold"]))
        if choice is None or any(
            row[k] != choice[k] for k in ("checkpoint_sha256", "lambda_au", "best_epoch")
        ):
            raise ValueError("Prediction does not match the selected model")
        batch = grouped[experiment, seed]
        if key in batch:
            raise ValueError(f"Duplicate prediction: {experiment}/{seed}/{key}")
        batch[key] = row
    metrics = []
    matrices = []
    joined = []
    truth = [y for _, y in targets.values()]
    for experiment, seed in product(EXPERIMENTS, seeds):
        group = grouped[experiment, seed]
        if group.keys() != targets.keys():
            raise ValueError(
                f"Incomplete coverage: {experiment}/{seed}: {len(group)}/{len(targets)}"
            )
        ordered = [group[sid] for sid in targets]
        batch_rows, row_metrics, counts = score_batch(ordered, truth, experiment, seed, labels)
        joined.extend(batch_rows)
        metrics.append(row_metrics)
        matrices.extend(counts)
    return joined, metrics, matrices


def score_batch(ordered, truth, experiment, seed, labels):
    """Shared metrics for one seed/model, after checking the dataset-specific keys."""
    classes = list(range(len(labels)))
    matrices = []
    pred, _ = verify_predictions(ordered, experiment, labels)
    joined = [
        {**r, "target": y, "correct": int(y == int(r["prediction"]))}
        for r, y in zip(ordered, truth, strict=True)
    ]
    cm = confusion_matrix(truth, pred, labels=classes)
    _, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=classes, zero_division=0
    )
    # Check the metrics against the count-based definitions.
    np.testing.assert_allclose(recall, np.diag(cm) / cm.sum(axis=1))
    np.testing.assert_allclose(f1, 2 * np.diag(cm) / (cm.sum(axis=1) + cm.sum(axis=0)))
    m = {
        "experiment": experiment,
        "seed": seed,
        "samples": len(truth),
        "correct": int(np.trace(cm)),
        "uf1": float(f1.mean()),
        "uar": float(recall.mean()),
    }
    for i, label in enumerate(labels):
        m["recall_" + label] = float(recall[i])
        m["f1_" + label] = float(f1[i])
        m["n_" + label] = int(support[i])
        m["correct_" + label] = int(cm[i, i])
        matrices.append(
            {
                "experiment": experiment,
                "seed": seed,
                "actual": label,
                **{"pred_" + k: int(cm[i, j]) for j, k in enumerate(labels)},
            }
        )
    return joined, m, matrices


def comparisons(metrics, seeds, labels):
    by_key = {(r["experiment"], r["seed"]): r for r in metrics}
    keys = ["uf1", "uar"] + ["recall_" + k for k in labels] + ["f1_" + k for k in labels]

    def aggregate(tag, rows):
        result = {**tag, "n_seeds": len(rows)}
        for name in keys:
            values = [r[name] for r in rows]
            result[name + "_mean"] = mean(values)
            result[name + "_std"] = stdev(values)
        return result

    summary = [aggregate({"experiment": m}, [by_key[m, s] for s in seeds]) for m in EXPERIMENTS]
    pairs = []
    deltas = []
    for a, b in PAIRS:
        contrast = f"{a}-{b}"
        differences = [
            {
                "comparison": contrast,
                "seed": seed,
                **{k: by_key[a, seed][k] - by_key[b, seed][k] for k in keys},
            }
            for seed in seeds
        ]
        pairs.extend(differences)
        deltas.append(aggregate({"comparison": contrast}, differences))
    return summary, pairs, deltas


def plot_confusion(path, matrices, seeds, labels, *, title="CASME II   /   LOSO"):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.55 * len(seeds), 12.6), layout="constrained")
    axes = fig.subplots(len(EXPERIMENTS), len(seeds), squeeze=False)
    for i, m in enumerate(EXPERIMENTS):
        for j, seed in enumerate(seeds):
            table = [r for r in matrices if r["experiment"] == m and r["seed"] == seed]
            cm = np.array([[r["pred_" + name] for name in labels] for r in table])
            ratio = cm / cm.sum(axis=1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{m}   /   seed {seed}", fontsize=12, pad=9)
            ax.set_xticks(range(3), labels, fontsize=9)
            ax.set_yticks(range(3), labels, fontsize=9)
            if j == 0:
                ax.set_ylabel("Actual")
            if i == len(EXPERIMENTS) - 1:
                ax.set_xlabel("Predicted")
            for (u, v), n in np.ndenumerate(cm):
                ax.text(
                    v,
                    u,
                    str(n),
                    ha="center",
                    va="center",
                    color="white" if ratio[u, v] > 0.55 else "#132E4E",
                    fontsize=12,
                )
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
    fig.suptitle(f"{title}     •     counts, shaded by row proportion", fontsize=14)
    with atomic_path(path) as tmp:
        fig.savefig(tmp, format="png", dpi=180)


def publish(out, proto, rows, metrics, matrices, summary, pairs, deltas):
    seeds = proto["config"]["experiment"]["seeds"]
    labels = proto["config"]["labels"]
    for name, records in [
        ("predictions", rows),
        ("metrics", metrics),
        ("confusion", matrices),
        ("summary", summary),
        ("paired", pairs),
        ("deltas", deltas),
    ]:
        save_csv(out / f"loso_{name}.csv", records)
    plot_confusion(out / "loso_confusion.png", matrices, seeds, labels)
    lines = [
        "# CASME II 留一受试者评测",
        "",
        f"每个模型、每个种子汇总 {metrics[0]['samples']} 段折外预测。种子：{', '.join(map(str, seeds))}。各列为跨种子均值 ± 样本标准差。",
        "",
        "| 模型 | UF1 | UAR | 正性召回率 | 负性召回率 | 惊讶召回率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary:
        fields = ["uf1", "uar"] + ["recall_" + label for label in labels]
        values = [f"{r[k + '_mean']:.2%} ± {r[k + '_std']:.2%}" for k in fields]
        lines.append("| " + r["experiment"] + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## 同种子配对差值",
        "",
        "按前者减后者计算，单位为百分点。",
        "",
        "| 比较 | ΔUF1 | ΔUAR |",
        "| --- | ---: | ---: |",
    ]
    for r in deltas:
        values = [
            f"{100 * r[k + '_mean']:+.2f} ± {100 * r[k + '_std']:.2f}" for k in ("uf1", "uar")
        ]
        lines.append("| " + r["comparison"] + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "[逐片段预测](loso_predictions.csv) · [逐种子指标](loso_metrics.csv) · [配对明细](loso_paired.csv) · [混淆矩阵计数](loso_confusion.csv)",
        "",
        "混淆矩阵按真实类别分行，按预测类别分列。单元格为片段数，颜色深浅表示行内占比。",
        "",
        "![逐种子混淆矩阵](loso_confusion.png)",
        "",
        f"协议编号：`{proto['protocol_id']}`",
    ]
    with atomic_path(out / "loso_summary.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
    save_json(
        out / "loso_receipt.json",
        {
            "protocol_id": proto["protocol_id"],
            "predictions": len(rows),
            "files": {
                f.name: digest(f)
                for f in sorted(out.glob("loso_*"))
                if f.suffix in {".md", ".csv", ".png"}
            },
        },
    )


def evaluate_loso(root=RUN, out=REPORTS):
    if not (root / "complete.json").is_file():
        raise ValueError("LOSO is incomplete. Run loso --resume before evaluating.")
    with writer(root):
        proto = read_json(root / "protocol.json")
        key = proto["protocol_id"]
        if stable_id({k: v for k, v in proto.items() if k != "protocol_id"}) != key or not sealed(
            root, key, ["protocol.json", "selection.csv", "candidates.csv", "predictions.csv"]
        ):
            raise ValueError("Incomplete or changed LOSO files. Run loso --resume to verify them.")
        source_path = MANIFESTS / "casme2.csv"
        if (
            digest(source_path) != proto["manifest_sha256"]
            or digest(SPLITS) != proto["split_sha256"]
        ):
            raise ValueError("Data/split version differs from the saved LOSO run")
        source = read_csv(source_path)
        labels = proto["config"]["labels"]
        config = proto["config"]["experiment"]
        seeds = config["seeds"]
        winners = selections(
            read_csv(root / "candidates.csv"),
            read_csv(root / "selection.csv"),
            {r["subject_id"] for r in source},
            seeds,
            config["au_lambdas"],
        )
        joined, metrics, matrices = score(
            read_csv(root / "predictions.csv"), source, winners, seeds, labels
        )
        summary, pairs, deltas = comparisons(metrics, seeds, labels)
        publish(out, proto, joined, metrics, matrices, summary, pairs, deltas)
        for r in summary:
            print(
                f"{r['experiment']}: UF1 {r['uf1_mean']:.4f} +/- {r['uf1_std']:.4f}, UAR {r['uar_mean']:.4f} +/- {r['uar_std']:.4f}"
            )
        print("Report:", out / "loso_summary.md")
