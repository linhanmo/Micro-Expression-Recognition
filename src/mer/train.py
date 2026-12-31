"""Shared inner-fold training for E0–E3. Outer test inference lives in loso.py."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch.nn import functional as F

from .baseline import provenance
from .checkpoint import best_state, restore, resume_state, save_state, snapshot
from .common import (
    CONFIG,
    MANIFESTS,
    ROOT,
    SPLITS,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
)
from .data import au_tally
from .motion import CACHE, recipe
from .regions import REGIONS, Scores, au_loss, build_model, forward_scores


def load_index():
    source = MANIFESTS / "casme2.csv"
    splits = read_json(SPLITS)
    info = read_json(CACHE / "provenance.json")
    index = CACHE / "index.csv"
    if not (
        info["manifest_sha256"] == splits["manifest_sha256"] == digest(source)
        and info["inputs"] == recipe()
        and info["index_sha256"] == digest(index)
    ):
        raise ValueError("Inconsistent input versions: run split and prepare first")
    rows = read_csv(source)
    entries = read_csv(index)
    files = {r["sample_id"]: r for r in entries}
    if not (
        len(files) == len(entries) == len(rows) and set(files) == {r["sample_id"] for r in rows}
    ):
        raise ValueError("Missing or duplicate motion data")
    return rows, files, splits["folds"]


def read_motion(entry):
    path = ROOT / entry["file"]
    if digest(path) != entry["sha256"]:
        raise ValueError("Changed motion cache: " + str(path))
    with np.load(path, allow_pickle=False) as f:
        x = f["x"]
    if x.dtype != np.float32 or x.shape != (3, 60, 60) or not np.isfinite(x).all():
        raise ValueError(f"Invalid input: {path}")
    return torch.from_numpy(x)


def load_fold(subject, *, index=None, motion=None):
    rows, files, folds = load_index() if index is None else index
    roles = folds[subject]
    train, val, test = map(set, (roles["train"], roles["val"], roles["test"]))
    if test != {subject} or train & test or train & val or val & test:
        raise ValueError("Invalid LOSO split")
    if train | val | test != {r["subject_id"] for r in rows}:
        raise ValueError("Subject coverage mismatch")

    def subset(ids):
        selected = [r for r in rows if r["subject_id"] in ids]
        keys = [r["sample_id"] for r in selected]
        data = [read_motion(files[k]) if motion is None else motion[k] for k in keys]
        return torch.stack(data), torch.tensor([int(r["label"]) for r in selected]), keys

    return subset(train), subset(val), roles


def horizontal_flip(x):
    out = x.flip(-1)
    out[:, 0].neg_()
    return out


def statistics(x):
    std, mean = torch.std_mean(x, dim=(0, 2, 3), correction=0, keepdim=True)
    return mean, std.clamp_min(1e-6)


def predict_details(net, x, mean, std):
    net.eval()
    with torch.inference_mode():
        outputs = forward_scores(net, (x - mean) / std)
        if any(t is not None and not torch.isfinite(t).all() for t in outputs):
            raise FloatingPointError("Non-finite model output")
        return Scores(*(t.cpu() if t is not None else None for t in outputs))


def predict(net, x, mean, std):
    return predict_details(net, x, mean, std).logits


def metrics(scores, y):
    pred = scores.argmax(1).numpy()
    args = {"labels": [0, 1, 2], "average": "macro", "zero_division": 0}
    return (float(f1_score(y, pred, **args)), float(recall_score(y, pred, **args)))


def training_targets(train_ids):
    """Join AU metadata by ID only for the training subjects, in tensor order."""
    eligible = set(train_ids)
    lookup = {
        r["sample_id"]: r for r in read_csv(MANIFESTS / "casme2.csv") if r["sample_id"] in eligible
    }
    if len(lookup) != len(train_ids):
        raise ValueError("Missing or duplicate training IDs")
    total, mapped, other = Counter(), Counter(), Counter()
    targets = []
    for key in train_ids:
        row = lookup[key]
        target, unmapped = au_tally(row["au_raw"])
        raw_q = json.loads(row["au_target"]) if row["au_target"] else None
        if raw_q != target or bool(int(row["au_valid"])) != (target is not None):
            raise ValueError(f"Inconsistent AU target for {key}. Run audit again.")
        label = CONFIG["labels"][int(row["label"])]
        total[label] += 1
        mapped[label] += int(target is not None)
        other.update(unmapped)
        targets.append(target or [0.0] * len(REGIONS))
    coverage = {k: {"mapped": mapped[k], "total": total[k]} for k in CONFIG["labels"]}
    return torch.tensor(targets, dtype=torch.float32), {
        "by_class": coverage,
        "unmapped_codes": dict(other.most_common()),
    }


def augment_batch(inputs, flip, targets=None):
    """Flip raw u/v/strain and the corresponding anatomical targets together."""
    inputs = torch.where(flip[:, None, None, None], horizontal_flip(inputs), inputs)
    if targets is not None:
        targets = torch.where(flip[:, None], targets[:, [1, 0, 2, 3]], targets)
    return inputs, targets


def batch_loss(output, labels, targets, coefficient):
    cls = F.cross_entropy(output.logits, labels)
    if coefficient == 0:
        return cls, cls.new_zeros(())
    if targets is None or output.scores is None:
        raise ValueError("AU supervision requires mapped targets and adaptive region scores")
    aux = au_loss(output.scores, targets)
    return cls + coefficient * aux, aux


def epoch_step(model, optimizer, tensors, mean, std, coefficient, order, augment):
    x, y, targets = tensors
    cfg = CONFIG["train"]
    model.train()
    indices = torch.randperm(len(x), generator=order)
    flips = torch.rand(len(x), generator=augment) < cfg["flip_probability"]
    schedule = hashlib.sha256(indices.numpy().tobytes() + flips.numpy().tobytes()).hexdigest()
    totals = torch.zeros(3, device=x.device)
    for batch, flag in zip(
        indices.split(cfg["batch_size"]), flips.split(cfg["batch_size"]), strict=True
    ):
        xb, q = augment_batch(
            x[batch], flag.to(x.device), targets[batch] if targets is not None else None
        )
        optimizer.zero_grad(set_to_none=True)
        output = forward_scores(model, (xb - mean) / std)
        loss, aux = batch_loss(output, y[batch], q, coefficient)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        optimizer.step()
        n_valid = (q.sum(1) > 0).sum() if q is not None else 0
        totals[0] += loss.detach() * len(batch)
        totals[1] += aux.detach() * n_valid
        totals[2] += n_valid
    loss_sum, au_sum, count = totals.tolist()
    return {
        "loss": loss_sum / len(x),
        "au_loss": au_sum / count if count else None,
        "au_examples": int(count),
        "schedule_sha256": schedule,
    }


def prediction_rows(ids, output, experiment, subject, seed, *, split="validation"):
    probs = output.logits.softmax(1)
    labels = CONFIG["labels"]
    rows = []
    for i, key in enumerate(ids):
        row = {
            "sample_id": key,
            "experiment": experiment,
            "fold": subject,
            "seed": seed,
            "split": split,
            "prediction": probs[i].argmax().item(),
        }
        for j, name in enumerate(labels):
            row["logit_" + name] = output.logits[i, j].item()
            row["p_" + name] = probs[i, j].item()
            row["global_" + name] = output.global_logits[i, j].item()
        if output.weights is not None:
            for r, region in enumerate(REGIONS):
                row["weight_" + region] = output.weights[i, r].item()
                for j, name in enumerate(labels):
                    row[f"local_{region}_{name}"] = output.local_logits[i, r, j].item()
        rows.append(row)
    return rows


def weights_id(module):
    sha = hashlib.sha256()
    for name, value in module.state_dict().items():
        sha.update(name.encode())
        sha.update(value.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


def fit_candidate(
    experiment, coefficient, fold, supervision, settings, out, *, save_every=0, resume=False
):
    """Fit one candidate, select by inner UF1/UAR, and verify the saved state."""
    start = time.perf_counter()
    seed = settings["seed"]
    subject = settings["held_out"]
    device = settings["device"]
    cfg = settings["training"]
    torch.manual_seed(seed)
    (x, y, _), (vx, vy, ids), _ = fold
    mean, std = statistics(x)
    x, y, vx, mean, std = [t.to(device) for t in (x, y, vx, mean, std)]
    q = supervision.to(device) if experiment == "E3" else None
    order = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 1)
    net = build_model(experiment).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    history = []
    best = None
    stale = 0
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    info = {
        **settings,
        "experiment": experiment,
        "lambda_au": coefficient,
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "initial_backbone_sha256": weights_id(getattr(net, "backbone", net)),
        "initial_heads_sha256": weights_id(net.heads) if hasattr(net, "heads") else None,
    }
    latest = out / "last.pt"
    prior_seconds = 0.0
    if resume and save_every:
        state = resume_state(latest, info)
        if state is not None:
            restore(state, net, optimizer, order, augment)
            history, best, stale, prior_seconds = (
                state[k] for k in ("history", "best", "stale", "seconds")
            )
            print(f"Restored {len(history)} completed epoch(s).", flush=True)
    for epoch in range(len(history) + 1, cfg["max_epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        stats = epoch_step(net, optimizer, (x, y, q), mean, std, coefficient, order, augment)
        scores = predict(net, vx, mean, std)
        uf1, uar = metrics(scores, vy)
        history.append({"epoch": epoch, **stats, "val_uf1": uf1, "val_uar": uar})
        stale = 0 if best is None or uf1 > best["uf1"] else stale + 1
        if best is None or (uf1, uar) > (best["uf1"], best["uar"]):
            best = best_state(net, scores, epoch, uf1, uar)
        done = epoch == cfg["max_epochs"] or stale >= cfg["patience"]
        if save_every and (epoch == 1 or epoch % save_every == 0 or done):
            snapshot(
                latest,
                info,
                net,
                optimizer,
                order,
                augment,
                best,
                history,
                stale,
                prior_seconds + time.perf_counter() - start,
            )
    reference = best["reference"]
    save_state(
        checkpoint,
        {
            "model": best["model"],
            "mean": mean.cpu(),
            "std": std.cpu(),
            "epoch": best["epoch"],
            "metadata": info,
        },
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reloaded = build_model(experiment).to(device)
    reloaded.load_state_dict(state["model"], strict=True)
    output = predict_details(reloaded, vx, state["mean"].to(device), state["std"].to(device))
    torch.testing.assert_close(output.logits, reference, rtol=1e-6, atol=1e-7)
    rows = prediction_rows(ids, output, experiment, subject, seed)
    save_csv(out / "validation.csv", rows)
    save_csv(out / "history.csv", history)
    report = {
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "val_uf1": best["uf1"],
        "val_uar": best["uar"],
        "reload_max_logit_error": (output.logits - reference).abs().max().item(),
        "n_predictions": len(rows),
        "n_test_predictions": 0,
        "checkpoint_sha256": digest(checkpoint),
        "elapsed_seconds": round(prior_seconds + time.perf_counter() - start, 3),
    }
    save_json(out / "summary.json", {**info, **report})
    print(
        f"{experiment} lambda={coefficient:g}: epoch {best['epoch']}/{len(history)}, val UF1={best['uf1']:.4f}, UAR={best['uar']:.4f} ({report['elapsed_seconds']}s)",
        flush=True,
    )
    return {
        **info,
        **report,
        "directory": (out.relative_to(ROOT) if out.is_relative_to(ROOT) else out).as_posix(),
    }


def select_best(candidates):
    return min(
        candidates, key=lambda r: (-r["val_uf1"], -r["val_uar"], r["best_epoch"], r["lambda_au"])
    )


def smoke(subject, seed, device, epochs=None, models=("E0",)):
    from .common import REPORTS, stable_id
    from .preview import save_region_preview
    from .validation import check_candidates, write_report

    cfg = CONFIG["train"]
    limit = cfg["max_epochs"] if epochs is None else epochs
    if not 1 <= limit <= cfg["max_epochs"]:
        raise ValueError(f"epochs must lie in 1..{cfg['max_epochs']}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate experiment names")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fold = load_fold(subject)
    train_ids = fold[0][2]
    q, coverage = training_targets(train_ids)
    run_key = Path(f"seed{seed}") / subject
    if limit != cfg["max_epochs"] or device == "cpu":
        run_key = run_key / f"{device}-{limit}epochs"
    if set(models) != {"E0", "E1", "E2", "E3"}:
        run_key = run_key / ("only-" + "-".join(models))
    folder = ROOT / "runs/smoke/p3" / run_key
    report_dir = REPORTS / "p3" / run_key
    if any(m != "E0" for m in models):
        save_region_preview(train_ids, report_dir)
    settings = {
        "baseline": provenance(),
        "held_out": subject,
        "seed": seed,
        "device": device,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "subjects": fold[2],
        "training": {**cfg, "max_epochs": limit},
        "motion_index_sha256": digest(CACHE / "index.csv"),
        "split_sha256": digest(SPLITS),
        "torch": str(torch.__version__),
        "labels": CONFIG["labels"],
        "regions": CONFIG["regions"],
        "region_order": list(REGIONS),
        "train_au": coverage,
        "config_sha256": stable_id(CONFIG),
        "code_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    candidates = []
    lambdas = CONFIG["experiment"]["au_lambdas"]
    for experiment in models:
        for coefficient in lambdas if experiment == "E3" else [0.0]:
            dest = folder / experiment
            if experiment == "E3":
                dest = dest / f"lambda_{coefficient}"
            candidates.append(fit_candidate(experiment, coefficient, fold, q, settings, dest))
    checks = check_candidates(candidates, fold)
    selected = {m: select_best([r for r in candidates if r["experiment"] == m]) for m in models}
    # A single-model debug run must not replace the group comparison.
    if set(models) == {"E0", "E1", "E2", "E3"}:
        save_json(folder / "protocol.json", {"config": CONFIG, "run": settings, "checks": checks})
        write_report(report_dir, folder, candidates, selected, checks)
    else:
        for key, record in selected.items():
            save_json(folder / key / "selection.json", record)
    print("Validation only. Selected:", {k: v["directory"] for k, v in selected.items()})
