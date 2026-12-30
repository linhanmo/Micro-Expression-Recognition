"""One-fold E0 build check. The outer test split is never loaded."""

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch.nn import functional as F

from .baseline import build_e0, provenance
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
from .motion import CACHE, recipe


def load_fold(subject):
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
    roles = splits["folds"][subject]
    train, val, test = map(set, (roles["train"], roles["val"], roles["test"]))
    if test != {subject} or train & test or train & val or val & test:
        raise ValueError("Invalid LOSO split")
    files = {r["sample_id"]: r for r in read_csv(index)}
    rows = read_csv(source)
    if set(files) != {r["sample_id"] for r in rows} or train | val | test != {
        r["subject_id"] for r in rows
    }:
        raise ValueError("Sample coverage mismatch")

    def subset(ids):
        selected = [r for r in rows if r["subject_id"] in ids]
        data = []
        for r in selected:
            entry = files[r["sample_id"]]
            path = ROOT / entry["file"]
            if digest(path) != entry["sha256"]:
                raise ValueError("Changed motion cache: " + str(path))
            with np.load(path, allow_pickle=False) as f:
                data.append(f["x"])
        return (
            torch.from_numpy(np.stack(data)),
            torch.tensor([int(r["label"]) for r in selected]),
            [r["sample_id"] for r in selected],
        )

    return subset(train), subset(val), roles


def horizontal_flip(x):
    out = x.flip(-1)
    out[:, 0].neg_()
    return out


def statistics(x):
    std, mean = torch.std_mean(x, dim=(0, 2, 3), correction=0, keepdim=True)
    return mean, std.clamp_min(1e-6)


def predict(net, x, mean, std):
    net.eval()
    with torch.inference_mode():
        logits = net((x - mean) / std)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite model output")
        return logits.cpu()


def metrics(scores, y):
    pred = scores.argmax(1).numpy()
    args = {"labels": [0, 1, 2], "average": "macro", "zero_division": 0}
    return (float(f1_score(y, pred, **args)), float(recall_score(y, pred, **args)))


def smoke(subject, seed, device, epochs=None):
    cfg = CONFIG["train"]
    limit = cfg["max_epochs"] if epochs is None else epochs
    if not 1 <= limit <= cfg["max_epochs"]:
        raise ValueError(f"epochs must lie in 1..{cfg['max_epochs']}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    (x, y, _), (vx, vy, ids), roles = load_fold(subject)
    mean, std = statistics(x)
    x, y, vx, mean, std = [t.to(device) for t in (x, y, vx, mean, std)]
    order = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 1)
    net = build_e0().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    history = []
    best = None
    stale = 0
    out = ROOT / "runs/smoke/E0" / f"seed{seed}" / subject
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    info = {
        "baseline": provenance(),
        "held_out": subject,
        "seed": seed,
        "device": device,
        "subjects": roles,
        "training": {**cfg, "max_epochs": limit},
        "motion_index_sha256": digest(CACHE / "index.csv"),
        "split_sha256": digest(SPLITS),
        "torch": str(torch.__version__),
        "labels": CONFIG["labels"],
    }
    for epoch in range(1, limit + 1):
        net.train()
        total_loss = 0.0
        for batch in torch.randperm(len(x), generator=order).split(cfg["batch_size"]):
            inputs = x[batch]
            flip = (torch.rand(len(batch), generator=augment) < cfg["flip_probability"]).to(device)
            inputs[flip] = horizontal_flip(inputs[flip])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net((inputs - mean) / std), y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        scores = predict(net, vx, mean, std)
        uf1, uar = metrics(scores, vy)
        history.append(
            {"epoch": epoch, "loss": total_loss / len(x), "val_uf1": uf1, "val_uar": uar}
        )
        stale = 0 if best is None or uf1 > best[0] else stale + 1
        if best is None or (uf1, uar) > best:
            best = (uf1, uar)
            best_epoch = epoch
            reference = scores.clone()
            torch.save(
                {
                    "model": net.state_dict(),
                    "mean": mean.cpu(),
                    "std": std.cpu(),
                    "epoch": epoch,
                    "metadata": info,
                },
                checkpoint,
            )
        if stale >= cfg["patience"]:
            break
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reloaded = build_e0().to(device)
    reloaded.load_state_dict(state["model"], strict=True)
    scores = predict(reloaded, vx, state["mean"].to(device), state["std"].to(device))
    torch.testing.assert_close(scores, reference, rtol=1e-6, atol=1e-7)
    probs = scores.softmax(1)
    rows = []
    for key, logits, prob in zip(ids, scores, probs, strict=True):
        prediction = {
            "sample_id": key,
            "experiment": "E0",
            "fold": subject,
            "seed": seed,
            "split": "validation",
            "prediction": prob.argmax().item(),
        }
        for name, logit, p in zip(CONFIG["labels"], logits, prob, strict=True):
            prediction["logit_" + name] = logit.item()
            prediction["p_" + name] = p.item()
        rows.append(prediction)
    save_csv(out / "validation.csv", rows)
    save_csv(out / "history.csv", history)
    report = {
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "val_uf1": best[0],
        "val_uar": best[1],
        "reload_max_logit_error": (scores - reference).abs().max().item(),
        "n_predictions": len(rows),
        "n_test_predictions": 0,
        "checkpoint_sha256": digest(checkpoint),
    }
    save_json(out / "summary.json", {**info, **report})
    print("E0", device, roles["counts"], report)
