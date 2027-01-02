import hashlib
from pathlib import Path
from statistics import mean, median

import torch

from .checkpoint import save_state
from .common import (
    CONFIG,
    MANIFESTS,
    ROOT,
    digest,
    read_csv,
    read_json,
    same_source_revision,
    save_csv,
    save_json,
    stable_id,
)
from .loso import RUN, protocol, same_training_sources, seal, sealed, writer
from .motion import recipe
from .regions import EXPERIMENTS, REGIONS, build_model, region_masks
from .train import (
    epoch_step,
    load_index,
    read_motion,
    statistics,
    training_targets,
    weights_id,
)

TRANSFER = ROOT / "runs/transfer"
FIT_FILES = ("model.pt", "history.csv", "summary.json")


def device_name(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return device


def source_protocol():
    saved = read_json(RUN / "protocol.json")
    key = saved["protocol_id"]
    if stable_id({k: v for k, v in saved.items() if k != "protocol_id"}) != key or not sealed(
        RUN, key, ["protocol.json", "candidates.csv", "selection.csv"]
    ):
        raise ValueError("Incomplete or changed P4 validation records")
    current = protocol("cpu")
    if not same_training_sources(saved, current):
        raise ValueError("P4 source mismatch: training code or baseline")
    for field in ("config", "manifest_sha256", "split_sha256", "motion_index_sha256"):
        if current[field] != saved[field]:
            raise ValueError("P4 source mismatch: " + field)
    return saved


def refit_plan(candidates, subjects, seeds, lambdas):
    choices = []
    details = []
    accounted = 0
    for seed in seeds:
        for model in EXPERIMENTS:
            options = []
            for lam in lambdas if model == "E3" else [0.0]:
                group = [
                    r
                    for r in candidates
                    if (int(r["seed"]), r["experiment"], float(r["lambda_au"]))
                    == (seed, model, lam)
                ]
                if sorted(r["held_out"] for r in group) != sorted(subjects):
                    raise ValueError(f"Incomplete validation grid: {model}, {seed}, {lam}")
                epochs = [int(r["best_epoch"]) for r in group]
                scores = [float(r["val_uf1"]) for r in group]
                if not all(0 <= v <= 1 for v in scores) or min(epochs) < 1:
                    raise ValueError("Invalid validation metric or epoch")
                accounted += len(group)
                row = {
                    "experiment": model,
                    "seed": seed,
                    "lambda_au": lam,
                    "epochs": int(median(epochs)),
                    "mean_val_uf1": mean(scores),
                    "folds": len(group),
                }
                options.append(row)
                details.append(row)
            choices.append(min(options, key=lambda r: (-r["mean_val_uf1"], r["lambda_au"])))
    if accounted != len(candidates):
        raise ValueError("Unexpected P4 candidates")
    return choices, details


def train_source(task, x, y, q, mean_, std, folder, refit_id, device):
    model, seed, lam = task["experiment"], task["seed"], task["lambda_au"]
    torch.manual_seed(seed)
    net = build_model(model).to(device)
    meta = {
        **task,
        "refit_id": refit_id,
        "samples": len(x),
        "initial_backbone": weights_id(getattr(net, "backbone", net)),
        "initial_heads": weights_id(net.heads) if model != "E0" else None,
    }
    optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG["train"]["learning_rate"])
    order = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 1)
    history = []
    for epoch in range(1, task["epochs"] + 1):
        stat = epoch_step(
            net, optimizer, (x, y, q if model == "E3" else None), mean_, std, lam, order, augment
        )
        history.append({"epoch": epoch, **stat})
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise FloatingPointError("Invalid source weights")
    save_state(
        folder / "model.pt",
        {"model": net.state_dict(), "mean": mean_.cpu(), "std": std.cpu(), "metadata": meta},
    )
    save_csv(folder / "history.csv", history)
    save_json(folder / "summary.json", {**meta, "checkpoint_sha256": digest(folder / "model.pt")})
    seal(folder, refit_id, FIT_FILES)


def refit(device="auto", resume=False, dry_run=False):
    device = device_name(device)
    p4 = source_protocol()
    rows, files, folds = load_index()
    choices, grid = refit_plan(
        read_csv(RUN / "candidates.csv"),
        folds,
        CONFIG["experiment"]["seeds"],
        CONFIG["experiment"]["au_lambdas"],
    )
    ids = [r["sample_id"] for r in rows]
    q, coverage = training_targets(ids)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x = torch.stack([read_motion(files[key]) for key in ids])
    y = torch.tensor([int(r["label"]) for r in rows])
    mean_, std = statistics(x)
    ref = {
        "refit_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "source_protocol": p4["protocol_id"],
        "candidates_sha256": digest(RUN / "candidates.csv"),
        "training": CONFIG["train"],
        "device": device,
        "torch": str(torch.__version__),
        "source_n": len(x),
        "source_manifest": digest(MANIFESTS / "casme2.csv"),
        "normalization": {"mean": mean_.flatten().tolist(), "std": std.flatten().tolist()},
        "preprocessing": recipe(),
        "regions": CONFIG["regions"],
        "region_order": list(REGIONS),
        "class_order": CONFIG["labels"],
        "training_au": coverage,
        "selection": choices,
    }
    for t in choices:
        print(
            f"{t['experiment']} seed={t['seed']} lambda={t['lambda_au']:g} epochs={t['epochs']} mean validation UF1={t['mean_val_uf1']:.6f}",
            flush=True,
        )
    if dry_run:
        return
    with writer(TRANSFER):
        protocol_file = TRANSFER / "protocol.json"
        if protocol_file.exists():
            saved = read_json(protocol_file)
            field = "refit_source_sha256"
            if (
                not resume
                or not same_source_revision("transfer.py", saved[field], ref[field])
                or {**ref, field: saved[field]} != saved
            ):
                raise ValueError(
                    "Existing transfer run; use --resume with the same source and settings"
                )
            ref = saved
        else:
            save_json(protocol_file, ref)
        refit_id = stable_id(ref)
        save_csv(TRANSFER / "validation_grid.csv", grid)
        save_csv(TRANSFER / "selection.csv", choices)
        x, y, q, mean_, std = [t.to(device) for t in (x, y, q, mean_, std)]
        mapped = int((q.sum(1) > 0).sum())
        records = []
        shared = {}
        heads = {}
        schedule = {}
        for task in choices:
            seed, model = task["seed"], task["experiment"]
            folder = TRANSFER / model / f"seed{seed}"
            if not sealed(folder, refit_id, FIT_FILES):
                train_source(task, x, y, q, mean_, std, folder, refit_id, device)
            record = read_json(folder / "summary.json")
            if (
                any(record[k] != v for k, v in task.items())
                or digest(folder / "model.pt") != record["checkpoint_sha256"]
            ):
                raise ValueError(f"Mismatched refitted model: {folder}")
            if shared.setdefault(seed, record["initial_backbone"]) != record["initial_backbone"]:
                raise ValueError("Backbone initialization changed")
            if (
                model != "E0"
                and heads.setdefault(seed, record["initial_heads"]) != record["initial_heads"]
            ):
                raise ValueError("Region initialization changed")
            history = read_csv(folder / "history.csv")
            if len(history) != task["epochs"]:
                raise ValueError("Incomplete source refit")
            for r in history:
                if int(r["au_examples"]) != (mapped if model == "E3" else 0):
                    raise ValueError("Bad number of AU targets in refit")
                if (
                    schedule.setdefault((seed, r["epoch"]), r["schedule_sha256"])
                    != r["schedule_sha256"]
                ):
                    raise ValueError("Augmentation mismatch")
            records.append(
                {
                    **task,
                    "file": (folder / "model.pt").relative_to(ROOT).as_posix(),
                    "checkpoint_sha256": record["checkpoint_sha256"],
                }
            )
            print(f"Frozen {len(records)}/{len(choices)}: {model}, seed {seed}", flush=True)
        freeze = {"refit_id": refit_id, "models": records, "masks": region_masks().tolist()}
        save_json(TRANSFER / "frozen.json", freeze)
        seal(
            TRANSFER,
            refit_id,
            ["protocol.json", "selection.csv", "validation_grid.csv", "frozen.json"],
        )


def frozen_models():
    ref = read_json(TRANSFER / "protocol.json")
    key = stable_id(ref)
    if not sealed(
        TRANSFER, key, ["protocol.json", "selection.csv", "validation_grid.csv", "frozen.json"]
    ):
        raise ValueError("Refit not complete or records changed")
    frozen = read_json(TRANSFER / "frozen.json")
    if (
        ref["source_protocol"] != source_protocol()["protocol_id"]
        or ref["preprocessing"] != recipe()
        or frozen["refit_id"] != key
        or frozen["masks"] != region_masks().tolist()
    ):
        raise ValueError("Frozen inputs are inconsistent with P4")
    return ref, frozen


def load_net(record, device, ref):
    path = ROOT / record["file"]
    if digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Changed model: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["metadata"]["refit_id"] != stable_id(ref) or any(
        state["metadata"][k] != record[k] for k in ("experiment", "seed", "lambda_au", "epochs")
    ):
        raise ValueError("Wrong frozen model identity")
    for k in ["mean", "std"]:
        if state[k].flatten().tolist() != ref["normalization"][k]:
            raise ValueError("Expected source-only normalization")
    model = build_model(record["experiment"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state["mean"].to(device), state["std"].to(device)
