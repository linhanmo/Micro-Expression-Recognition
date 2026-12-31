"""CASME II LOSO: validate inputs, fit all candidates, select, then predict held-out clips."""

import hashlib
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import torch

from .baseline import provenance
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
    stable_id,
)
from .data import make_splits
from .motion import CACHE
from .regions import EXPERIMENTS, REGIONS, build_model
from .train import (
    fit_candidate,
    load_fold,
    load_index,
    predict_details,
    prediction_rows,
    read_motion,
    select_best,
    statistics,
    training_targets,
)
from .validation import check_candidates

RUN = ROOT / "runs/loso"
INTERVAL = 5
CANDIDATE_FILES = ("best.pt", "last.pt", "history.csv", "validation.csv", "summary.json")
TABLE_FIELDS = [
    "experiment",
    "seed",
    "held_out",
    "lambda_au",
    "best_epoch",
    "epochs_run",
    "val_uf1",
    "val_uar",
    "parameters",
    "elapsed_seconds",
    "checkpoint_sha256",
    "directory",
]


def protocol(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; verify the active environment and GPU driver.")
    # Normalize Git line endings. Reporting-only changes do not alter the fitting protocol.
    code = {}
    for name in (
        "baseline",
        "checkpoint",
        "common",
        "data",
        "motion",
        "regions",
        "train",
        "validation",
        "loso",
    ):
        content = Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n")
        code[name] = hashlib.sha256(content).hexdigest()
    base = {
        "schema": 1,
        "config": CONFIG,
        "code_sha256": code,
        "baseline": provenance(),
        "manifest_sha256": digest(MANIFESTS / "casme2.csv"),
        "split_sha256": digest(SPLITS),
        "motion_index_sha256": digest(CACHE / "index.csv"),
        "device": device,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if device == "cuda" else None,
        "libraries": {name: version(name) for name in ("numpy", "scikit-learn")},
    }
    return {"protocol_id": stable_id(base), **base}


@dataclass(frozen=True)
class Job:
    experiment: str
    seed: int
    subject: str
    coefficient: float

    @property
    def key(self):
        path = Path(self.experiment) / f"seed{self.seed}" / self.subject
        if self.experiment == "E3":
            path = path / f"lambda_{self.coefficient}"
        return path.as_posix()


def jobs(folds):
    config = CONFIG["experiment"]
    # Train all E0 folds before E1, E2 and E3. No test metrics enter this loop.
    for model in EXPERIMENTS:
        for seed in config["seeds"]:
            for subject in sorted(folds):
                for coefficient in config["au_lambdas"] if model == "E3" else [0.0]:
                    yield Job(model, seed, subject, coefficient)


def preflight(device):
    index = load_index()
    rows, files, folds = index
    if make_splits(rows, CONFIG["validation_groups"]) != folds:
        raise ValueError("LOSO split mismatch. Check the manifest and run split again.")
    if any(
        r["dataset"] != "casme2"
        or r["status"] != "accepted"
        or r["sample_id"].split("/")[1] != r["subject_id"]
        for r in rows
    ):
        raise ValueError("Expected accepted CASME II samples with matching subject IDs.")
    seeds = CONFIG["experiment"]["seeds"]
    lambdas = CONFIG["experiment"]["au_lambdas"]
    if (
        len(set(seeds)) != len(seeds)
        or len(seeds) < 2
        or not lambdas
        or len(set(lambdas)) != len(lambdas)
        or not all(0 < v < float("inf") for v in lambdas)
    ):
        raise ValueError("Invalid or repeated seeds / AU coefficients")
    if CONFIG["labels"] != ["positive", "negative", "surprise"]:
        raise ValueError("Expected class order: positive, negative, surprise")
    # Cache immutable, unnormalised motion. Neither model fitting nor statistics see test indices.
    motion = {key: read_motion(file) for key, file in files.items()}
    proto = protocol(device)
    plan = list(jobs(folds))
    n_groups = len(folds) * len(seeds)
    print(
        f"CASME II: {len(rows)} clips, {len(folds)} folds, seeds={seeds}, lambdas={lambdas} | {proto['hardware']}"
    )
    print(
        f"{len(plan)} fits -> {n_groups * len(EXPERIMENTS)} selections -> {len(rows) * len(seeds) * len(EXPERIMENTS)} out-of-fold predictions"
    )
    print("Protocol:", proto["protocol_id"], flush=True)
    return proto, plan, index, motion


@contextmanager
def writer(path):
    """OS releases this advisory lock even if the process is killed."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".writer.lock").open("a+b") as stream:
        try:
            if platform.system() == "Windows":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(f"Another process is writing {path}") from e
        yield


def sealed(directory, key, names):
    """A checkpoint alone is not a completion marker."""
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    try:
        record = read_json(marker)
    except (OSError, ValueError):
        return False
    if record.get("key") != key:
        return False
    return all(
        (directory / n).is_file() and digest(directory / n) == record.get("files", {}).get(n)
        for n in names
    )


def seal(directory, key, names):
    save_json(
        directory / "complete.json",
        {"key": key, "files": {k: digest(directory / k) for k in names}},
    )


def settings_for(proto, job, fold, coverage):
    return {
        k: proto[k]
        for k in (
            "protocol_id",
            "baseline",
            "device",
            "hardware",
            "motion_index_sha256",
            "manifest_sha256",
            "split_sha256",
            "torch",
        )
    } | {
        "held_out": job.subject,
        "seed": job.seed,
        "subjects": fold[2],
        "training": CONFIG["train"],
        "labels": CONFIG["labels"],
        "regions": CONFIG["regions"],
        "region_order": list(REGIONS),
        "train_au": coverage,
    }


def candidate_path(folder):
    return (folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder).as_posix()


def fit_all(root, proto, plan, index, motion, resume):
    results = []
    active = None
    started = time.monotonic()
    trained = 0
    for number, job in enumerate(plan, 1):
        folder = root / job.key
        key = f"{proto['protocol_id']}:{job.key}"
        if resume and sealed(folder, key, CANDIDATE_FILES):
            record = read_json(folder / "summary.json")
            if (
                record["protocol_id"],
                record["held_out"],
                record["seed"],
                record["experiment"],
                record["lambda_au"],
            ) != (proto["protocol_id"], job.subject, job.seed, job.experiment, job.coefficient):
                raise ValueError(f"Candidate metadata mismatch: {folder}")
            result = {**record, "directory": candidate_path(folder)}
            print(f"[{number}/{len(plan)}] reuse {job.key}", flush=True)
        else:
            if active != job.subject:
                fold = load_fold(job.subject, index=index, motion=motion)
                q, coverage = training_targets(fold[0][2])
                active = job.subject
            print(f"[{number}/{len(plan)}] {job.key}", flush=True)
            result = fit_candidate(
                job.experiment,
                job.coefficient,
                fold,
                q,
                settings_for(proto, job, fold, coverage),
                folder,
                save_every=INTERVAL,
                resume=resume,
            )
            seal(folder, key, CANDIDATE_FILES)
            trained += 1
        results.append(result)
        save_json(
            root / "progress.json",
            {
                "phase": "training",
                "protocol_id": proto["protocol_id"],
                "candidates_done": number,
                "candidates_total": len(plan),
                "last_completed": job.key,
            },
        )
    print(
        f"Candidates ready: {trained} trained, {len(plan) - trained} reused; {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return results


def freeze_selection(root, results, index, motion):
    """Complete and verify all inner choices before the first outer forward pass."""
    winners = []
    for seed in CONFIG["experiment"]["seeds"]:
        for subject in sorted(index[2]):
            group = [c for c in results if c["seed"] == seed and c["held_out"] == subject]
            fold = load_fold(subject, index=index, motion=motion)
            check_candidates(group, fold)
            for model in EXPERIMENTS:
                choices = [c for c in group if c["experiment"] == model]
                expected = CONFIG["experiment"]["au_lambdas"] if model == "E3" else [0.0]
                if sorted(c["lambda_au"] for c in choices) != sorted(expected):
                    raise ValueError(f"Incomplete candidates for {subject}/{seed}/{model}")
                winners.append(select_best(choices))
    save_csv(root / "candidates.csv", results, TABLE_FIELDS)
    save_csv(root / "selection.csv", winners, TABLE_FIELDS)
    return winners


def predict_held_out(candidate, rows, motion, device):
    """No test label, AU or test normalization is passed to the model."""
    folder = ROOT / candidate["directory"]
    path = folder / "best.pt"
    if digest(path) != candidate["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed since selection: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    for key in ("protocol_id", "experiment", "seed", "held_out", "lambda_au", "subjects"):
        if candidate[key] != meta[key]:
            raise ValueError(f"{key} mismatch in {path}")
    if state["epoch"] != candidate["best_epoch"]:
        raise ValueError(f"Wrong epoch in {path}")
    fold = candidate["held_out"]
    model_id = candidate["experiment"]
    train_ids = [r["sample_id"] for r in rows if r["subject_id"] in meta["subjects"]["train"]]
    mean, std = statistics(torch.stack([motion[key] for key in train_ids]))
    torch.testing.assert_close(state["mean"], mean, rtol=0, atol=0)
    torch.testing.assert_close(state["std"], std, rtol=0, atol=0)
    ids = [r["sample_id"] for r in rows if r["subject_id"] == fold]
    if not ids or set(train_ids) & set(ids) or meta["subjects"]["test"] != [fold]:
        raise ValueError(f"Invalid held-out set: {fold}")
    net = build_model(model_id)
    net.load_state_dict(state["model"], strict=True)
    x = torch.stack([motion[key] for key in ids]).to(device)
    output = predict_details(net.to(device), x, mean.to(device), std.to(device))
    records = prediction_rows(ids, output, model_id, fold, candidate["seed"], split="test")
    for record in records:
        record.update(
            lambda_au=candidate["lambda_au"],
            best_epoch=candidate["best_epoch"],
            checkpoint_sha256=candidate["checkpoint_sha256"],
        )
    return records


def infer_all(root, proto, winners, index, motion):
    combined = []
    inputs = [{"sample_id": r["sample_id"], "subject_id": r["subject_id"]} for r in index[0]]
    cached = 0
    for i, candidate in enumerate(winners, 1):
        folder = (
            root
            / "oof"
            / candidate["experiment"]
            / f"seed{candidate['seed']}"
            / candidate["held_out"]
        )
        key = stable_id(
            [
                proto["protocol_id"],
                candidate["checkpoint_sha256"],
                candidate["experiment"],
                candidate["seed"],
                candidate["held_out"],
                candidate["lambda_au"],
            ]
        )
        path = folder / "predictions.csv"
        if not sealed(folder, key, ["predictions.csv"]):
            records = predict_held_out(candidate, inputs, motion, proto["device"])
            save_csv(path, records)
            seal(folder, key, ["predictions.csv"])
        else:
            cached += 1
        combined.extend(read_csv(path))
        if i % len(EXPERIMENTS) == 0:
            save_json(
                root / "progress.json",
                {
                    "phase": "inference",
                    "protocol_id": proto["protocol_id"],
                    "selected_done": i,
                    "selected_total": len(winners),
                },
            )
            print(f"Outer inference: {i}/{len(winners)} models", flush=True)
    # E0 has no local scores; include the union, leaving its inapplicable fields empty.
    fields = list(dict.fromkeys(k for r in combined for k in r))
    save_csv(root / "predictions.csv", combined, fields)
    print(f"Saved {len(combined)} predictions, reusing {cached} sets.", flush=True)


def run_loso(device="auto", resume=False, dry_run=False):
    proto, plan, index, motion = preflight(device)
    root = RUN
    manifest = root / "protocol.json"
    if manifest.exists() and read_json(manifest) != proto:
        raise ValueError("Existing runs/loso protocol differs. Archive it before a new run.")
    if dry_run:
        completed = sum(
            sealed(root / job.key, f"{proto['protocol_id']}:{job.key}", CANDIDATE_FILES)
            for job in plan
        )
        print(f"Dry run: {completed}/{len(plan)} complete candidates. No training or inference.")
        return
    with writer(root):
        if manifest.exists():
            if not resume:
                raise ValueError("Existing LOSO run found. Use --resume to continue.")
            if read_json(manifest) != proto:
                raise ValueError("Cannot resume a different protocol.")
        else:
            if any(
                p.name != ".writer.lock" and not p.name.startswith(".protocol.json.")
                for p in root.iterdir()
            ):
                raise ValueError(
                    "Existing files without a valid runs/loso/protocol.json; archive first."
                )
            save_json(manifest, proto)
        torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        results = fit_all(root, proto, plan, index, motion, resume)
        winners = freeze_selection(root, results, index, motion)
        print(f"Selection frozen: {len(winners)} models. Starting outer inference.", flush=True)
        infer_all(root, proto, winners, index, motion)
        seal(
            root,
            proto["protocol_id"],
            ["protocol.json", "selection.csv", "candidates.csv", "predictions.csv"],
        )
        save_json(
            root / "progress.json",
            {
                "phase": "complete",
                "protocol_id": proto["protocol_id"],
                "candidates_done": len(results),
                "selected_done": len(winners),
            },
        )
        print("LOSO finished. Run: python -B -m src.mer evaluate --protocol loso")
