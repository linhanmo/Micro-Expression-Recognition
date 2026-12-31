"""Frozen out-of-fold mechanism checks. This module never trains a model."""

import json

import cv2
import numpy as np
import pandas as pd
import torch

from .common import (
    CONFIG,
    REPORTS,
    ROOT,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
)
from .evaluate import score, selections
from .interventions import (
    SETTINGS,
    VARIANTS,
    centered_windows,
    eligible_windows,
    movement_variants,
    occlusion_effect,
    perturbation_maps,
    zeroed_inputs,
)
from .loso import RUN, sealed, writer
from .motion import make_flow
from .regions import REGIONS, build_model
from .train import load_index, predict, read_motion, statistics
from .transfer import device_name, source_protocol

OUT = REPORTS / "analysis"
LABELS = CONFIG["labels"]
SEEDS = CONFIG["experiment"]["seeds"]


def paired_source():
    proto = source_protocol()
    if not sealed(RUN, proto["protocol_id"], ["predictions.csv"]):
        raise ValueError("P4 predictions changed")
    rows, files, folds = load_index()
    models = selections(
        read_csv(RUN / "candidates.csv"),
        read_csv(RUN / "selection.csv"),
        folds,
        SEEDS,
        CONFIG["experiment"]["au_lambdas"],
    )
    records, metrics, _ = score(read_csv(RUN / "predictions.csv"), rows, models, SEEDS, LABELS)
    saved = read_json(REPORTS / "loso_receipt.json")
    if saved["protocol_id"] != proto["protocol_id"] or any(
        digest(REPORTS / f) != sha for f, sha in saved["files"].items()
    ):
        raise ValueError("Run evaluate --protocol loso before analysis")
    reference = read_csv(REPORTS / "loso_metrics.csv")
    if len(reference) != len(metrics):
        raise ValueError("Missing P4 metrics")
    for m, r in zip(metrics, reference, strict=True):
        if m["seed"] != int(r["seed"]) or m["experiment"] != r["experiment"]:
            raise ValueError("P4 results mismatch")
        np.testing.assert_allclose(
            [m["uf1"], m["uar"]], [float(r["uf1"]), float(r["uar"])], atol=1e-12
        )
    return proto, rows, files, folds, models, records


def margin_contributions(row):
    y = int(row["target"])
    scores = np.array([float(row["logit_" + k]) for k in LABELS])
    k = max((j for j in range(3) if j != y), key=lambda j: scores[j])
    terms = []
    for name in REGIONS:
        factor = float(row["weight_" + name])
        terms.append(
            factor
            * (float(row[f"local_{name}_{LABELS[y]}"]) - float(row[f"local_{name}_{LABELS[k]}"]))
        )
    global_gap = float(row["global_" + LABELS[y]]) - float(row["global_" + LABELS[k]])
    final_gap = float(scores[y] - scores[k])
    regional_gap = sum(terms)
    if not np.isclose(global_gap + regional_gap, final_gap, atol=2e-6, rtol=2e-6):
        raise ValueError("Decomposition failed for " + row["sample_id"])
    return {
        "rival": k,
        "full_gap": global_gap,
        "local_gap": regional_gap,
        "final_gap": final_gap,
        **{"weight_" + r: float(row["weight_" + r]) for r in REGIONS},
        **{"contribution_" + r: v for r, v in zip(REGIONS, terms, strict=True)},
    }


def assigned_weight(weights, q):
    active = np.flatnonzero(q)
    if not len(active):
        return None
    mass = float(np.asarray(weights)[active].sum())
    return mass, mass - len(active) / 4


def subject_model(candidate, proto, roles, train, device):
    path = ROOT / candidate["directory"] / "best.pt"
    if digest(path) != candidate["checkpoint_sha256"]:
        raise ValueError(f"Changed model: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    if (
        meta["subjects"] != roles
        or meta["protocol_id"] != proto["protocol_id"]
        or state["epoch"] != int(candidate["best_epoch"])
        or meta["seed"] != int(candidate["seed"])
        or meta["experiment"] != candidate["experiment"]
        or meta["held_out"] != candidate["held_out"]
        or meta["lambda_au"] != float(candidate["lambda_au"])
    ):
        raise ValueError("Incorrect outer-fold model")
    for k, v in zip(("mean", "std"), train, strict=True):
        torch.testing.assert_close(state[k], v, rtol=0, atol=0)
    net = build_model(meta["experiment"])
    net.load_state_dict(state["model"], strict=True)
    return net.to(device), state["mean"].to(device), state["std"].to(device)


def load_variants(files):
    cv2.setNumThreads(1)
    maps = perturbation_maps()
    flow = make_flow()
    inputs = {}
    variants = {}
    for sid, entry in files.items():
        inputs[sid] = read_motion(entry)
        with np.load(ROOT / entry["file"], allow_pickle=False) as data:
            variants[sid] = movement_variants(data["onset"], data["apex"], maps, flow)
    return inputs, variants


def intervention_outputs(proto, rows, files, folds, models, records, device):
    """Predict every window for each clip before looking up which regions the AU labels mark."""
    original, variants = load_variants(files)
    windows, _ = centered_windows()
    saved = {(r["experiment"], int(r["seed"]), r["sample_id"]): r for r in records}
    out = []
    max_error = 0.0
    for fold, roles in folds.items():
        ids = [r["sample_id"] for r in rows if r["subject_id"] == fold]
        train = statistics(
            torch.stack(
                [original[r["sample_id"]] for r in rows if r["subject_id"] in roles["train"]]
            )
        )
        raw = torch.stack([original[k] for k in ids]).to(device)
        pert = torch.stack([variants[k] for k in ids]).to(device)
        masked = zeroed_inputs(raw, windows)
        inputs = torch.cat((pert, masked), dim=1)
        for seed in SEEDS:
            for m in ("E0", "E3"):
                net, mu, sigma = subject_model(models[m, seed, fold], proto, roles, train, device)
                before = predict(net, raw, mu, sigma)
                expected = torch.tensor(
                    [[float(saved[m, seed, k]["logit_" + label]) for label in LABELS] for k in ids]
                )
                torch.testing.assert_close(before, expected, rtol=2e-5, atol=2e-5)
                max_error = max(max_error, float((before - expected).abs().max()))
                base_probs = before.softmax(1).numpy()
                logits = predict(net, inputs.flatten(0, 1), mu, sigma)
                probabilities = logits.softmax(1).view(len(ids), len(VARIANTS) + 4, 3).numpy()
                for i, k in enumerate(ids):
                    y = int(saved[m, seed, k]["target"])
                    row = {
                        "sample_id": k,
                        "seed": seed,
                        "fold": fold,
                        "experiment": m,
                        "target": y,
                        "original": float(base_probs[i, y]),
                    }
                    row.update(
                        {
                            n: float(v)
                            for n, v in zip(
                                VARIANTS, probabilities[i, : len(VARIANTS), y], strict=True
                            )
                        }
                    )
                    row.update(
                        {
                            "mask_" + r: float(v)
                            for r, v in zip(
                                REGIONS, probabilities[i, len(VARIANTS) :, y], strict=True
                            )
                        }
                    )
                    for op in ["shift", "brow"]:
                        row["D_" + op] = (
                            abs(row[op + "_plus"] - row["identity"])
                            + abs(row[op + "_minus"] - row["identity"])
                        ) / 2
                    out.append(row)
        print(f"{fold}: {len(ids)} held-out clips checked", flush=True)
    if len(out) != len(rows) * len(SEEDS) * 2:
        raise ValueError("Incomplete intervention predictions")
    return out, max_error


def region_details(rows, records, interventions):
    au = {
        r["sample_id"]: np.array(json.loads(r["au_target"]) if r["au_target"] else [0.0] * 4)
        for r in rows
    }
    windows, masks = centered_windows()
    details = []
    alignment = []
    occluded = []
    excluded = []
    for row in records:
        if row["experiment"] == "E0":
            continue
        key = row["sample_id"]
        q = au[key]
        m = row["experiment"]
        base = {
            "sample_id": key,
            "fold": row["fold"],
            "seed": int(row["seed"]),
            "experiment": m,
            "target": int(row["target"]),
            "prediction": int(row["prediction"]),
            "correct": int(row["correct"]),
        }
        details.append({**base, **margin_contributions(row)})
        if m not in ("E2", "E3") or not q.any():
            continue
        mass, excess = assigned_weight([float(row["weight_" + k]) for k in REGIONS], q)
        marked = "+".join(k for k, v in zip(REGIONS, q, strict=True) if v > 0)
        primary = "+".join(k for k, v in zip(REGIONS, q, strict=True) if v == q.max())
        alignment.append(
            {
                **base,
                "size": int((q > 0).sum()),
                "marked": marked,
                "primary": primary,
                "mass": mass,
                "excess": excess,
            }
        )
    for row in interventions:
        key = row["sample_id"]
        active = au[key] > 0
        marked, controls = eligible_windows(active, windows, masks)
        effect = occlusion_effect(
            row["original"], np.array([row["mask_" + name] for name in REGIONS]), marked, controls
        )
        if effect is None:
            if row["experiment"] == "E0" and row["seed"] == SEEDS[0]:
                excluded.append(
                    {
                        "sample_id": key,
                        "reason": "no_mapped_au"
                        if not len(marked)
                        else "all_regions"
                        if len(marked) == 4
                        else "no_valid_control",
                    }
                )
            continue
        occluded.append(
            {
                **{k: row[k] for k in ("sample_id", "seed", "experiment", "fold", "target")},
                "size": len(marked),
                "marked": "+".join(REGIONS[i] for i in marked),
                "controls": "+".join(REGIONS[i] for i in controls),
                "drop_marked": effect[0],
                "drop_control": effect[1],
                "D_occlusion": effect[2],
            }
        )
    return details, alignment, occluded, excluded


def pair_values(data, metric, treatment, base, fields):
    """One row per sample/seed with paired values, before any aggregation."""
    attrs = ["sample_id", "fold", "seed", "target", *fields]
    frame = pd.DataFrame(data)
    sides = frame.pivot(index=attrs, columns="experiment", values=metric)
    if sides[[base, treatment]].isna().any().any() or sides.empty:
        raise ValueError("Unpaired records: " + metric)
    sides["delta"] = sides[treatment] - sides[base]
    return sides.reset_index()


def paired_summaries(frame, metric, treatment, base, groups):
    result = []
    per_seed = []

    def one(block, group, level):
        if block.empty:
            return
        values = block.groupby("seed")[[base, treatment, "delta"]].mean()
        per_clip = block.groupby("sample_id").size()
        if sorted(values.index) != sorted(SEEDS) or (per_clip != len(SEEDS)).any():
            raise ValueError("Missing seed for paired sample")
        info = {
            "metric": metric,
            "comparison": f"{treatment}-{base}",
            "group": group,
            "level": level,
            "clips": len(per_clip),
        }
        for seed, row in values.iterrows():
            per_seed.append(
                {
                    **info,
                    "seed": seed,
                    "base": row[base],
                    "treatment": row[treatment],
                    "delta": row["delta"],
                }
            )
        summary = dict(info)
        for name, k in [("base", base), ("treatment", treatment), ("delta", "delta")]:
            summary[name + "_mean"] = float(values[k].mean())
            summary[name + "_std"] = float(values[k].std(ddof=1))
        result.append(summary)

    one(frame, "all", "all")
    for g in groups:
        for level, block in frame.groupby(g):
            one(block, g, str(level))
    return result, per_seed


def analyze(device="auto"):
    from .case_report import write_analysis

    device = device_name(device)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    proto, rows, files, folds, models, records = paired_source()
    with writer(OUT):
        interventions, err = intervention_outputs(
            proto, rows, files, folds, models, records, device
        )
        details, alignment, occluded, excluded = region_details(rows, records, interventions)
        save_csv(OUT / "perturbation.csv", interventions)
        save_csv(OUT / "contributions.csv", details)
        save_csv(OUT / "region_mass.csv", alignment)
        save_csv(OUT / "occlusion.csv", occluded)
        save_csv(OUT / "exclusions.csv", excluded, ["sample_id", "reason"])
        per_seed = []
        results = []
        for data, key, base, fields in [
            (interventions, "D_shift", "E0", []),
            (interventions, "D_brow", "E0", []),
            (
                [r for r in alignment if r["size"] < 4],
                "excess",
                "E2",
                ["size", "primary", "marked"],
            ),
            (occluded, "D_occlusion", "E0", ["size", "marked"]),
        ]:
            table = pair_values(data, key, "E3", base, fields)
            save_csv(OUT / f"{key}_paired.csv", table.to_dict("records"))
            totals, seeds = paired_summaries(table, key, "E3", base, ["target", *fields])
            per_seed.extend(seeds)
            results.extend(totals)
            print(totals[0], flush=True)
        save_csv(OUT / "mechanisms.csv", results)
        save_csv(OUT / "by_seed.csv", per_seed)
        run = {
            "p4_id": proto["protocol_id"],
            "p4_predictions": digest(RUN / "predictions.csv"),
            "device": device,
            "interventions": SETTINGS,
            "max_original_logit_error": err,
            "fold_models_checked": len(folds) * len(SEEDS) * 2,
            "n_source": len(rows),
            "seeds": SEEDS,
            "excluded": excluded,
            "n_au_all_regions": len({r["sample_id"] for r in alignment if r["size"] == 4}),
        }
        save_json(OUT / "protocol.json", run)
        write_analysis(OUT, run, results, details, files, records, interventions)
        save_json(
            OUT / "receipt.json",
            {
                "p4_id": proto["protocol_id"],
                "files": {
                    p.name: digest(p)
                    for p in OUT.iterdir()
                    if p.suffix in (".csv", ".md", ".png", ".json") and p.name != "receipt.json"
                },
            },
        )
        print("Report:", OUT / "summary.md")
