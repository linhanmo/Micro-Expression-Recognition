"""Exercise the real training code only on generated data in pytest's temporary root."""

import numpy as np
import pytest
import torch

from src.mer import evaluate, loso, train
from src.mer.common import CONFIG, digest, read_csv, read_json, save_csv, save_json
from src.mer.data import make_splits
from src.mer.motion import recipe
from src.mer.regions import EXPERIMENTS


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    """Three synthetic subjects, two seeds. No access to real test frames or outputs."""
    cache = tmp_path / "motion"
    manifests = tmp_path / "manifests"
    splits = tmp_path / "splits.json"
    run = tmp_path / "run"
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(loso, "RUN", run)
    for mod in (evaluate, train, loso):
        monkeypatch.setattr(mod, "MANIFESTS", manifests)
        monkeypatch.setattr(mod, "SPLITS", splits)
    for mod in (train, loso):
        monkeypatch.setattr(mod, "CACHE", cache)
    subjects = ["sim01", "sim02", "sim03"]
    monkeypatch.setitem(CONFIG, "validation_groups", [[s] for s in subjects])
    monkeypatch.setitem(CONFIG, "experiment", {"seeds": [51, 52], "au_lambdas": [0.1, 0.3, 1.0]})
    monkeypatch.setitem(CONFIG, "train", {**CONFIG["train"], "max_epochs": 1, "batch_size": 3})
    rng = np.random.default_rng(13)
    cache.mkdir()
    records = []
    files = []
    for sub in subjects:
        for y in range(3):
            sid = f"casme2/{sub}/example{y}"
            records.append(
                {
                    "dataset": "casme2",
                    "sample_id": sid,
                    "subject_id": sub,
                    "label": y,
                    "status": "accepted",
                    "au_valid": int(y != 1),
                    "au_raw": ["12", "L10", "R2"][y],
                    "au_target": ["[0,0,0,1]", "", "[0,1,0,0]"][y],
                }
            )
            path = cache / f"{sub}_{y}.npz"
            np.savez(
                path, x=rng.normal(loc=subjects.index(sub), size=(3, 60, 60)).astype(np.float32)
            )
            files.append({"sample_id": sid, "file": path.as_posix(), "sha256": digest(path)})
    save_csv(manifests / "casme2.csv", records)
    save_csv(cache / "index.csv", files)
    source_hash = digest(manifests / "casme2.csv")
    save_json(
        splits,
        {
            "manifest_sha256": source_hash,
            "folds": make_splits(records, CONFIG["validation_groups"]),
        },
    )
    save_json(
        cache / "provenance.json",
        {
            "inputs": recipe(),
            "manifest_sha256": source_hash,
            "index_sha256": digest(cache / "index.csv"),
        },
    )
    return run


def test_complete_pipeline_and_resume(simulation, tmp_path, monkeypatch):
    run = simulation
    out = tmp_path / "outputs"
    loso.run_loso("cpu", dry_run=True)
    assert not run.exists()
    with pytest.raises(ValueError, match="incomplete"):
        evaluate.evaluate_loso(run, out)
    # Interruption exactly between model selection and test inference.
    real = loso.predict_held_out

    def interrupt(*args):
        assert len(read_csv(run / "selection.csv")) == 24
        assert len(read_csv(run / "candidates.csv")) == 36
        raise KeyboardInterrupt

    monkeypatch.setattr(loso, "predict_held_out", interrupt)
    with pytest.raises(KeyboardInterrupt):
        loso.run_loso("cpu", resume=True)
    assert not (run / "complete.json").exists()
    with pytest.raises(ValueError, match="--resume"):
        loso.run_loso("cpu")

    def forbidden(*args, **kwargs):
        pytest.fail("Completed model was trained again")

    monkeypatch.setattr(loso, "fit_candidate", forbidden)

    def inspect(record, inputs, *args):
        assert all(set(x) == {"sample_id", "subject_id"} for x in inputs)
        return real(record, inputs, *args)

    monkeypatch.setattr(loso, "predict_held_out", inspect)
    loso.run_loso("cpu", resume=True)
    raw = read_csv(run / "predictions.csv")
    assert len(raw) == 72 and not any("target" in r or "label" in r for r in raw)
    assert all(r["sample_id"].split("/")[1] == r["fold"] for r in raw)
    evaluate.evaluate_loso(run, out)
    assert len(read_csv(out / "loso_metrics.csv")) == 8
    assert len(read_csv(out / "loso_paired.csv")) == 8
    assert len(read_csv(out / "loso_predictions.csv")) == 72
    assert (out / "loso_confusion.png").read_bytes().startswith(b"\x89PNG")
    assert read_json(out / "loso_receipt.json")["predictions"] == 72
    # A missing inner file must be restored from its snapshot, not reused silently.
    path = run / "E0/seed51/sim01/validation.csv"
    before = path.read_bytes()
    path.unlink()
    fitted = []

    def track(*args, **kwargs):
        fitted.append(args[0])
        return train.fit_candidate(*args, **kwargs)

    monkeypatch.setattr(loso, "fit_candidate", track)
    monkeypatch.setattr(train, "epoch_step", forbidden)
    loso.run_loso("cpu", resume=True)
    assert fitted == ["E0"] and path.read_bytes() == before
    monkeypatch.setattr(loso, "predict_held_out", forbidden)
    loso.run_loso("cpu", resume=True)
    # Broken aggregate or changed protocol cannot be silently scored / mixed.
    (run / "predictions.csv").write_text("broken", encoding="utf8")
    with pytest.raises(ValueError, match="changed LOSO"):
        evaluate.evaluate_loso(run, out)
    monkeypatch.setitem(CONFIG["train"], "learning_rate", 0.02)
    with pytest.raises(ValueError, match="protocol differs"):
        loso.run_loso("cpu", resume=True)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_exact_resume_from_middle_of_candidate(simulation, tmp_path, monkeypatch, device):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fold = train.load_fold("sim01")
    q, _ = train.training_targets(fold[0][2])
    args = (
        "E3",
        0.3,
        fold,
        q,
        {
            "seed": 51,
            "device": device,
            "held_out": "sim01",
            "training": {**CONFIG["train"], "max_epochs": 6},
        },
    )
    clean = tmp_path / "reference"
    restored = tmp_path / "restored"
    train.fit_candidate(*args, clean, save_every=2)
    # After two saved epochs and a partially executed third, the restart must replay the third.
    original = train.epoch_step
    calls = []

    def stop(*a):
        stats = original(*a)
        calls.append(stats)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return stats

    monkeypatch.setattr(train, "epoch_step", stop)
    with pytest.raises(KeyboardInterrupt):
        train.fit_candidate(*args, restored, save_every=2)
    assert not (restored / "summary.json").exists()
    train.fit_candidate(*args, restored, save_every=2, resume=True)
    assert len(calls) == 7
    for f in ["history.csv", "validation.csv"]:
        assert (clean / f).read_bytes() == (restored / f).read_bytes()
    for ckpt in ("last.pt", "best.pt"):
        a, b = [
            torch.load(d / ckpt, weights_only=True, map_location="cpu")["model"]
            for d in [clean, restored]
        ]
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pooled_scores_single_class_folds_and_paired_sample_sd():
    # Every test fold has just one class. The metric must pool the clips first.
    labels = ["positive", "negative", "surprise"]
    source = [
        {"sample_id": f"id{i}", "subject_id": f"s{y}", "label": y}
        for i, y in enumerate([0, 0, 1, 2])
    ]
    seeds = [1, 2]
    rows = []
    winners = {}
    for m in EXPERIMENTS:
        for seed in seeds:
            for r in source:
                chosen = {
                    "best_epoch": 1,
                    "lambda_au": 0.1 if m == "E3" else 0.0,
                    "checkpoint_sha256": "demo",
                }
                winners[m, seed, r["subject_id"]] = chosen
                perfect = (m == "E3") == (seed == 1)
                pred = r["label"] if perfect else 0
                row = {
                    **chosen,
                    "sample_id": r["sample_id"],
                    "fold": r["subject_id"],
                    "prediction": pred,
                    "seed": seed,
                    "experiment": m,
                    "split": "test",
                }
                probs = np.array([0.1, 0.1, 0.1])
                probs[pred] = 0.8
                for label, p in zip(labels, probs, strict=True):
                    row["p_" + label] = p
                    row["logit_" + label] = row["global_" + label] = np.log(p)
                    for region in ("left_eye", "right_eye", "nose", "mouth"):
                        row[f"weight_{region}"] = 0.25
                        row[f"local_{region}_{label}"] = 0.0
                rows.append(row)
    joined, metrics, matrices = evaluate.score(rows[::-1], source, winners, seeds, labels)
    assert len(joined) == 32 and len(matrices) == 24
    assert metrics[0]["uf1"] == pytest.approx(2 / 9)
    assert metrics[0]["uar"] == pytest.approx(1 / 3)
    summary, pairs, deltas = evaluate.comparisons(metrics, seeds, labels)
    assert summary[0]["uf1_std"] == pytest.approx((7 / 9) / np.sqrt(2))
    assert [r["uf1"] for r in pairs if r["comparison"] == "E3-E0"] == pytest.approx([7 / 9, -7 / 9])
    assert deltas[0]["uf1_mean"] == pytest.approx(0.0)
    assert deltas[0]["uf1_std"] == pytest.approx((7 / 9) * np.sqrt(2))
    for bad in [
        rows[:-1],
        rows + [rows[0]],
        [{**rows[0], "fold": "s1"}, *rows[1:]],
        [{**rows[0], "target": 0}, *rows[1:]],
        [{**rows[0], "p_positive": float("nan")}, *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            evaluate.score(bad, source, winners, seeds, labels)
