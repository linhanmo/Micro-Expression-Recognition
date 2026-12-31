"""P5: selection, label isolation, occlusion geometry and evidence attribution."""

from itertools import product

import numpy as np
import pytest
import torch

from src.mer.analysis import assigned_weight, margin_contributions
from src.mer.case_report import representative_cases
from src.mer.interventions import (
    centered_windows,
    eligible_windows,
    occlusion_effect,
    perturbation_maps,
    sample_frame,
    zeroed_inputs,
)
from src.mer.partb import score_target
from src.mer.regions import EXPERIMENTS, REGIONS
from src.mer.transfer import refit_plan


def test_select_source_mean_then_conditional_median():
    subjects = ["a", "b", "c"]
    rows = []
    for model in EXPERIMENTS:
        for ix, subject in enumerate(subjects):
            for lam in [0.1, 0.3, 1.0] if model == "E3" else [0.0]:
                # 0.1 and 0.3 tie on the source mean; winners of individual folds vary.
                values = {
                    0.0: [0.5, 0.4, 0.6],
                    0.1: [0.5, 0.5, 0.5],
                    0.3: [0.25, 0.5, 0.75],
                    1.0: [0.75, 0.25, 0.25],
                }
                rows.append(
                    {
                        "seed": 42,
                        "experiment": model,
                        "held_out": subject,
                        "lambda_au": lam,
                        "val_uf1": values[lam][ix],
                        "best_epoch": ([19, 23, 7] if lam == 0.1 else [8, 2, 5])[ix],
                    }
                )
    chosen, grid = refit_plan(rows, subjects, [42], [0.1, 0.3, 1.0])
    assert len(chosen) == 4 and len(grid) == 6
    assert [(r["lambda_au"], r["epochs"]) for r in chosen] == [(0.0, 5)] * 3 + [(0.1, 19)]
    with pytest.raises(ValueError, match="Incomplete"):
        refit_plan(rows[:-1], subjects, [42], [0.1, 0.3, 1.0])


def test_no_label_or_duplicate_predictions_and_true_id_join():
    labels = ["positive", "negative", "surprise"]
    ids = ["a", "b", "c"]
    targets = [{"sample_id": key, "label": i} for i, key in enumerate(ids)]
    models = []
    rows = []
    for model in EXPERIMENTS:
        meta = {
            "experiment": model,
            "seed": 42,
            "epochs": 5,
            "checkpoint_sha256": model,
            "lambda_au": 0.1 if model == "E3" else 0.0,
        }
        models.append(meta)
        for i, key in enumerate(ids):
            row = {
                **meta,
                "sample_id": key,
                "split": "transfer",
                "fold": "all_casme2",
                "prediction": i,
            }
            for j, label in enumerate(labels):
                p = 0.8 if j == i else 0.1
                row["logit_" + label] = row["global_" + label] = np.log(p)
                row["p_" + label] = p
                if model != "E0":
                    for r in REGIONS:
                        row["weight_" + r] = 0.25
                        row[f"local_{r}_{label}"] = 0.0
            rows.append(row)
    args = targets[::-1], ids, models, [42], labels
    joined, metrics, cm = score_target(rows[::-1], *args)
    assert len(joined) == 12 and len(cm) == 12 and all(r["uf1"] == r["uar"] == 1 for r in metrics)
    for bad in [
        rows[:-1],
        rows + [rows[-1]],
        [{**rows[0], "target": 0}, *rows[1:]],
        [{**rows[0], "checkpoint_sha256": "changed"}, *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            score_target(bad, *args)


def test_equal_area_zero_motion_and_control_restriction():
    windows, masks = centered_windows()
    x = torch.full((2, 3, 60, 60), 2.0)
    perturbed = zeroed_inputs(x, windows)
    assert (perturbed == 0).sum((2, 3, 4)).eq(3 * 9 * 9).all()
    assert x.eq(2).all()
    for enabled in product([False, True], repeat=4):
        marked, controls = eligible_windows(enabled, windows, masks)
        assert not set(marked) & set(controls)
        assert not (windows[controls] & masks[marked].any(0)).any()
        if not all(enabled) and any(enabled):
            assert len(marked) > 0 and len(controls) > 0
    p = np.array([0.2, 0.4, 0.6, 0.8])
    s, c = eligible_windows([True, True, False, False], windows, masks)
    assert occlusion_effect(0.9, p, s, c) == pytest.approx((0.6, 0.2, 0.4))
    assert occlusion_effect(0.9, p, [], c) is None and occlusion_effect(0.9, p, s, []) is None


def test_brow_and_shift_are_opposites_on_valid_pixels():
    maps = perturbation_maps()
    x, y = maps[0]
    for plus, minus in ((1, 2), (3, 4)):
        np.testing.assert_allclose(maps[plus][0] - x, x - maps[minus][0], atol=3e-6)
        np.testing.assert_array_equal(maps[plus][1], y)
        assert np.max(abs(maps[plus][0] - x)) == pytest.approx(1.0)
    np.testing.assert_array_equal(maps[3][0][25:], x[25:])
    ramp = np.tile(np.arange(60, dtype=np.uint8), (60, 1))
    for i, offset in enumerate([0, -1, 1]):
        np.testing.assert_allclose(sample_frame(ramp, maps[i])[:, 1:-1], ramp[:, 1:-1].astype(np.int16) + offset)


def test_high_weight_can_decrease_true_class_gap():
    row = {
        "target": 0,
        "logit_positive": 0.4,
        "logit_negative": 0.9,
        "logit_surprise": 0.8,
        "global_positive": 1.0,
        "global_negative": 0.9,
        "global_surprise": 0.8,
    }
    for i, part in enumerate(REGIONS):
        row["weight_" + part] = [0.6, 0.2, 0.1, 0.1][i]
        row["local_" + part + "_positive"] = -1.0 if i == 0 else 0.0
        row["local_" + part + "_negative"] = 0.0
    result = margin_contributions(row)
    assert result["rival"] == 1 and result["contribution_left_eye"] == pytest.approx(-0.6)
    assert result["final_gap"] == pytest.approx(-0.5)
    assert assigned_weight([0.6, 0.2, 0.1, 0.1], [1, 0, 0, 0]) == pytest.approx((0.6, 0.35))
    assert assigned_weight([0.6, 0.2, 0.1, 0.1], [0, 0, 0, 0]) is None


def test_cases_are_not_the_most_extreme():
    rows = [
        {
            "sample_id": str(i),
            "experiment": "E3",
            "seed": 42,
            "correct": int(gap > 0),
            "final_gap": gap,
        }
        for i, gap in enumerate([-20, -2, -1, 1, 2, 9])
    ]
    assert [v["final_gap"] for v in representative_cases(rows, 42)] == [2, -2]
