"""Protocol checks on the manifests produced by audit and split."""

import json
from collections import Counter

import pytest

from src.mer.common import MANIFESTS, SPLITS, read_csv, read_json
from src.mer.data import au_votes


@pytest.mark.parametrize(
    "au,expected",
    [
        ("L2+12", [0.5, 0.0, 0.0, 0.5]),
        ("4+9", [0.25, 0.25, 0.5, 0.0]),
        ("R2", [0.0, 1.0, 0.0, 0.0]),
        (12, [0.0, 0.0, 0.0, 1.0]),
        ("R10", None),
    ],
)
def test_au_votes(au, expected):
    assert au_votes(au) == expected


def test_source_screening():
    rows = read_csv(MANIFESTS / "casme2.csv")
    excluded = {r["sample_id"]: r["reason"] for r in read_csv(MANIFESTS / "excluded.csv")}
    assert excluded["casme2/sub04/EP12_01f"] == "apex_missing"
    assert excluded["casme2/sub05/EP09_05f"] == "apex_not_after_onset"
    assert Counter(row["label"] for row in rows) == {"0": 32, "1": 61, "2": 25}
    assert {r["sample_id"] for r in rows if r["au_valid"] == "0"} == {
        "casme2/sub06/EP16_05",
        "casme2/sub07/EP15_01",
    }
    for row in rows:
        if row["au_valid"] == "1":
            assert sum(json.loads(row["au_target"])) == pytest.approx(1.0)


def test_external_labels_are_separate():
    rows = read_csv(MANIFESTS / "partb_inputs.csv")
    assert not any(col in rows[0] for col in ["label", "au_raw", "au_target", "au_valid"])
    labels = {r["sample_id"]: r["label"] for r in read_csv(MANIFESTS / "partb_labels.csv")}
    assert {r["sample_id"] for r in rows} == set(labels)
    assert len(rows) == len(labels) == 38
    case = next(r for r in rows if r["sheet_row"] == "33")
    assert case["onset_path"].endswith("s16/disgust1_3/img552.jpg")
    assert labels[case["sample_id"]] == "2"


def test_loso_partitions():
    rows = read_csv(MANIFESTS / "casme2.csv")
    folds = read_json(SPLITS)["folds"]
    assert set(folds) == {r["subject_id"] for r in rows}
    assert folds["sub01"]["counts"] == {"train": 84, "val": 31, "test": 3}
    for subject, rule in folds.items():
        assert rule["test"] == [subject]
        assert sorted(rule["train"] + rule["val"] + rule["test"]) == sorted(folds)
        for field in ["train", "val"]:
            assert {r["label"] for r in rows if r["subject_id"] in rule[field]} == {"0", "1", "2"}
