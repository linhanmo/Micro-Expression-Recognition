"""Workspace paths and deterministic, UTF-8 experiment records."""

import csv
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "configs/project.yaml").read_text(encoding="utf-8-sig"))
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"
MANIFESTS = ART / "manifests"
SPLITS = ART / "splits/loso.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_id(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=fields if fields is not None else list(rows[0]), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))
