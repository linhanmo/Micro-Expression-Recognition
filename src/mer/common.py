import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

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


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix="." + path.name + ".", suffix=".tmp", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic_path(path) as tmp:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same_source_revision(component, recorded, current):
    if recorded == current:
        return True
    versions = read_json(ROOT / "configs/source_revisions.json")[component]
    return recorded in versions and current in versions


def save_csv(path, rows, fields=None):
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=fields if fields is not None else list(rows[0]), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))
