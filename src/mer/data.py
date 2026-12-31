"""Read the two released workbooks. Keep target labels out of inference manifests."""

import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256

from openpyxl import load_workbook
from PIL import Image

from .common import (
    CONFIG,
    MANIFESTS,
    REPORTS,
    ROOT,
    SPLITS,
    digest,
    read_csv,
    save_csv,
    save_json,
)


def au_tally(raw):
    """Return the normalized training target plus explicitly unmapped codes."""
    unmapped = []
    votes = [0.0, 0.0, 0.0, 0.0]
    for token in str(raw).upper().split("+"):
        m = re.fullmatch(r"([LR]?)(?:AU)?(\d+)", token.strip())
        if not m:
            if token.strip() and token.strip() not in {"NONE", "/"}:
                unmapped.append(token.strip())
            continue
        side, number = m[1], int(m[2])
        if number in {1, 2, 4, 5, 7}:
            if side:
                votes["LR".index(side)] += 1
            else:
                votes[0] += 0.5
                votes[1] += 0.5
        elif number == 9:
            votes[2] += 1
        elif number in {12, 14, 15, 17, 20, 23, 24, 25, 26}:
            votes[3] += 1
        else:
            unmapped.append(f"AU{number}")
    return ([v / sum(votes) for v in votes] if any(votes) else None), unmapped


def au_votes(raw):
    return au_tally(raw)[0]


def annotations(db):
    cfg = CONFIG["data"][db]
    with closing(load_workbook(ROOT / cfg["workbook"], read_only=True, data_only=True)) as wb:
        if db == "casme2":
            for row_num, row in enumerate(wb["Sheet1"].values, 1):
                if row_num > 1 and row[0] is not None:
                    yield row_num, f"sub{int(row[0]):02d}", row[1], row[3:6], row[7], row[8], True
        else:
            lookup = {}
            for _, folder, idx in wb["naming rule1"].values:
                if lookup.setdefault(idx, folder) != folder:
                    raise ValueError(f"Ambiguous Part B subject: {idx}")
            for row_num, row in enumerate(wb["CASFEcode_final"].values, 1):
                yield (
                    row_num,
                    lookup[row[0]],
                    row[1],
                    row[2:5],
                    None,
                    row[6],
                    row[7] == "micro-expression",
                )


def check_pair(row, folder):
    a, b, c = (row[k] for k in ("onset", "apex", "offset"))
    if type(a) is not int or a <= 0:
        return "onset_invalid"
    if type(b) is not int:
        return "apex_missing"
    if b <= a:
        return "apex_not_after_onset"
    if isinstance(c, int) and c > 0 and b > c:
        return "apex_after_offset"
    frames = defaultdict(list)
    for path in folder.glob("img*.jpg"):
        match = re.fullmatch(r"img(\d+)", path.stem)
        if match:
            frames[int(match[1])].append(path)
    for field, idx in [("onset", a), ("apex", b)]:
        if len(frames[idx]) != 1:
            return f"{field}_absent_or_ambiguous"
        path = frames[idx][0]
        row[field + "_path"] = path.relative_to(ROOT).as_posix()
        try:
            with Image.open(path) as image:
                pixels = image.convert("RGB")
                row[field + "_sha256"] = sha256(pixels.tobytes()).hexdigest()
        except OSError:
            return f"{field}_unreadable"
    if row["onset_sha256"] == row["apex_sha256"]:
        return "identical_frames"
    return ""


def inventory(db):
    cfg = CONFIG["data"][db]
    seen = set()
    for line, subject, clip, idx, au, emotion, micro in annotations(db):
        key = f"{db}/{subject}/{clip}"
        if key in seen:
            raise ValueError("Duplicate sample: " + key)
        seen.add(key)
        row = {
            "dataset": db,
            "sheet_row": line,
            "sample_id": key,
            "subject_id": subject,
            "clip_id": clip,
            "onset": idx[0],
            "apex": idx[1],
            "offset": idx[2],
        }
        if not micro:
            reason = "not_micro"
        elif emotion not in cfg["labels"]:
            reason = "outside_classes"
        else:
            reason = check_pair(row, ROOT / cfg["root"] / subject / clip)
            row["label"] = cfg["labels"].index(emotion)
            if db == "casme2":
                q = au_votes(au)
                row.update(
                    au_raw=au, au_valid=int(q is not None), au_target=json.dumps(q) if q else ""
                )
        row.update(status="excluded" if reason else "accepted", reason=reason)
        yield row


def audit():
    report = ["# 数据核查", ""]
    excluded = []
    for db, cfg in CONFIG["data"].items():
        raw = list(inventory(db))
        valid = [r for r in raw if not r["reason"]]
        if not valid:
            raise ValueError(f"{db}: no valid pairs found; check the paths and files")
        excluded.extend(r for r in raw if r["reason"])
        if db == "partb":
            save_csv(MANIFESTS / "partb_labels.csv", valid, ["sample_id", "label"])
            save_csv(MANIFESTS / "partb_inputs.csv", valid, [k for k in valid[0] if k != "label"])
        else:
            save_csv(MANIFESTS / "casme2.csv", valid)
        reasons = Counter(r["reason"] for r in raw if r["reason"])
        groups = defaultdict(Counter)
        for r in valid:
            groups[r["subject_id"]][r["label"]] += 1
        counts = Counter(r["label"] for r in valid)
        micro = len(raw) - reasons["not_micro"]
        summary = f"{db}: 总数 {len(raw)}，微表情 {micro}，三类候选 {micro - reasons['outside_classes']}，双帧有效 {len(valid)}，受试者 {len(groups)}，正/负/惊 {counts[0]}/{counts[1]}/{counts[2]}"
        print(summary)
        report.extend(
            [
                "## " + db,
                "",
                summary,
                "",
                f"标注表 SHA-256：`{digest(ROOT / cfg['workbook'])}`",
                "",
                "排除：" + "、".join(f"{k} × {v}" for k, v in reasons.items()),
                "",
            ]
        )
        if db == "casme2":
            mapped = Counter(r["label"] for r in valid if r["au_valid"])
            report += [
                f"AU 可映射：{sum(mapped.values())}/{len(valid)}（正/负/惊 {mapped[0]}/{mapped[1]}/{mapped[2]}）。",
                "",
            ]
        report += ["|受试者|正性|负性|惊讶|总计|", "|---|---:|---:|---:|---:|"]
        for sub, c in sorted(groups.items()):
            report.append(f"|{sub}|{c[0]}|{c[1]}|{c[2]}|{sum(c.values())}|")
        report.append("")
    save_csv(
        MANIFESTS / "excluded.csv",
        excluded,
        [
            "dataset",
            "sheet_row",
            "sample_id",
            "subject_id",
            "clip_id",
            "onset",
            "apex",
            "offset",
            "status",
            "reason",
        ],
    )
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_audit.md").write_text("\n".join(report), encoding="utf8")


def make_splits(rows, groups):
    subjects = {r["subject_id"] for r in rows}
    planned = [s for g in groups for s in g]
    if len(planned) != len(set(planned)) or set(planned) != subjects:
        raise ValueError("Validation groups do not partition the available subjects")
    result = {}
    for i, group in enumerate(groups):
        val = set(groups[(i + 1) % len(groups)])
        for subject in group:
            split = {
                "train": sorted(subjects - val - {subject}),
                "val": sorted(val),
                "test": [subject],
            }
            if sum(map(len, split.values())) != len(subjects):
                raise ValueError(f"Subject overlap in {subject}")
            for name in ["train", "val"]:
                if {int(r["label"]) for r in rows if r["subject_id"] in split[name]} != {0, 1, 2}:
                    raise ValueError(f"Missing class for {name} in fold {subject}")
            counts = {
                name: sum(r["subject_id"] in ids for r in rows) for name, ids in split.items()
            }
            result[subject] = {**split, "counts": counts}
    return dict(sorted(result.items()))


def split():
    path = MANIFESTS / "casme2.csv"
    folds = make_splits(read_csv(path), CONFIG["validation_groups"])
    save_json(SPLITS, {"manifest_sha256": digest(path), "folds": folds})
    print("LOSO:", len(folds), "folds; sub01:", folds["sub01"]["counts"])
