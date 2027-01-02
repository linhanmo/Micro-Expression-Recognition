import argparse
import csv
import http.cookiejar
import json
import secrets
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check(port, output):
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
    )

    def request(path, data=None, method=None):
        headers = {"X-MER": "1"}
        params = data
        if isinstance(data, list):
            boundary = secrets.token_hex(12)
            headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
            data = (
                b"".join(
                    (
                        f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{f.name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
                        + f.read_bytes()
                        + b"\r\n"
                    )
                    for f in data
                )
                + f"--{boundary}--\r\n".encode()
            )
        elif data is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(data).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/{path}", data=data, headers=headers, method=method
        )
        try:
            with opener.open(req, timeout=60) as response:
                if response.headers.get_content_type() == "application/x-ndjson":
                    shown = []
                    for line in response:
                        packet = json.loads(line)
                        if packet["type"] == "error":
                            raise RuntimeError(packet["message"])
                        if packet["type"] == "frame":
                            shown.append(packet["data"]["frame"])
                            if packet["data"]["status"] == "ok":
                                assert len(packet["images"]["paths"]) == (
                                    4 if params["model"] == "E3" else 0
                                )
                        elif packet["type"] == "complete":
                            result = packet["result"]
                            assert shown == [r["frame"] for r in result["frames"]]
                            return result
                    raise RuntimeError("Incomplete stream")
                return json.load(response) if response.status != 204 else None
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc

    examples = yaml.safe_load((ROOT / "configs/p6.yaml").read_text(encoding="utf-8-sig"))[
        "examples"
    ]
    sources = {
        r["sample_id"]: r
        for file in ("casme2", "partb_inputs")
        for r in rows("artifacts/manifests/" + file + ".csv")
    }
    reference = {
        (r["sample_id"], r["experiment"], int(r["seed"])): r
        for table in ("loso", "partb")
        for r in rows(f"reports/{table}_predictions.csv")
    }
    summary = []
    labels = ["positive", "negative", "surprise"]
    seeds = request("config")["seeds"]
    for ex in examples:
        sid = ex["id"]
        src = sources[sid]
        uploaded = request("upload", sorted((ROOT / src["onset_path"]).parent.glob("img*.jpg")))
        url = "clips/" + uploaded["id"]
        try:
            ev = uploaded["events"][0]
            assert ev["matched"] and ev["subject"] == src["subject_id"] and "apex" not in ev
            assert [ev["onset"], ev["offset"]] == [int(src["onset"]), int(src["offset"])]
            for model in ("E0", "E3"):
                for seed in seeds:
                    result = request(
                        url + "/scan",
                        {
                            "model": model,
                            "seed": seed,
                            "onset": ev["onset"],
                            "offset": ev["offset"],
                        },
                    )
                    ref = reference[sid, model, seed]
                    assert (
                        result["checkpoint_sha256"] == ref["checkpoint_sha256"]
                        and result["matched_event"] == sid
                    )
                    frames = {r["frame"]: r for r in result["frames"]}
                    assert list(frames) == list(range(ev["onset"], ev["offset"] + 1))
                    assert result["apex"] in frames and result["apex"] > ev["onset"]
                    chosen = frames[result["apex"]]
                    assert all(
                        result[k] == chosen[k]
                        for k in ("prediction", "probabilities", "region_weights")
                    )
                    assert chosen["smoothed"] == max(
                        r["smoothed"] for r in frames.values() if r["status"] == "ok"
                    )
                    annotated = int(src["apex"])
                    rec = frames[annotated]
                    dp = max(
                        abs(rec["probabilities"][name] - float(ref["p_" + name])) for name in labels
                    )
                    dw = max(
                        (
                            abs(v - float(ref["weight_" + k]))
                            for k, v in (rec["region_weights"] or {}).items()
                        ),
                        default=0.0,
                    )
                    match = (
                        rec["prediction"] == labels[int(ref["prediction"])] and max(dp, dw) < 1e-5
                    )
                    summary.append(
                        {
                            "sample_id": sid,
                            "model": model,
                            "seed": seed,
                            "onset": result["onset"],
                            "offset": result["offset"],
                            "estimated_apex": result["apex"],
                            "clip_prediction": result["prediction"],
                            "frames": len(frames),
                            "valid_pairs": result["valid_frames"],
                            "annotated_apex": annotated,
                            "prediction_at_annotation": rec["prediction"],
                            "max_probability_error": dp,
                            "max_weight_error": dw,
                            "match": match,
                        }
                    )
        finally:
            request(url, method="DELETE")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(
        f"{sum(s['match'] for s in summary)} / {len(summary)} match at the annotated frame. Maximum errors:",
        max(s["max_probability_error"] for s in summary),
        max(s["max_weight_error"] for s in summary),
    )
    if not all(s["match"] for s in summary):
        raise ValueError("Mismatch: " + str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scan full sequences; compare the annotated frame only after the Web decision is sealed."
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/web/verification.csv")
    args = parser.parse_args()
    check(args.port, args.output)
