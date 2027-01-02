"""Matched CPU measurement of frozen E0 and E3, isolated processes, batch size 1."""

from __future__ import annotations

import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from .common import (
    MANIFESTS,
    REPORTS,
    ROOT,
    atomic_path,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
    stable_id,
)
from .motion import SETTINGS
from .regions import forward_scores
from .runtime import (
    LABELS,
    P6,
    REGIONS,
    STAGES,
    Engine,
    clip_from_row,
    load_predictor,
    set_threads,
)

RUN = ROOT / "runs/benchmark"
OUT = REPORTS / "benchmark"
CFG = P6["benchmark"]


def cpu_name():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def peak_bytes():
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return int(info.peak_wset)
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )


def model_cost(model, export=None):
    """Count executed conv/linear layers once per call, including tied recurrent calls."""
    net = model.model
    components = {
        "conv": 0,
        "linear": 0,
        "class_attention": 0,
        "region_pool": 0,
        "region_scoring": 0,
        "region_fusion": 0,
    }

    def count(module, inputs, output):
        if isinstance(module, torch.nn.Conv2d):
            components["conv"] += output.numel() * module.weight[0].numel()
        elif isinstance(module, torch.nn.Linear):
            components["linear"] += output.numel() * module.in_features

    hooks = [
        m.register_forward_hook(count)
        for m in net.modules()
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))
    ]
    try:
        with torch.inference_mode():
            detail = forward_scores(net, torch.ones(1, 3, 60, 60))
    finally:
        for h in hooks:
            h.remove()
    # Same classifier weights are also dotted with shallow features for each CAM.
    components["class_attention"] = getattr(net, "backbone", net).classifier.weight.numel()
    if detail.weights is not None:
        components["region_pool"] = net.masks.numel() * net.heads[0].in_features
        components["region_scoring"] = (
            net.scorer.numel() * len(net.heads) if net.scorer is not None else 0
        )
        components["region_fusion"] = detail.local_logits.numel()
    import io

    state = net.state_dict()
    data = io.BytesIO()
    torch.save(state, data)
    if export is not None:
        with atomic_path(export) as tmp:
            tmp.write_bytes(data.getvalue())
    return {
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "weights_bytes": data.tell(),
        "tensor_bytes": sum(v.numel() * v.element_size() for v in state.values()),
        "macs": sum(components.values()),
        "mac_components": components,
        "checkpoint_sha256": model.checksum,
    }


def collect_trial(engine, model, clip, it, position):
    outcome = engine.run(clip, model)
    sample = {
        "model": model.name,
        "seed": model.seed,
        "sample_id": clip.sample_id,
        "round": it,
        "position": position,
        "prediction": outcome.prediction,
        **{"p_" + k: v for k, v in zip(LABELS, outcome.probabilities, strict=True)},
        **{"weight_" + k: v for k, v in zip(REGIONS, outcome.weights or [""] * 4, strict=True)},
        **{k + "_ms": v for k, v in outcome.times.items()},
    }
    calls = []
    with torch.inference_mode():
        for _ in range(CFG["network_calls_per_clip"]):
            start = time.perf_counter_ns()
            logits = model.model(outcome.inputs)
            calls.append((time.perf_counter_ns() - start) / 1e6)
        if logits.argmax(1).item() != outcome.prediction:
            raise ValueError("Network-only class differs from pipeline")
    return sample, calls


def worker(channel, name, clips, export):
    engine = None
    try:
        process = psutil.Process()
        core = CFG["logical_cpu"]
        if core is not None:
            if core not in process.cpu_affinity():
                raise ValueError("Choose an available logical_cpu in configs/p6.yaml")
            process.cpu_affinity([core])
        set_threads()
        model = load_predictor(name, CFG["seed"])
        engine = Engine()
        spec = model_cost(model, export)
        spec["weights_sha256"] = digest(export)
        for i in range(CFG["warmup_clips"]):
            collect_trial(engine, model, clips[i % len(clips)], -1, i)
        channel.send(
            (
                "ready",
                {
                    **spec,
                    "pid": process.pid,
                    "affinity": process.cpu_affinity(),
                    "torch_threads": torch.get_num_threads(),
                    "interop_threads": torch.get_num_interop_threads(),
                    "opencv_threads": cv2.getNumThreads(),
                    "warm_rss_bytes": process.memory_info().rss,
                },
            )
        )
        while True:
            job = channel.recv()
            if job is None:
                channel.send(("done", peak_bytes()))
                return
            iteration, position, clip_index = job
            channel.send(
                ("trial", collect_trial(engine, model, clips[clip_index], iteration, position))
            )
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, cv2.error, AssertionError):
        channel.send(("error", traceback.format_exc()))
    finally:
        if engine is not None:
            engine.close()
        channel.close()


def receive(channel, stage):
    if not channel.poll(120):
        raise TimeoutError(f"Benchmark worker did not return {stage}")
    status, data = channel.recv()
    if status != stage:
        raise RuntimeError(f"Benchmark worker {status}: {data}")
    return data


def measured(models, clips, dest):
    """Interleave model order per pair. Only one child is executing a trial at a time."""
    ctx = mp.get_context("spawn")
    workers = {}
    stats = {}
    rows = []
    durations = []
    rng = np.random.default_rng(CFG["order_seed"])
    try:
        for model in models:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, model, clips, dest / f"{model}.pt"))
            proc.start()
            child.close()
            workers[model] = (parent, proc)
            stats[model] = receive(parent, "ready")
            print(
                f"{model}: warm-up complete, {stats[model]['parameters']} parameters, {stats[model]['macs']:,} MACs",
                flush=True,
            )
        for it in range(1, CFG["rounds"] + 1):
            if it % 2:
                order = rng.permutation(len(clips)).tolist()
            for position, index in enumerate(order, 1):
                for name in models if (it + position) % 2 == 0 else models[::-1]:
                    pipe = workers[name][0]
                    pipe.send((it, position, index))
                    sample, calls = receive(pipe, "trial")
                    rows.append(sample)
                    for i, t in enumerate(calls, 1):
                        durations.append(
                            {
                                "model": name,
                                "round": it,
                                "sample_id": sample["sample_id"],
                                "call": i,
                                "network_ms": t,
                            }
                        )
            print(f"Round {it}/{CFG['rounds']}: {len(clips)} matched clips", flush=True)
        for name, (pipe, proc) in workers.items():
            pipe.send(None)
            stats[name]["peak_rss_bytes"] = receive(pipe, "done")
            proc.join(20)
            if proc.exitcode != 0:
                raise RuntimeError(f"{name}: worker failed to exit normally")
    finally:
        for pipe, proc in workers.values():
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
            pipe.close()
    return rows, durations, stats


def check_trials(rows, durations, stats, clips):
    from collections import Counter

    manifest = REPORTS / "partb_predictions.csv"
    if digest(manifest) != read_json(REPORTS / "partb_receipt.json")["files"][manifest.name]:
        raise ValueError("Part B offline predictions changed")
    reference = {
        (r["experiment"], r["sample_id"]): r
        for r in read_csv(manifest)
        if int(r["seed"]) == CFG["seed"]
    }
    required = {
        (m, i, c.sample_id) for m in stats for i in range(1, CFG["rounds"] + 1) for c in clips
    }
    got = [(r["model"], int(r["round"]), r["sample_id"]) for r in rows]
    if set(got) != required or len(got) != len(required):
        raise ValueError("Unexpected repeated or missing clips")
    counts = Counter((r["model"], int(r["round"]), r["sample_id"]) for r in durations)
    if set(counts) != required or set(counts.values()) != {CFG["network_calls_per_clip"]}:
        raise ValueError("Wrong network-only sample count")
    max_error = 0.0
    for r in rows:
        ref = reference[r["model"], r["sample_id"]]
        if stats[r["model"]]["checkpoint_sha256"] != ref["checkpoint_sha256"] or int(
            ref["prediction"]
        ) != int(r["prediction"]):
            raise ValueError("Reference prediction or checkpoint mismatch: " + r["sample_id"])
        for key in ["p_" + k for k in LABELS] + (
            ["weight_" + k for k in REGIONS] if r["model"] == "E3" else []
        ):
            delta = abs(float(r[key]) - float(ref[key]))
            max_error = max(max_error, delta)
            if not np.isfinite(delta) or delta > 1e-5:
                raise ValueError(f"Runtime disagreement on {r['sample_id']} {key}: {delta}")
        stages = [float(r[k + "_ms"]) for k in STAGES]
        if min(stages) < 0 or not np.isclose(sum(stages), float(r["total_ms"]), atol=1e-7):
            raise ValueError("Invalid stage times")
    if not all(0 < float(r["network_ms"]) < float("inf") for r in durations):
        raise ValueError("Invalid forward timing")
    return max_error


def run_benchmark(models):
    from .loso import writer
    from .transfer import frozen_models

    if set(models) != {"E0", "E3"} or len(models) != 2:
        raise ValueError("Use --models E0 E3 for the paired comparison")
    if (
        CFG["batch"] != 1
        or CFG["precision"] != "float32"
        or CFG["dataset"] != "partb"
        or CFG["rounds"] < 2
        or CFG["rounds"] % 2
    ):
        raise ValueError("P6 requires Part B, batch 1, float32 and an even number of rounds")
    if CFG["network_calls_per_clip"] < 1 or CFG["warmup_clips"] < 1:
        raise ValueError("Invalid warm-up or call count")
    ref, _ = frozen_models()
    inputs = MANIFESTS / "partb_inputs.csv"
    if (
        digest(inputs)
        != read_json(ROOT / "artifacts/motion/partb/provenance.json")["inputs_sha256"]
    ):
        raise ValueError("Use the same input list as P5")
    clips = [clip_from_row(r) for r in read_csv(inputs)]
    if not clips:
        raise ValueError("No input clips found")
    for clip in clips:
        clip.check()
        if not all(p.is_file() for p in clip.indexed_paths):
            raise FileNotFoundError(clip.path)
    for name in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    start = datetime.now(UTC)
    run_id = start.strftime("%Y%m%dT%H%M%S%fZ")
    dest = RUN / run_id
    with writer(RUN):
        print(
            f"{cpu_name()}, pinned CPU {CFG['logical_cpu']}, FP32, batch=1, {len(clips)} Part B clips, seed={CFG['seed']}",
            flush=True,
        )
        rows, durations, stats = measured(models, clips, dest)
        error = check_trials(rows, durations, stats, clips)
        info = {
            "id": run_id,
            "utc_start": start.isoformat(),
            "utc_finish": datetime.now(UTC).isoformat(),
            "parameters": CFG,
            "models": stats,
            "max_error": error,
            "samples": len(clips),
            "input": "CAS(ME)^2 Part B selectedpic, 640 x 480 JPEG pair, supplied image paths, fresh decode",
            "cpu": cpu_name(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "versions": {
                k: version(k)
                for k in (
                    "torch",
                    "mediapipe",
                    "numpy",
                    "opencv-contrib-python",
                    "pillow",
                    "psutil",
                )
            },
            "manifest_sha256": digest(inputs),
            "refit_id": stable_id(ref),
            "p4_id": ref["source_protocol"],
            "source_sha256": {
                p: digest(Path(__file__).with_name(p)) for p in ["runtime.py", "benchmark.py"]
            },
            "affinity": CFG["logical_cpu"],
            "landmarker_bytes": (ROOT / SETTINGS["model"]).stat().st_size,
        }
        save_csv(dest / "pipeline.csv", rows)
        save_csv(dest / "network.csv", durations)
        save_json(dest / "environment.json", info)
        save_json(
            RUN / "latest.json",
            {
                "id": run_id,
                "files": {
                    name: digest(dest / name)
                    for name in [
                        "environment.json",
                        "pipeline.csv",
                        "network.csv",
                        "E0.pt",
                        "E3.pt",
                    ]
                },
            },
        )
    print("Saved", dest, "; max score/weight error:", error, flush=True)
    print("Run: python -B -m src.mer report")
