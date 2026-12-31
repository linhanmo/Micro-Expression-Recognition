"""Epoch-boundary snapshots. Both the best and the latest states travel together."""

import copy
import pickle
import zipfile

import torch

from .common import atomic_path, stable_id


def save_state(path, state):
    with atomic_path(path) as tmp, tmp.open("wb") as f:
        torch.save(state, f)


def resume_state(path, info):
    if not path.is_file():
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (
        EOFError,
        RuntimeError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
        ValueError,
        IndexError,
    ) as exc:
        print(f"Unreadable snapshot {path}: {exc}. Restarting this candidate.", flush=True)
        return None
    if not isinstance(data, dict) or data.get("identity") != stable_id(info):
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    return data


def snapshot(path, info, net, optimizer, order, augment, best, history, stale, seconds):
    state = {
        "identity": stable_id(info),
        "model": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best": best,
        "history": history,
        "stale": stale,
        "seconds": seconds,
        "order": order.get_state(),
        "augment": augment.get_state(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if info["device"] == "cuda" else None,
    }
    save_state(path, state)


def restore(state, net, optimizer, order, augment):
    net.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    order.set_state(state["order"])
    augment.set_state(state["augment"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])


def best_state(model, scores, epoch, uf1, uar):
    # Copy before the next optimizer step mutates the model buffers.
    return {
        "model": copy.deepcopy(model.state_dict()),
        "reference": scores.clone(),
        "epoch": epoch,
        "uf1": uf1,
        "uar": uar,
    }
