"""Load E0 from the pinned author checkout; keep its parameter names and topology."""

import hashlib
import importlib.util
import subprocess
from functools import lru_cache

import torch
from torch import nn

from .common import CONFIG, REPORTS, ROOT, save_json

BASE = CONFIG["baseline"]
REPO = ROOT / BASE["repo"]
SOURCE = REPO / "MeNets.py"


def provenance():
    if not SOURCE.is_file() or not (REPO / ".git").exists():
        raise FileNotFoundError(f"Clone the RCN-A repository into {REPO} first.")
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    sha = hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if revision != BASE["revision"] or sha != BASE["menets_sha256_lf"]:
        raise RuntimeError(
            "Unexpected upstream revision or modified MeNets.py; check configs/project.yaml."
        )
    return {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "commit": revision,
        "sha256_lf": sha,
        "args": BASE["args"],
    }


@lru_cache(maxsize=1)
def upstream():
    provenance()
    spec = importlib.util.spec_from_file_location("upstream_menets", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SafeAttention(nn.Module):
    """RCN-A v3 CAM normalization; a constant map receives zero, not 0/0."""

    def forward(self, features, weights, classes):
        maps = []
        for row in weights[:classes]:
            m = (row.view_as(features[0]) * features).mean(1, keepdim=True)
            m = m - m.min(3, keepdim=True).values.min(2, keepdim=True).values
            peak = m.max(3, keepdim=True).values.max(2, keepdim=True).values
            maps.append(m / torch.where(peak == 0, 1.0, peak))
        return torch.cat(maps, dim=1).mean(1, keepdim=True)


def build_e0():
    net = upstream().RCN_A(**BASE["args"])
    net.attenmap = SafeAttention()
    return net


def verify_build():
    result = {**provenance(), "torch": str(torch.__version__), "devices": {}}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        torch.manual_seed(42)
        raw = upstream().RCN_A(**BASE["args"]).to(device).eval()
        model = build_e0().to(device).eval()
        model.load_state_dict(raw.state_dict())
        features = []
        hook = model.rcls.register_forward_hook(
            lambda _, _args, x, shapes=features: shapes.append(list(x.shape))
        )
        x = torch.randn(3, 3, 60, 60, device=device)
        expected, actual = raw(x), model(x)
        hook.remove()
        torch.testing.assert_close(expected, actual, rtol=1e-6, atol=1e-7)
        expected.sum().backward()
        actual.sum().backward()
        for p, q in zip(raw.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)
        flat = torch.zeros((1, 16, 5, 5), device=device, requires_grad=True)
        a = model.attenmap(flat, model.classifier.weight, 3)
        a.sum().backward()
        if not torch.isfinite(flat.grad).all() or not (a == 0).all():
            raise RuntimeError("Constant CAM safeguard failed")
        if features != [[3, 16, 14, 14]] or actual.shape != (3, 3):
            raise RuntimeError("Unexpected RCN-A tensor shape")
        result["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        result["devices"][device] = {
            "name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "shared": features[0],
            "output": list(actual.shape),
            "max_logit_error": float((expected - actual).detach().abs().max()),
            "parameter_gradients_match": True,
            "constant_cam_finite": True,
        }
    save_json(REPORTS / "baseline_build.json", result)
    print(result)
