"""Four-region fusion on the shared RCN-A v3 feature grid (design §7.2–7.3)."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .baseline import build_e0
from .common import CONFIG

REGIONS = ("left_eye", "right_eye", "nose", "mouth")  # Subject's perspective.
EXPERIMENTS = ("E0", "E1", "E2", "E3")


def geometry():
    """Return input-pixel centres and ellipse radii; do not fit to the data."""
    ellipses = []
    for name in REGIONS:
        spec = CONFIG["regions"][name]
        x0, x1 = spec["x"]
        y0, y1 = spec["y"]
        px, py = spec["pad"]
        ellipses.append(((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + px, (y1 - y0) / 2 + py))
    return ellipses


def grid_centers():
    # Pixel centres 0..59. Valid conv5 adds 2, pool2 adds .5, then pool2 adds 1.
    # Recurrent convolutions have stride 1 and symmetric padding, hence no shift.
    if CONFIG["motion"]["size"] != 60:
        raise ValueError("These masks require the RCN-A v3 60x60 coordinate system")
    return 3.5 + 4 * torch.arange(14, dtype=torch.float32)


def region_masks():
    axis = grid_centers()
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    ellipses = torch.tensor(geometry(), dtype=torch.float32)
    if not torch.isfinite(ellipses).all() or (ellipses[:, 2:] <= 0).any():
        raise ValueError("Invalid ellipse parameters")
    cx, cy, rx, ry = ellipses[:, :, None, None].unbind(1)
    d2 = ((x - cx) / rx).square() + ((y - cy) / ry).square()
    masks = (1 - d2).clamp_min(0)
    mass = masks.sum((1, 2), keepdim=True)
    if (mass == 0).any():
        raise ValueError("A region has no support on the shared 14x14 grid")
    return masks / mass


class Scores(NamedTuple):
    logits: torch.Tensor
    global_logits: torch.Tensor
    local_logits: torch.Tensor | None = None  # B x 4 x 3
    weights: torch.Tensor | None = None  # B x 4
    scores: torch.Tensor | None = None  # unnormalised region scores, E2/E3 only


class RegionFusion(nn.Module):
    """One backbone pass. E2 and E3 are identical at inference time."""

    def __init__(self, backbone, adaptive):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("masks", region_masks())
        channels = CONFIG["baseline"]["args"]["featuremaps"]
        self.heads = nn.ModuleList(nn.Linear(channels, backbone.classes) for _ in REGIONS)
        for head in self.heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
        # A zero vector starts E2/E3 at E1's 1/4 weighting without tying the heads.
        self.scorer = nn.Parameter(torch.zeros(channels)) if adaptive else None

    def pool(self, features):
        # [B,16,196] @ [196,4] -> [B,4,16].
        return (features.flatten(2) @ self.masks.flatten(1).T).transpose(1, 2)

    def forward(self, x, *, details=False):
        b = self.backbone
        shallow = b.conv1(x)
        attention = b.attenmap(b.downsampling(shallow), b.classifier.weight, b.classes)
        features = b.rcls(shallow)
        global_logits = b.classifier((b.avgpool(features) * attention).flatten(1))
        h = self.pool(features)
        local = torch.stack([head(h[:, i]) for i, head in enumerate(self.heads)], dim=1)
        if self.scorer is None:
            t = None
            weights = h.new_full(h.shape[:2], 1 / len(REGIONS))
        else:
            t = h @ self.scorer
            weights = t.softmax(1)
        logits = global_logits + (weights.unsqueeze(-1) * local).sum(1)
        return Scores(logits, global_logits, local, weights, t) if details else logits


def build_model(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    backbone = build_e0()
    if experiment == "E0":
        return backbone
    # Leave the CPU dropout stream at exactly the E0 position after extra initialisation.
    with torch.random.fork_rng(devices=[]):
        return RegionFusion(backbone, adaptive=experiment in ("E2", "E3"))


def forward_scores(model, x):
    if isinstance(model, RegionFusion):
        return model(x, details=True)
    logits = model(x)
    return Scores(logits, logits)


def au_loss(scores, targets):
    """All-zero rows represent no mapped AU. An empty batch contributes zero gradient."""
    valid = targets.sum(1) > 0
    terms = -(targets * F.log_softmax(scores, dim=1)).sum(1)
    return terms.sum() / valid.sum().clamp_min(1)
