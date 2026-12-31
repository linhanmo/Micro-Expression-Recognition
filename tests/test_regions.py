"""Mechanism and protocol invariants for the shared RCN-A region branch."""

import torch
from torch.nn import functional as F

from src.mer.regions import (
    EXPERIMENTS,
    Scores,
    au_loss,
    build_model,
    forward_scores,
    grid_centers,
    region_masks,
)
from src.mer.train import (
    augment_batch,
    batch_loss,
    load_fold,
    select_best,
    training_targets,
)


def test_projection_and_pooled_support():
    grid = grid_centers()
    assert grid[[0, -1]].tolist() == [3.5, 55.5]
    masks = region_masks()
    assert masks.shape == (4, 14, 14) and torch.all(masks >= 0)
    torch.testing.assert_close(masks.sum((1, 2)), torch.ones(4))
    torch.testing.assert_close(masks.flip(-1), masks[[1, 0, 2, 3]])
    assert (masks[0, :, grid <= 29.5] == 0).all()  # left brow appears at image right
    # Both corners, lower lip and upper chin have nonzero support.
    for x, y in [(18, 47), (41, 47), (29, 51), (30, 55)]:
        assert masks[3, (grid - y).abs().argmin(), (grid - x).abs().argmin()] > 0
    net = build_model("E1")
    constant = torch.randn(2, 16, 1, 1).expand(2, 16, 14, 14)
    torch.testing.assert_close(
        net.pool(constant), constant[:, :, 0, 0].unsqueeze(1).expand(-1, 4, -1)
    )
    spike = torch.zeros_like(constant.contiguous())
    spike[:, :, 4, 10] = 1
    assert (net.pool(spike)[:, 0] > 0).all() and (net.pool(spike)[:, 1:] == 0).all()


def test_same_backbone_and_zero_local_recovery():
    inputs = torch.randn(3, 3, 60, 60)
    nets = []
    for exp in EXPERIMENTS:
        torch.manual_seed(42)
        nets.append(build_model(exp).eval())
    assert [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in nets] == [
        5107,
        5311,
        5327,
        5327,
    ]
    with torch.no_grad():
        baseline = nets[0](inputs)
        for model in nets[1:]:
            for p in model.heads.parameters():
                p.zero_()
            result = forward_scores(model, inputs)
            torch.testing.assert_close(result.logits, baseline, atol=0, rtol=0)
            torch.testing.assert_close(result.global_logits, baseline, atol=0, rtol=0)


def test_weighted_logits_and_identical_e2_e3_inference():
    model = build_model("E2").eval()
    copy = build_model("E3").eval()
    x = torch.randn(4, 3, 60, 60)
    with torch.no_grad():
        model.scorer.normal_(std=0.6)
        copy.load_state_dict(model.state_dict(), strict=True)
        out = forward_scores(model, x)
        torch.testing.assert_close(out.logits, copy(x), rtol=0, atol=0)
        torch.testing.assert_close(out.weights.sum(1), torch.ones(len(x)))
        assert out.weights[:, 0].std() > 0
        torch.testing.assert_close(
            out.logits,
            out.global_logits + torch.einsum("br,brk->bk", out.weights, out.local_logits),
        )
        equal = forward_scores(build_model("E1").eval(), x)
        assert (equal.weights == 0.25).all()


def test_mixed_and_empty_au_batch_gradients():
    t = torch.zeros((3, 4), requires_grad=True)
    q = torch.tensor([[0.5, 0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    aux = au_loss(t, q)
    aux.backward()
    torch.testing.assert_close(t.grad[0], torch.tensor([-0.25, 0.25, 0.25, -0.25]) / 2)
    torch.testing.assert_close(t.grad[2], torch.tensor([0.25, 0.25, -0.75, 0.25]) / 2)
    assert t.grad[1].count_nonzero() == 0
    # Unmapped samples remain in the classification denominator.
    logits = torch.randn(3, 3, requires_grad=True)
    labels = torch.tensor([1, 2, 0])
    out = Scores(logits, logits, scores=t)
    for targets in (q, torch.zeros_like(q)):
        total, region = batch_loss(out, labels, targets, 0.3)
        torch.testing.assert_close(total, F.cross_entropy(logits, labels) + 0.3 * region)
        assert torch.autograd.grad(total, logits)[0][1].abs().sum() > 0
    assert region.item() == 0 and torch.autograd.grad(total, t)[0].count_nonzero() == 0


def test_flip_pairs_motion_and_anatomy():
    x = torch.randn(3, 3, 60, 60)
    flag = torch.tensor([True, False, True])
    q = torch.tensor([[0.5, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    xx, qq = augment_batch(x, flag, q)
    torch.testing.assert_close(qq[0], torch.tensor([0.0, 0.5, 0.0, 0.5]))
    torch.testing.assert_close(qq[1:], q[1:])
    torch.testing.assert_close(xx[flag, 0], -x[flag, 0].flip(-1))
    torch.testing.assert_close(xx[1], x[1])
    torch.testing.assert_close(augment_batch(xx, flag, qq), (x, q))


def test_training_only_au_targets():
    (_, _, ids), _, _ = load_fold("sub01")
    targets, coverage = training_targets(list(reversed(ids)))
    assert targets.shape == (84, 4) and (targets.sum(1) > 0).sum() == 82
    assert coverage["by_class"]["negative"] == {"mapped": 39, "total": 41}
    assert targets[ids[::-1].index("casme2/sub25/EP10_10")].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert targets[ids[::-1].index("casme2/sub06/EP16_05")].sum() == 0


def test_selection_is_validation_only_and_breaks_ties():
    def row(f1, recall, epoch, weight):
        return {"val_uf1": f1, "val_uar": recall, "best_epoch": epoch, "lambda_au": weight}

    candidates = [
        row(0.5, 0.9, 1, 0.1),
        row(0.6, 0.6, 2, 0.1),
        row(0.6, 0.7, 4, 0.1),
        row(0.6, 0.7, 3, 1.0),
        row(0.6, 0.7, 3, 0.3),
    ]
    assert select_best(candidates) == candidates[-1]
