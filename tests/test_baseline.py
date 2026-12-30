import numpy as np
import torch

from src.mer.baseline import build_e0
from src.mer.motion import make_flow, motion_channels, similarity
from src.mer.train import horizontal_flip, load_fold, statistics


def test_alignment_fit_without_reflection():
    src = np.array([[2, 4], [6, 8], [7, 9], [1, 2]])
    target = src @ np.array([[2, 1], [-1, 2]]) + [5, -8]
    warp = similarity(src, target)
    np.testing.assert_allclose(src @ warp[:, :2].T + warp[:, 2], target, atol=1e-10)
    assert np.linalg.det(warp[:, :2]) > 0


def test_motion_and_flip():
    y, x = np.mgrid[0:60, 0:60].astype(np.float32)
    channels = motion_channels(np.stack([3 * y, 2 * x], axis=-1))
    np.testing.assert_allclose(channels[2], 5 / np.sqrt(2))
    batch = torch.from_numpy(channels).unsqueeze(0)
    flipped = horizontal_flip(batch)
    torch.testing.assert_close(flipped[:, 0], -batch[:, 0].flip(-1))
    torch.testing.assert_close(flipped[:, 1:], batch[:, 1:].flip(-1))
    torch.testing.assert_close(horizontal_flip(flipped), batch)
    assert not motion_channels(np.ones((60, 60, 2), dtype=np.float32))[2].any()


def test_tvl1_frame_order():
    img = np.random.default_rng(42).integers(0, 256, (60, 60), dtype=np.uint8)
    engine = make_flow()
    assert np.abs(engine.calc(img, img, None)).max() < 1e-4
    flow = engine.calc(img, np.roll(img, 1, axis=1), None)
    assert np.median(flow[6:-6, 6:-6, 0]) > 0.5


def test_source_inputs_and_model():
    (train, _, train_ids), (val, _, val_ids), _ = load_fold("sub01")
    assert len(train) == 84 and len(val) == 31
    assert all(not name.startswith("casme2/sub01/") for name in train_ids + val_ids)
    mean, std = statistics(train)
    model = build_e0().eval()
    with torch.no_grad():
        logits = model((val[:3] - mean) / std)
    assert logits.shape == (3, 3) and torch.isfinite(logits).all()
    assert sum(v.numel() for v in model.parameters()) == 5107
