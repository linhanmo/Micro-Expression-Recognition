"""Contracts for onset-to-offset streaming, without annotated apex or emotion labels."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.mer import sequence
from src.mer.web import close_app, create_app


def test_local_selection_rejects_background_and_an_isolated_spike():
    strain = np.zeros((60, 60), np.float32)
    strain[:3, :] = 100
    strain[17, 18] = 100
    assert sequence.local_strength(strain) == 0
    strain[16:24, 13:22] = 0.5
    assert sequence.local_strength(strain) == pytest.approx(0.5)
    rows = [
        {
            "frame": i,
            "strength": v,
            "status": "ok",
            "prediction": "negative" if i == 1 else "positive",
        }
        for i, v in enumerate((0, 1, 0, 0, 0.8, 0.8, 0.8, 0))
    ]
    assert sequence.estimate_peak(rows, 30)["frame"] == 5
    assert (
        sequence.estimate_peak(
            [{"status": "untracked", "strength": None}, {"status": "unchanged", "strength": 0}], 30
        )
        is None
    )


def image_file(number, value):
    f = io.BytesIO()
    Image.new("RGB", (110, 90), (value, 0, 0)).save(f, "PNG")
    f.seek(0)
    return f, f"img{number}.png"


@pytest.fixture
def web_client(tmp_path, monkeypatch):
    app = create_app(base=tmp_path)
    engine = app.extensions["engine"]
    model = SimpleNamespace(name="E3", fold="", seed=2026, checksum="test")
    engine.engine = SimpleNamespace(
        engine=SimpleNamespace(landmarker=SimpleNamespace(detector=None), flow=None),
        predictor=lambda *_: model,
        close=lambda: None,
    )

    def register(rgb, _detector):
        if rgb[0, 0, 0] == 80:
            raise ValueError("bad tracking")
        return sequence.Registered(rgb, rgb[:, :, 0], np.eye(2, 3))

    def classify(reference, current, *_args):
        value = float(current.face[0, 0]) / 255
        assert reference.face[0, 0] == 15
        return {
            "status": "ok",
            "strength": value,
            "probabilities": {"positive": 1 - value, "negative": value},
            "prediction": "positive" if value < 0.5 else "negative",
            "region_weights": None,
        }, np.zeros((60, 60), np.float32)

    monkeypatch.setattr(sequence, "register", register)
    monkeypatch.setattr(sequence, "classify", classify)
    client = app.test_client()
    client.environ_base["HTTP_X_MER"] = "1"
    try:
        yield client
    finally:
        close_app(app)


def test_sparse_range_streams_each_selected_frame_and_skips_tracking_gaps(web_client):
    frames = [(3, 88), (7, 15), (11, 80), (13, 225), (16, 40), (20, 253)]
    meta = web_client.post(
        "/api/upload", data={"files": [image_file(n, v) for n, v in frames]}
    ).json
    assert (meta["events"][0]["onset"], meta["events"][0]["offset"]) == (3, 20)
    assert "apex" not in meta["events"][0]
    url = "/api/clips/" + meta["id"] + "/scan"
    for invalid in (
        {"onset": 7, "apex": 13},
        {"onset": 7, "offset": 15},
        {"onset": 16, "offset": 7},
    ):
        assert web_client.post(url, json=invalid).status_code == 400
    with web_client.post(url, json={"onset": 7, "offset": 16}, buffered=False) as response:
        packets = [json.loads(line) for line in response.response]
    assert [p["index"] for p in packets[:-1]] == [1, 2, 3, 4]
    assert [p["data"]["status"] for p in packets[:-1]] == ["reference", "untracked", "ok", "ok"]
    assert all("raw" in p["images"] for p in packets[:-1])
    result = packets[-1]["result"]
    assert result["apex"] == 13 and result["prediction"] == "negative"
    assert result["frames"][-1]["prediction"] == "positive"
    assert result["valid_frames"] == 2


def test_repeated_frames_do_not_invent_a_class(web_client):
    meta = web_client.post(
        "/api/upload", data={"files": [image_file(n, 15) for n in [0, 1, 2]]}
    ).json
    data = web_client.post(
        "/api/clips/" + meta["id"] + "/scan", json={"onset": 0, "offset": 2}
    ).data
    result = json.loads(data.splitlines()[-1])["result"]
    assert result["prediction"] is result["apex"] is result["probabilities"] is None
    assert result["valid_frames"] == 0
