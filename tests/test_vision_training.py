import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_kart_wii.training.vision import collect_run, preprocess, load_model, predict_action
from ai_kart_wii.training.train_imitation import train


def make_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    video = run / "video.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert out.isOpened()
    for i in range(50):
        out.write(np.full((48, 64, 3), (i * 6) % 256, dtype=np.uint8))
    out.release()
    (run / "meta.json").write_text(json.dumps({"source": "dtm", "video_path": str(video)}))
    with (run / "samples.jsonl").open("w") as f:
        for i in range(0, 50, 2):
            f.write(json.dumps({"i": i, "has_frame": True, "human": {"driving": {
                "steer": -0.5 if i < 14 else 0.5, "accelerate": True,
                "brake": False, "drift": i > 16}}}) + "\n")
    return run


def test_original_video_frame_indices(tmp_path):
    run = make_run(tmp_path)
    x, y, indices = collect_run(run, stride=1)
    assert indices.tolist() == list(range(0, 50, 2))
    assert x.shape == (25, 3, 72, 96)
    assert y.shape == (25, 4)
    assert float(x[-1].mean()) > float(x[0].mean())


def test_missing_frame_fails_loudly(tmp_path):
    run = make_run(tmp_path)
    with (run / "samples.jsonl").open("a") as f:
        f.write(json.dumps({"i": 10000, "has_frame": True, "human": {"driving": {
            "steer": 0, "accelerate": True, "brake": False, "drift": False}}}) + "\n")
    with pytest.raises(ValueError, match="Video ended"):
        collect_run(run, stride=1)


def test_training_and_inference(tmp_path):
    pytest.importorskip("torch")
    run = make_run(tmp_path)
    # Add enough rows for chronological train/validation split.
    output = tmp_path / "test.pt"
    metrics = train([run], output, epochs=1, stride=1, max_samples=50, batch_size=8, device="cpu")
    assert metrics["samples"] == 25
    assert output.exists()
    model = load_model(output)
    action = predict_action(model, np.zeros((48, 64, 3), dtype=np.uint8))
    assert -1 <= action.steer <= 1
