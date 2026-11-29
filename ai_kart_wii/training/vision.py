"""Imitation model and frame-exact DTM/video training dataset.

All dataset images are addressed by `samples.jsonl[].i` (the source video frame
index), never by row number. A sync estimate is not proof of alignment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from ai_kart_wii.recording.format import META_FILE, SAMPLES_FILE

SIZE = (96, 72)  # (width, height)
LABELS = ("steer", "accelerate", "brake", "drift")


def preprocess(image: np.ndarray, size: tuple[int, int] = SIZE) -> np.ndarray:
    """Match live model input: BGR -> RGB, 0..1, channel-first."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected BGR video frame with three channels")
    rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0


def video_for_run(run: Path, meta: dict) -> Path:
    name = meta.get("video_path")
    if name:
        path = Path(name)
        if not path.is_absolute():
            candidate = run / path
            path = candidate if candidate.exists() else path
        return path
    return run / "video.mp4"


def collect_run(run: str | Path, *, stride: int = 6, limit: int | None = None,
                size: tuple[int, int] = SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read video sequentially; pair samples with *absolute* video indices.

    Missing frames or non-monotone sample indices raise errors instead of
    silently shifting all later labels. Avoids random video seeks on long GOPs.
    """
    run = Path(run)
    meta = json.loads((run / META_FILE).read_text(encoding="utf-8"))
    if meta.get("source") != "dtm":
        raise ValueError("DTM training expects a DTM-imported recorded run")
    video = video_for_run(run, meta)
    if not video.exists():
        raise FileNotFoundError(f"Recording video not found: {video}")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    selected = []
    last_i = -1
    with (run / SAMPLES_FILE).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            i = int(row["i"])
            if i <= last_i:
                raise ValueError("Video indices must be strictly increasing")
            last_i = i
            if i % stride:
                continue
            action = (row.get("human") or {}).get("driving")
            if not action or not row.get("has_frame", True):
                continue
            selected.append((i, [float(action[k]) for k in LABELS]))
            if limit is not None and len(selected) >= limit:
                break
    if not selected:
        raise ValueError("No valid DTM training samples in run")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot decode video {video}")
    x, y, indices = [], [], []
    next_needed = 0
    frame_idx = -1
    try:
        while next_needed < len(selected):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video ended before requested frame {selected[next_needed][0]}")
            frame_idx += 1
            if frame_idx != selected[next_needed][0]:
                continue
            x.append(preprocess(frame, size))
            y.append(selected[next_needed][1])
            indices.append(frame_idx)
            next_needed += 1
    finally:
        cap.release()
    return np.stack(x), np.asarray(y, dtype=np.float32), np.asarray(indices, dtype=np.int64)


def make_model():
    """Import torch only when training/inference is requested (optional extra)."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
        nn.Linear(48 * 3 * 4, 96), nn.ReLU(), nn.Linear(96, 4),
    )


def predict_action(model, frame: np.ndarray, device: str = "cpu"):
    import torch
    from ai_kart_wii.control.actions import DrivingAction
    x = torch.from_numpy(preprocess(frame)[None]).to(device)
    model.eval()
    with torch.no_grad():
        result = model(x)[0].cpu().numpy()
    probabilities = 1 / (1 + np.exp(-np.clip(result[1:], -30, 30)))
    return DrivingAction(steer=float(np.tanh(result[0])), accelerate=bool(probabilities[0] >= .5),
                         brake=bool(probabilities[1] >= .5), drift=bool(probabilities[2] >= .5))


def load_model(path: str | Path, device: str = "cpu"):
    import torch
    obj = torch.load(path, map_location=device, weights_only=True)
    if obj.get("model_type") != "ai_kart_wii_rgb_v1" or tuple(obj.get("size", ())) != SIZE:
        raise ValueError("Unknown model architecture or image size")
    model = make_model().to(device)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model


def make_review_sheet(run: str | Path, output: str | Path, *, count: int = 12,
                      width: int = 240, height: int = 135) -> Path:
    """Create a labeled visual sampling sheet; does not establish synchronization.

    Select spread-out DTM-labeled video frames. Human must compare these to the
    DTM replay/observed input events; the sheet itself cannot verify alignment.
    """
    if count < 1:
        raise ValueError("count must be >= 1")
    run = Path(run)
    meta = json.loads((run / META_FILE).read_text(encoding="utf-8"))
    video = video_for_run(run, meta)
    if not video.exists():
        raise FileNotFoundError(video)
    with (run / SAMPLES_FILE).open(encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if not samples:
        raise ValueError("No samples")
    selected = [samples[min(len(samples) - 1, round(i * (len(samples)-1)/max(1, count-1)))]
                for i in range(count)]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open video {video}")
    sheet = np.zeros((math.ceil(count / 3) * (height + 42), 3 * width, 3), dtype=np.uint8)
    frame_idx = -1
    current = None
    try:
        for n, sample in enumerate(selected):
            target = int(sample["i"])
            while frame_idx < target:
                ok, current = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame {target}")
                frame_idx += 1
            tile = cv2.resize(current, (width, height), interpolation=cv2.INTER_AREA)
            top = n // 3 * (height + 42)
            left = n % 3 * width
            sheet[top:top+height, left:left+width] = tile
            action = (sample.get("human") or {}).get("driving") or {}
            lines = [f"video {target} / DTM {sample.get('dtm_frame', '?')}",
                     f"steer={action.get('steer', '?')} A={int(bool(action.get('accelerate')))} "
                     f"drift={int(bool(action.get('drift')))}"]
            for line_idx, line in enumerate(lines):
                cv2.putText(sheet, line, (left + 5, top + height + 15 + line_idx * 17),
                            cv2.FONT_HERSHEY_SIMPLEX, .38, (235, 235, 235), 1, cv2.LINE_AA)
    finally:
        cap.release()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), sheet):
        raise OSError(f"Cannot save {dest}")
    return dest
