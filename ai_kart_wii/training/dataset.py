"""Reads recorded runs back (video frames + aligned samples)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from ai_kart_wii.recording.format import FRAMES_DIR, META_FILE, SAMPLES_FILE, VIDEO_FILE


class RecordedRun:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta: dict[str, Any] = json.loads((self.path / META_FILE).read_text(encoding="utf-8"))

    def samples(self) -> Iterator[dict[str, Any]]:
        with open(self.path / SAMPLES_FILE, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    def frames(self) -> Iterator[np.ndarray]:
        external = self.meta.get("video_path")
        video = Path(external) if external else self.path / VIDEO_FILE
        if video.exists():
            capture = cv2.VideoCapture(str(video))
            try:
                while True:
                    ok, image = capture.read()
                    if not ok:
                        return
                    yield image
            finally:
                capture.release()
        else:
            for png in sorted((self.path / FRAMES_DIR).glob("*.png")):
                yield cv2.imread(str(png), cv2.IMREAD_COLOR)

    def __iter__(self) -> Iterator[tuple[np.ndarray | None, dict[str, Any]]]:
        """Yield the exact video frame named by each sample's absolute `i` index.

        In particular, `--only-driving` creates gaps. Treating the rows as
        consecutive video frames would silently produce wrong training labels.
        """
        external = self.meta.get("video_path")
        path = Path(external) if external else self.path / VIDEO_FILE
        if external and not path.is_absolute():
            local = self.path / path
            if local.exists():
                path = local
        cap = cv2.VideoCapture(str(path)) if path.exists() else None
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise FileNotFoundError(f"Cannot open recorded video: {path}")
        current = -1
        last = -1
        try:
            for sample in self.samples():
                index = int(sample["i"])
                if index <= last:
                    raise ValueError("Video sample indices must increase")
                last = index
                if not sample.get("has_frame"):
                    yield None, sample
                    continue
                while current < index:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Missing video frame {index}")
                    current += 1
                yield frame, sample
        finally:
            cap.release()


def list_runs(runs_dir: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(runs_dir).glob(f"*/{META_FILE}"))
