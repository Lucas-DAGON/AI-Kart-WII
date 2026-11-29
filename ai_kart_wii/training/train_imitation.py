"""Train a small, genuinely learned vision policy from imported DTM/video pairs.

This stage is offline only. It does NOT replace the verified KMP live driver.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from ai_kart_wii.config import AppConfig
from ai_kart_wii.training.dataset import list_runs
from ai_kart_wii.training.vision import SIZE, collect_run, make_model


def train(runs: list[Path], output: Path, *, epochs: int = 3, stride: int = 6,
          max_samples: int = 2500, batch_size: int = 64, seed: int = 42,
          device: str = "auto") -> dict:
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if not runs:
        raise ValueError("No imported DTM runs found; use import-dtm first")
    if epochs < 1 or max_samples < 20 or batch_size < 1:
        raise ValueError("epochs/batch-size must be positive and max-samples >= 20")
    xs, ys, sources = [], [], []
    remaining = max_samples
    for run in runs:
        if remaining <= 0:
            break
        x, y, _ = collect_run(run, stride=stride, limit=remaining)
        xs.append(x); ys.append(y); sources.append(str(run))
        remaining -= len(x)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if len(x) < 20:
        raise ValueError("Need at least 20 examples")
    # Time-ordered validation within each run: no random interleaving of near-identical frames.
    train_ids, val_ids = [], []
    cursor = 0
    for part in xs:
        n = len(part)
        cut = int(.8 * n)
        if cut < 1 or n - cut < 1:
            raise ValueError("Each run needs train and validation examples")
        train_ids.extend(range(cursor, cursor + cut))
        val_ids.extend(range(cursor + cut, cursor + n))
        cursor += n
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA not available")
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    tx = torch.from_numpy(x)
    ty = torch.from_numpy(y)

    def losses(indices: list[int]):
        inp = tx[indices].to(device)
        truth = ty[indices].to(device)
        logits = model(inp)
        steering = F.smooth_l1_loss(torch.tanh(logits[:, 0]), truth[:, 0])
        buttons = F.binary_cross_entropy_with_logits(logits[:, 1:], truth[:, 1:])
        return steering + .5 * buttons, steering, buttons

    for epoch in range(epochs):
        model.train()
        random.shuffle(train_ids)
        total = 0.0
        for start in range(0, len(train_ids), batch_size):
            optimizer.zero_grad()
            loss, _, _ = losses(train_ids[start:start + batch_size])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(train_ids[start:start + batch_size])
        model.eval()
        with torch.no_grad():
            val, steer, buttons = losses(val_ids)
        print(f"epoch {epoch+1}/{epochs}: train_loss={total/len(train_ids):.5f} "
              f"val_loss={val.item():.5f} val_steer={steer.item():.5f} val_buttons={buttons.item():.5f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": "ai_kart_wii_rgb_v1", "size": SIZE, "state_dict": model.cpu().state_dict(),
                "sources": sources, "samples": len(x), "stride": stride,
                "note": "Offline DTM supervised model, not validated for live controller use"}, output)
    report = {"model": str(output), "samples": len(x), "train": len(train_ids), "validation": len(val_ids),
              "validation_loss": float(val.item()), "sources": sources, "device": device}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline supervised DTM/video learning")
    p.add_argument("--runs", default=None, help="imported recorded_runs directory")
    p.add_argument("--output", default=None, help=".pt destination")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--stride", type=int, default=6, help="sample one frame in N")
    p.add_argument("--max-samples", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--confirm-sync", action="store_true", help="I manually checked DTM/video alignment")
    args = p.parse_args(argv)
    if not args.confirm_sync:
        p.error("training requires --confirm-sync after checking the DTM/video alignment")
    cfg = AppConfig()
    runs = list_runs(args.runs or cfg.paths.recorded_runs)
    output = Path(args.output or (cfg.paths.models / "imitation_rgb_v1.pt"))
    print(json.dumps(train(runs, output, epochs=args.epochs, stride=args.stride,
                           max_samples=args.max_samples, batch_size=args.batch_size,
                           device=args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
