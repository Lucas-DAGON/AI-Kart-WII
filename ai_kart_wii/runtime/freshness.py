"""Fail-safe telemetry watchdog for the legacy Dolphin runtime.

A stopped game-frame counter can mean a pause, crash, or stopped emulation;
we do not guess which.  In all cases autonomous control becomes neutral.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from ai_kart_wii.state.snapshot import PlayerState


@dataclass(frozen=True)
class Freshness:
    safe: bool
    reason: str
    frame: int | None
    unchanged_seconds: float
    sample_age_seconds: float


class TelemetryWatchdog:
    def __init__(self, *, frame_timeout_s: float = 1.5, sample_timeout_s: float = 0.75,
                 clock: Callable[[], float] = time.monotonic):
        if frame_timeout_s <= 0 or sample_timeout_s <= 0:
            raise ValueError("watchdog timeouts must be positive")
        self.frame_timeout_s = frame_timeout_s
        self.sample_timeout_s = sample_timeout_s
        self.clock = clock
        self._frame: int | None = None
        self._progress_at: float | None = None
        self._epoch: int | None = None

    def check(self, state: PlayerState | None, epoch: int) -> Freshness:
        now = self.clock()
        if state is None:
            self._frame = None
            self._progress_at = None
            self._epoch = epoch
            return Freshness(False, "no race state", None, 0.0, float("inf"))

        # perf_counter_ns is used by the reader; monotonic uses the same clock on CPython.
        sample_age = max(0.0, now - state.received_ns / 1_000_000_000) if state.received_ns else float("inf")
        if self._epoch != epoch or self._frame is None or state.race_frame != self._frame:
            self._epoch = epoch
            self._frame = state.race_frame
            self._progress_at = now
        unchanged = max(0.0, now - self._progress_at) if self._progress_at is not None else 0.0
        if sample_age > self.sample_timeout_s:
            reason = "state sample too old"
        elif unchanged > self.frame_timeout_s:
            reason = "race frame stopped advancing (pause/freeze/crash)"
        else:
            reason = "fresh"
        return Freshness(reason == "fresh", reason, state.race_frame, unchanged, sample_age)
