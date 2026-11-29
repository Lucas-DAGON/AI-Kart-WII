"""Calibrate game conventions from live data instead of guessing.

estimate_yaw_sign: GameManager exposes the game's own StickX next to the kart direction.
While you steer right and left for a few seconds, the sign of the correlation between
StickX and the change of yaw tells whether a positive yaw (atan2(dirX, dirZ)) is a turn
to the right. Result goes into geometry.YAW_POSITIVE_IS_RIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from ai_kart_wii.geometry import wrap_angle


@dataclass(frozen=True)
class YawCalibration:
    positive_yaw_is_right: bool | None  # None = inconclusive
    correlation: float
    samples_used: int
    note: str


def estimate_yaw_sign(
    samples: Sequence[tuple[float, float, float, float]],
    min_samples: int = 30,
    min_abs_correlation: float = 0.3,
) -> YawCalibration:
    """samples: (stick_x, dir_x, dir_z, speed) in time order, speed > 0 while driving."""
    xs: list[float] = []
    ys: list[float] = []
    for (s0, dx0, dz0, v0), (_s1, dx1, dz1, _v1) in zip(samples, samples[1:]):
        if abs(v0) < 5.0:
            continue  # standing still: steering does not turn the kart
        dyaw = wrap_angle(math.atan2(dx1, dz1) - math.atan2(dx0, dz0))
        xs.append(s0)
        ys.append(dyaw)
    if len(xs) < min_samples:
        return YawCalibration(None, 0.0, len(xs), "Not enough driving samples; steer left and right while moving.")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return YawCalibration(None, 0.0, len(xs), "No variation in steering or heading.")
    r = cov / math.sqrt(vx * vy)
    if abs(r) < min_abs_correlation:
        return YawCalibration(None, r, len(xs), "Correlation too weak; steer harder / for longer.")
    return YawCalibration(r > 0, r, len(xs), "Stick right (positive StickX) increases yaw." if r > 0 else "Stick right decreases yaw.")
