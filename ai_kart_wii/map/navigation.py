"""Continuous X/Z route projection and distance-based lookahead for KMP ENPT.

This is a conservative single-branch baseline, not a collision-aware planner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from ai_kart_wii.geometry import Vec3, bearing, wrap_angle
from ai_kart_wii.map.interface import CollisionHit, PathGroup, TrackData
from ai_kart_wii.state.snapshot import PlayerState


@dataclass(frozen=True, slots=True)
class NavHint:
    nearest_index: int
    target: Vec3
    heading_error: float
    distance_to_target: float
    lateral_offset: float
    route_progress: float
    surface: CollisionHit | None
    target_index: int = 0
    lookahead_distance: float = 0.0


def flatten_main_route(groups: tuple[PathGroup, ...]) -> np.ndarray:
    """Follow first ENPH successor; branches require a separate route planner."""
    if not groups:
        return np.zeros((0, 3))
    by_index = {g.index: g for g in groups}
    current = groups[0].index
    visited = set()
    points = []
    while current in by_index and current not in visited:
        visited.add(current)
        group = by_index[current]
        points.extend(p.position.as_tuple() for p in group.points)
        if not group.next:
            break
        current = group.next[0]
    return np.asarray(points, dtype=np.float64).reshape((-1, 3))


class Navigator:
    def __init__(self, track: TrackData, lookahead_points: int = 6, closed: bool = True,
                 *, min_lookahead: float = 1100.0, max_lookahead: float = 4200.0,
                 speed_lookahead: float = 16.0, search_back: int = 3,
                 search_forward: int = 10, reacquire_distance: float = 6500.0) -> None:
        self.track = track
        self.route = flatten_main_route(track.enemy_paths)
        if len(self.route) < 2:
            raise ValueError(f"Track {track.le_code_track_id} has no usable enemy path")
        self.closed = closed
        # Keep old constructor parameter for callers, but it no longer determines targeting.
        self.lookahead_points = lookahead_points
        self.min_lookahead = min_lookahead
        self.max_lookahead = max_lookahead
        self.speed_lookahead = speed_lookahead
        self.search_back = search_back
        self.search_forward = search_forward
        self.reacquire_distance = reacquire_distance
        self._last_index: int | None = None
        self._last_lap: int | None = None
        xy = self.route[:, [0, 2]]
        starts = xy if closed else xy[:-1]
        ends = np.roll(xy, -1, axis=0) if closed else xy[1:]
        self._a = starts
        self._delta = ends - starts
        self._len2 = np.sum(self._delta**2, axis=1)
        self._lengths = np.sqrt(self._len2)
        self._cum = np.concatenate(([0.0], np.cumsum(self._lengths)))
        self._total = float(self._cum[-1])
        if self._total <= 1e-6:
            raise ValueError("Enemy path has zero total horizontal length")

    def reset(self) -> None:
        self._last_index = None
        self._last_lap = None

    def _nearest(self, pos: np.ndarray) -> tuple[int, float, float]:
        size = len(self._lengths)
        if self._last_index is None:
            candidates = np.arange(size)
        elif self.closed:
            candidates = np.asarray([(self._last_index + j) % size
                                     for j in range(-self.search_back, self.search_forward + 1)])
        else:
            candidates = np.arange(max(0, self._last_index - self.search_back),
                                   min(size, self._last_index + self.search_forward + 1))
        def project(indices, *, force_global=False):
            d = self._delta[indices]
            start = self._a[indices]
            den = self._len2[indices]
            t = np.clip(np.divide(np.sum((pos - start) * d, axis=1), den,
                                  out=np.zeros(len(indices)), where=den > 1e-12), 0.0, 1.0)
            closest = start + d * t[:, None]
            distance = np.linalg.norm(closest - pos, axis=1)
            if self._last_index is not None and not force_global:
                # Prevent switching to a parallel section just because it is a
                # few metres closer. Penalize large forward/backward index jumps.
                if self.closed:
                    forward = (indices - self._last_index) % size
                    backward = (self._last_index - indices) % size
                    steps = np.minimum(forward, backward)
                else:
                    steps = np.abs(indices - self._last_index)
                selection_score = distance + steps * 90.0
            else:
                selection_score = distance
            i = int(np.argmin(selection_score))
            return int(indices[i]), float(t[i]), float(distance[i])
        index, fraction, offset = project(candidates)
        # Recover after teleport, respawn or substantial deviation rather than sticking
        # to a far-away route segment. A rearm is still required for live driving.
        if offset > self.reacquire_distance and len(candidates) < size:
            index, fraction, offset = project(np.arange(size), force_global=True)
        return index, fraction, offset

    def hint(self, state: PlayerState, speed_scale: float = 0.0) -> NavHint:
        pos = np.asarray((state.position.x, state.position.z), dtype=float)
        if self._last_lap is not None and state.lap < self._last_lap:
            self.reset()
        self._last_lap = state.lap
        nearest, fraction, lateral_offset = self._nearest(pos)
        self._last_index = nearest
        along = float(self._cum[nearest] + fraction * self._lengths[nearest])
        lookahead = max(self.min_lookahead,
                        min(self.max_lookahead, self.min_lookahead +
                            max(0.0, state.speed) * self.speed_lookahead + max(0.0, speed_scale)))
        s = along + lookahead
        if self.closed:
            s %= self._total
        else:
            s = min(s, self._total)
        target_idx = min(int(np.searchsorted(self._cum, s, side='right') - 1), len(self._lengths)-1)
        fraction_target = ((s - self._cum[target_idx]) / self._lengths[target_idx]
                           if self._lengths[target_idx] > 1e-9 else 0.0)
        next_idx = (target_idx + 1) % len(self.route)
        xyz = self.route[target_idx] + (self.route[next_idx] - self.route[target_idx]) * fraction_target
        target = Vec3(*map(float, xyz))
        return NavHint(nearest_index=nearest, target=target,
                       heading_error=wrap_angle(bearing(state.position, target) - state.yaw),
                       distance_to_target=math.hypot(target.x-pos[0], target.z-pos[1]),
                       lateral_offset=lateral_offset, route_progress=along/self._total,
                       surface=self.track.collision.query(state.position) if self.track.collision else None,
                       target_index=target_idx, lookahead_distance=lookahead)


def override_branch(track, source: int, target: int):
    """Reorder one valid successor without changing the course file."""
    from dataclasses import replace
    groups = {g.index:g for g in track.enemy_paths}
    if source not in groups or target not in groups or target not in groups[source].next:
        raise ValueError("ENPH override must select an existing successor")
    seen=set(); current=track.enemy_paths[0].index
    while current in groups and current not in seen and current != source:
        seen.add(current)
        nxt=groups[current].next
        if not nxt: break
        current=nxt[0]
    if current!=source: raise ValueError("ENPH source is not on default route")
    return replace(track, enemy_paths=tuple(replace(g,next=(target,)+tuple(n for n in g.next if n!=target)) if g.index==source else g for g in track.enemy_paths))
