"""Contract for the future C# map library (KMP / KCL / model data).

The library will live under libraries/ and be wrapped through pythonnet like the
GameManager client. Until it exists, agents and the navigator only depend on the
types below, and tests use FakeMapProvider.

Open design points are listed in README.md ("Map library contract").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ai_kart_wii.geometry import Vec3


@dataclass(frozen=True, slots=True)
class Checkpoint:
    index: int
    left: tuple[float, float]  # (x, z) of the left end
    right: tuple[float, float]
    key: int = 0  # KMP key-checkpoint id (lap logic), 0 = normal


@dataclass(frozen=True, slots=True)
class PathPoint:
    position: Vec3
    scale: float = 1.0  # half-width hint (ENPT "deviation"/scale)


@dataclass(frozen=True, slots=True)
class PathGroup:
    """One KMP enemy-path group (ENPH). `next` are indices of following groups."""

    index: int
    points: tuple[PathPoint, ...]
    next: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CollisionHit:
    surface_type: int  # KCL base type (road, offroad, wall, boost pad, ...)
    variant: int = 0
    height: float = 0.0
    normal: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    raw_flags: int = 0

    @property
    def trickable(self) -> bool:
        return self.surface_type in (0x07, 0x08, 0x13) or bool(self.raw_flags & 0x2000)


@runtime_checkable
class CollisionQuery(Protocol):
    def query(self, position: Vec3) -> CollisionHit | None:
        """Surface under/at the position, or None when outside any triangle."""


@dataclass(frozen=True, slots=True)
class TrackData:
    le_code_track_id: int
    name: str
    lap_count: int
    checkpoints: tuple[Checkpoint, ...]
    enemy_paths: tuple[PathGroup, ...]
    item_paths: tuple[PathGroup, ...] = ()
    collision: CollisionQuery | None = None
    respawn_count: int | None = None  # KMP JGPT entries; None if unavailable


@runtime_checkable
class MapProvider(Protocol):
    def load_track(self, le_code_track_id: int) -> TrackData:
        """Raises KeyError / FileNotFoundError when the track is unknown."""


class PythonNetMapProvider:
    """Backward-compatible facade around the existing GameManager.Tools DLL."""

    def __init__(self, szs_dir: str | None = None, collision: bool = False) -> None:
        from ai_kart_wii.map.gamemanager_tools import GameManagerToolsMapProvider
        self._provider = GameManagerToolsMapProvider(szs_dir, collision=collision)

    def load_track(self, le_code_track_id: int) -> TrackData:
        return self._provider.load_track(le_code_track_id)
