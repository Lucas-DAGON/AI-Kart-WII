"""GameManager.Tools KMP adapter; the C# library owns the SZS/KMP decoding.

Collision parsing is already available through CourseData.Kcl, but the C# library
currently does NOT expose a point-to-surface collision query.  We intentionally
leave TrackData.collision=None rather than returning misleading information.
"""
from __future__ import annotations

import struct
from pathlib import Path

from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.interface import Checkpoint, PathGroup, PathPoint, TrackData


def _section_entries(kmp, magic: str) -> list[bytes]:
    section = kmp.FindSection(magic)
    return [bytes(int(b) for b in entry) for entry in section.Entries] if section is not None else []


def _paths(kmp, point_section: str, group_section: str) -> tuple[PathGroup, ...]:
    points = _section_entries(kmp, point_section)
    groups = _section_entries(kmp, group_section)
    result = []
    for index, group in enumerate(groups):
        if len(group) != 0x10:
            raise ValueError(f"{group_section} entry {index} has invalid length")
        start, count = group[0], group[1]
        if start + count > len(points):
            raise ValueError(f"{group_section} entry {index} refers outside {point_section}")
        decoded = []
        for raw in points[start:start + count]:
            if len(raw) != 0x14:
                raise ValueError(f"{point_section} entry has invalid length")
            x, y, z, scale = struct.unpack_from('>ffff', raw)
            decoded.append(PathPoint(Vec3(x, y, z), scale))
        links = tuple(int(link) for link in group[8:14] if link != 0xff)
        if any(link >= len(groups) for link in links):
            raise ValueError(f"{group_section} group {index} has invalid link")
        result.append(PathGroup(index, tuple(decoded), links))
    return tuple(result)


def convert_course(course, track_id: int, name: str) -> TrackData:
    """Pure-Python conversion of a CourseData object; easy to unit-test."""
    kmp = course.Kmp
    checkpoints = tuple(
        Checkpoint(int(cp.Index), (float(cp.LeftX), float(cp.LeftZ)),
                   (float(cp.RightX), float(cp.RightZ)), int(cp.Type))
        for cp in course.Checkpoints.Checkpoints
    )
    stgi = _section_entries(kmp, 'STGI')
    if not stgi or len(stgi[0]) != 0x0c or stgi[0][0] == 0:
        raise ValueError(f"Track {track_id}: missing or invalid STGI lap count")
    return TrackData(
        le_code_track_id=track_id,
        name=name,
        lap_count=int(stgi[0][0]),
        checkpoints=checkpoints,
        enemy_paths=_paths(kmp, 'ENPT', 'ENPH'),
        item_paths=_paths(kmp, 'ITPT', 'ITPH'),
        collision=None,
        respawn_count=len(_section_entries(kmp, 'JGPT')),
    )


class GameManagerToolsMapProvider:
    def __init__(self, szs_dir: str | None = None, dll_path: str | None = None, collision: bool = False):
        self.collision = collision
        self.szs_dir = Path(szs_dir).resolve() if szs_dir else None
        self.dll_path = Path(dll_path).resolve() if dll_path else None

    def load_track(self, le_code_track_id: int) -> TrackData:
        if self.szs_dir is None:
            raise FileNotFoundError("Configure paths.szs_dir to your GameManager games/MTW/DEV/szs folder")
        path = self.szs_dir / f"{le_code_track_id:03X}.szs"
        if not path.is_file():
            # Legacy LE-CODE setups may use decimal naming; try it only as a fallback.
            alternative = self.szs_dir / f"{le_code_track_id:03d}.szs"
            if not alternative.is_file():
                raise FileNotFoundError(f"Track {le_code_track_id}: neither {path.name} nor {alternative.name} exists")
            path = alternative
        from pythonnet import load as load_runtime
        from ai_kart_wii.ipc.dotnet_loader import find_runtime_config
        config = find_runtime_config()
        if config:
            try:
                load_runtime('coreclr', runtime_config=str(config))
            except RuntimeError as exc:
                # pythonnet already initialized CLR through GameManager.Shared.
                if 'already' not in str(exc).lower():
                    raise
        else:
            try:
                load_runtime('coreclr')
            except RuntimeError as exc:
                if 'already' not in str(exc).lower():
                    raise
        import clr
        dll = self.dll_path or Path(__file__).resolve().parents[2] / 'dotnet' / 'GameManager.Tools.dll'
        if not dll.is_file():
            raise FileNotFoundError(f"GameManager.Tools.dll not found at {dll}")
        clr.AddReference(str(dll))
        from GameManager.Tools.TrackFormats import CourseDataLoader, BrresImportMode
        course = CourseDataLoader.OpenFile(str(path), BrresImportMode.GeometryOnly)
        track = convert_course(course, le_code_track_id, path.stem)
        if self.collision:
            from dataclasses import replace
            from ai_kart_wii.map.collision import TriangleCollision
            if course.Kcl is None:
                raise ValueError("Course has no KCL")
            track = replace(track, collision=TriangleCollision.from_dotnet(course.Kcl))
        return track
