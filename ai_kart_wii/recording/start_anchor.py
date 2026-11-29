"""Candidate DTM acceleration onsets near a race start.

A sustained press is evidence, not proof of an MKW countdown event: menus and
other gameplay sections may also hold A. An operator must confirm against video.
"""
from __future__ import annotations

from dataclasses import dataclass
from ai_kart_wii.recording.dtm import DtmMovie


@dataclass(frozen=True)
class StartAnchor:
    frame: int
    duration_frames: int
    seconds: float
    near_driving_start: bool


def find_a_hold_starts(movie: DtmMovie, *, min_hold_frames: int = 45,
                       driving_window_frames: int = 600) -> list[StartAnchor]:
    """Find first frames of sustained A holds; annotate nearby driving segments.

    Frames use DTM VI indices; no assumed fixed menu/countdown timing.
    """
    if min_hold_frames < 1 or driving_window_frames < 0:
        raise ValueError("invalid A-hold search settings")
    from ai_kart_wii.recording.segments import driving_segments
    segments = driving_segments(movie)
    starts = [a for a, _ in segments]
    results = []
    start = None
    for i in range(movie.header.frame_count + 1):
        down = i < movie.header.frame_count and "A" in movie.frame_input(i).buttons
        if down and start is None:
            start = i
        elif not down and start is not None:
            duration = i - start
            if duration >= min_hold_frames:
                near_start = any(abs(start - s) <= driving_window_frames for s in starts)
                results.append(StartAnchor(start, duration, start / 60.0, near_start))
            start = None
    return results


def anchor_to_offset(video_frame: int, dtm_frame: int, scale: float = 1.0) -> int:
    """For mapping dtm_frame = round(video_frame * scale) + offset."""
    if video_frame < 0 or dtm_frame < 0 or scale <= 0:
        raise ValueError("anchor frames must be non-negative and scale positive")
    return dtm_frame - round(video_frame * scale)
