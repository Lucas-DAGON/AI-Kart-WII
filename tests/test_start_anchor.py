from types import SimpleNamespace
import pytest
from ai_kart_wii.recording.start_anchor import find_a_hold_starts, anchor_to_offset

class Movie:
    def __init__(self, buttons):
        self.buttons = buttons
        self.header = SimpleNamespace(frame_count=len(buttons))
    def frame_input(self, i):
        return SimpleNamespace(buttons=self.buttons[i])


def test_detect_a_onsets(monkeypatch):
    import ai_kart_wii.recording.segments as segments
    monkeypatch.setattr(segments, 'driving_segments', lambda m: [(120, 400)])
    buttons = [frozenset()] * 600
    buttons[90:180] = [frozenset({'A'})] * 90
    buttons[230:240] = [frozenset({'A'})] * 10
    buttons[460:520] = [frozenset({'A'})] * 60
    starts = find_a_hold_starts(Movie(buttons), min_hold_frames=45)
    assert [(s.frame, s.duration_frames) for s in starts] == [(90,90),(460,60)]
    assert starts[0].near_driving_start
    assert starts[1].near_driving_start  # within ten-second context window


def test_anchor_offset():
    assert anchor_to_offset(200, 215) == 15
    assert anchor_to_offset(200, 215, 1.1) == -5
    with pytest.raises(ValueError):
        anchor_to_offset(-1, 100)
