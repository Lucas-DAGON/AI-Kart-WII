from dataclasses import replace
import math
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.navigation import Navigator
from ai_kart_wii.map.interface import TrackData, PathGroup, PathPoint
from ai_kart_wii.state.snapshot import PlayerState
from ai_kart_wii.testing.fake_track import make_oval_track
from ai_kart_wii.state.validation import StateValidator


def state(x=0, z=0, speed=0, lap=1):
    return PlayerState(slot=0, race_frame=0, position=Vec3(x,0,z), direction=Vec3(0,0,1),
                       speed=speed, race_completion=0, race_completion_max=1, race_position=1,
                       lap_u16=256, lap_candidate=lap, max_lap=1, kcp=0, max_kcp=1,
                       checkpoint_id=0, drift_state=0, mt_charge=0, smt_charge=0,
                       star_timer=0, mega_timer=0, shock_timer=0, crush_timer=0,
                       boost_types=0, respawn_state=12, pre_respawn_timer=0,
                       solid_oob_timer=0, air_time=0, team_id=0, player_type=0)


def test_distance_based_target_not_six_points_away():
    n = Navigator(make_oval_track(points=10))
    hint = n.hint(state(12000, 0))
    assert hint.distance_to_target < 5000
    assert 1000 < hint.lookahead_distance < 1500


def test_high_speed_lookahead_capped():
    n = Navigator(make_oval_track())
    slow = n.hint(state(12000,0,speed=0))
    fast = n.hint(state(12000,0,speed=145))
    assert slow.lookahead_distance < fast.lookahead_distance <= 4200


def test_nearby_parallel_sections_do_not_switch():
    # A U shape: segments of the two sides are separated by only 100 units.
    pts = [(0,0),(1000,0),(2000,0),(2000,100),(1000,100),(0,100)]
    path = tuple(PathPoint(Vec3(x,0,z)) for x,z in pts)
    base = make_oval_track()
    track = replace(base, enemy_paths=(PathGroup(0,path),))
    n = Navigator(track, closed=False)
    first = n.hint(state(1000,0))
    second = n.hint(state(1000,60))
    assert second.nearest_index <= first.nearest_index + 2  # local continuity


def test_lap_fresh_and_respawn_id_not_violations():
    v = StateValidator()
    raw = {'CurrentLap': 512, 'CurrentLapCandidate': 2, 'MaxLap': 1,
           'RespawnState': 12}
    assert v.check_raw(raw) == []
    assert state().respawn_id == 12
    assert not state().is_respawning
    assert replace(state(), pre_respawn_timer=1).is_respawning


def test_reset_allows_reacquire():
    n = Navigator(make_oval_track())
    n.hint(state(12000,0))
    n.reset()
    assert n._last_index is None
    assert math.isfinite(n.hint(state(-12000,0)).heading_error)
