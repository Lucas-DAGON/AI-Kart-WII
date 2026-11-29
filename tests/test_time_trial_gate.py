from ai_kart_wii.control.actions import ControllerAction
from ai_kart_wii.runtime.time_trial import TrialGate


def test_gate_requires_fresh_matching_track_and_slot():
    g = TrialGate()
    assert not g.arm(epoch=1, track_id=24, slot=0, fresh=True, route_ready=True)
    assert not g.arm(epoch=1, track_id=25, slot=1, fresh=True, route_ready=True)
    assert not g.arm(epoch=1, track_id=25, slot=0, fresh=False, route_ready=True)
    assert not g.arm(epoch=1, track_id=25, slot=0, fresh=True, route_ready=False)
    assert g.arm(epoch=1, track_id=25, slot=0, fresh=True, route_ready=True)
    assert g.allowed(epoch=1, track_id=25, slot=0, fresh=True, route_ready=True)


def test_frame_freeze_disarms_and_does_not_automatically_rearm():
    g = TrialGate()
    assert g.arm(epoch=1, track_id=25, slot=0, fresh=True, route_ready=True)
    assert not g.allowed(epoch=1, track_id=25, slot=0, fresh=False, route_ready=True)
    assert not g.allowed(epoch=1, track_id=25, slot=0, fresh=True, route_ready=True)


def test_race_restart_disarms():
    g = TrialGate()
    assert g.arm(epoch=1, track_id=25, slot=0, fresh=True, route_ready=True)
    assert not g.allowed(epoch=2, track_id=25, slot=0, fresh=True, route_ready=True)


def test_output_steering_is_capped_without_losing_buttons():
    g = TrialGate(max_steer=0.4)
    action = ControllerAction(stick_x=-0.93, stick_y=0.25, buttons=frozenset({"A"}))
    capped = g.capped(action)
    assert capped.stick_x == -0.4
    assert capped.stick_y == 0.25
    assert capped.buttons == frozenset({"A"})


def test_auto_track_requires_bound_kmp_before_arming():
    gate = TrialGate(expected_track=None)
    assert not gate.arm(epoch=1, track_id=42, slot=0, fresh=True, route_ready=True)
    gate.expected_track = 42  # assigned after successful KMP load
    assert gate.arm(epoch=1, track_id=42, slot=0, fresh=True, route_ready=True)
    assert not gate.allowed(epoch=1, track_id=43, slot=0, fresh=True, route_ready=True)
    assert not gate.armed


def test_explicit_track_still_rejects_other_tracks():
    gate = TrialGate(expected_track=18)
    assert not gate.arm(epoch=1, track_id=19, slot=0, fresh=True, route_ready=True)
    assert gate.arm(epoch=1, track_id=18, slot=0, fresh=True, route_ready=True)
