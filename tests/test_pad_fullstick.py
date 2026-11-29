"""Regression tests for persistent full-range pad calibration."""
import argparse
import builtins
import math
import sys
import types

from ai_kart_wii.main import cmd_pad_test


def test_full_range_vertical_diagonals_and_dpad(monkeypatch):
    events = []

    class FakePad:
        def __init__(self):
            events.append('connect')
        def apply(self, action):
            events.append(('apply', action.stick_x, action.stick_y, action.buttons))
        def neutral(self):
            events.append('neutral')
        def close(self):
            events.append('disconnect')

    module = types.ModuleType('ai_kart_wii.control.virtual_pad')
    module.ViGEmController = FakePad
    monkeypatch.setitem(sys.modules, module.__name__, module)
    commands = iter(['left', 'right', 'up', 'down', 'up-right', 'dpad-up', 'circle', 'hold-left', 'hold-down', 'quit'])
    monkeypatch.setattr(builtins, 'input', lambda _: next(commands))
    monkeypatch.setattr('ai_kart_wii.main.time.sleep', lambda _: None)
    args = argparse.Namespace(steer=0.0, seconds=1.0, accelerate=False, confirm=False)
    assert cmd_pad_test(None, args) == 0
    assert events[0] == 'connect'
    assert events[-1] == 'disconnect'
    actions = [x for x in events if isinstance(x, tuple) and x[0] == 'apply']
    assert ('apply', -1, 0, frozenset()) in actions
    assert ('apply', 1, 0, frozenset()) in actions
    assert ('apply', 0, 1, frozenset()) in actions
    assert ('apply', 0, -1, frozenset()) in actions
    assert ('apply', math.sqrt(0.5), math.sqrt(0.5), frozenset()) in actions
    assert ('apply', 0, 0, frozenset({'DPAD_UP'})) in actions
    circle_actions = actions[-98:-2]
    assert len(circle_actions) == 96
    assert all(abs(math.hypot(a[1], a[2]) - 1.0) < 1e-9 for a in circle_actions)
    assert ('apply', -1, 0, frozenset()) in actions[-2:]
    assert ('apply', 0, -1, frozenset()) in actions[-2:]
    assert events.count('disconnect') == 1
    assert events.count('neutral') >= 7


def test_driving_action_preserves_analog_vertical_independently_of_trick():
    from ai_kart_wii.control.actions import ControlScheme, DrivingAction
    scheme = ControlScheme()
    pad = scheme.to_controller(DrivingAction(steer=0.25, stick_y=-0.75, trick='up'))
    assert pad.stick_x == 0.25 and pad.stick_y == -0.75
    assert 'DPAD_UP' in pad.buttons
    restored = scheme.to_driving(pad)
    assert restored.stick_y == -0.75 and restored.trick == 'up'
