"""Session stays connected across mapping and repeated test commands."""
import argparse
import builtins
import sys
import types

from ai_kart_wii.main import cmd_pad_test


def test_pad_lifetime_and_neutral(monkeypatch):
    events = []

    class FakePad:
        def __init__(self):
            events.append('connect')
        def apply(self, action):
            events.append(('apply', action.stick_x, tuple(sorted(action.buttons))))
        def neutral(self):
            events.append('neutral')
        def close(self):
            events.append('disconnect')

    module = types.ModuleType('ai_kart_wii.control.virtual_pad')
    module.ViGEmController = FakePad
    monkeypatch.setitem(sys.modules, module.__name__, module)
    commands = iter(['right', 'gas', 'neutral', 'quit'])
    monkeypatch.setattr(builtins, 'input', lambda _: next(commands))
    monkeypatch.setattr('ai_kart_wii.main.time.sleep', lambda _: None)
    args = argparse.Namespace(steer=0.0, seconds=1.0, accelerate=False, confirm=False)
    assert cmd_pad_test(None, args) == 0
    assert events[0] == 'connect'
    assert events[-1] == 'disconnect'
    assert sum(ev == 'disconnect' for ev in events) == 1
    assert ('apply', 1.0, ()) in events
    assert ('apply', 0.0, ('A',)) in events
    assert events.count('neutral') >= 3
