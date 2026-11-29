from dataclasses import replace

from ai_kart_wii.capture.source import SyntheticFrameSource
from ai_kart_wii.control.actions import DrivingAction
from ai_kart_wii.runtime.freshness import TelemetryWatchdog
from ai_kart_wii.runtime.loop import DrivingLoop
from ai_kart_wii.state.poller import StatePoller
from ai_kart_wii.state.reader import RaceStateReader
from ai_kart_wii.testing.fake_controller import FakeController


class Clock:
    def __init__(self): self.t = 500.0
    def __call__(self): return self.t
    def advance(self, dt): self.t += dt


class Accelerate:
    def reset(self): pass
    def act(self, obs): return DrivingAction(accelerate=True)


def test_watchdog_stopped_frame_and_recovery(backend, race):
    c = Clock()
    race.begin_race(instant=True)
    s = RaceStateReader(backend).read_own_state(0)
    s = replace(s, received_ns=int(c.t * 1e9))
    w = TelemetryWatchdog(frame_timeout_s=1.5, sample_timeout_s=0.75, clock=c)
    assert w.check(s, 1).safe
    c.advance(.5)
    assert w.check(replace(s, received_ns=int(c.t * 1e9)), 1).safe
    c.advance(1.1)
    assert not w.check(replace(s, received_ns=int(c.t * 1e9)), 1).safe
    assert w.check(replace(s, race_frame=s.race_frame + 1, received_ns=int(c.t * 1e9)), 1).safe


def test_watchdog_age_and_missing_sample(backend, race):
    c = Clock()
    race.begin_race(instant=True)
    s = RaceStateReader(backend).read_own_state(0)
    w = TelemetryWatchdog(clock=c)
    assert not w.check(replace(s, received_ns=int((c.t - 2) * 1e9)), 1).safe
    assert not w.check(None, 1).safe
    assert w.check(replace(s, received_ns=int(c.t * 1e9)), 1).safe


def test_driving_loop_neutralizes_frozen_frame(backend, race):
    c = Clock()
    race.begin_race(instant=True)
    poller = StatePoller(RaceStateReader(backend))
    poller.poll_once()
    # A fake clock is used only for the watchdog; replace the snapshot's read time.
    with poller._lock:
        poller._state = replace(poller._state, received_ns=int(c.t * 1e9))
    controller = FakeController(race)
    loop = DrivingLoop(frames=SyntheticFrameSource(64, 48), poller=poller,
                       agent=Accelerate(), controller=controller, watchdog=TelemetryWatchdog(clock=c))
    assert "A" in loop.step().controller_action.buttons
    c.advance(1.6)
    with poller._lock:
        poller._state = replace(poller._state, received_ns=int(c.t * 1e9))
    assert not loop.step().controller_action.buttons
    race.step()
    poller.poll_once()
    with poller._lock:
        poller._state = replace(poller._state, received_ns=int(c.t * 1e9))
    assert "A" in loop.step().controller_action.buttons
