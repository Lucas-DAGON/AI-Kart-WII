"""Nonblocking, one-shot pause menu restart. STOP is handled by caller every tick."""
from ai_kart_wii.control.actions import ControllerAction

class RestartEpisode:
    def __init__(self, now, epoch, track, frame):
        self.start=now; self.epoch=epoch; self.track=track; self.frame=frame
        self.seen_frame=None
    def tick(self, now, state, epoch, track, slot, fresh):
        t=now-self.start
        neutral=ControllerAction()
        if t>45 or (track is not None and track!=self.track) or slot!=0:
            return 'failed',neutral
        # Once started, deliberately bypass the paused frame watchdog only for these menu pulses.
        if t<.15: return 'menu',neutral
        if t<.30: return 'menu',ControllerAction(buttons=frozenset({'START'}))
        if t<.95: return 'menu',neutral
        if t<1.10: return 'menu',ControllerAction(buttons=frozenset({'DPAD_DOWN'}))
        if t<1.50: return 'menu',neutral
        if t<1.65: return 'menu',ControllerAction(buttons=frozenset({'A'}))
        if t<2.0: return 'menu',neutral
        if state is not None and fresh and track==self.track and state.lap<=1 and (epoch!=self.epoch or state.race_frame+120<self.frame):
            if self.seen_frame is None: self.seen_frame=state.race_frame
            elif state.race_frame>self.seen_frame: return 'ready',neutral
        return 'waiting',neutral
