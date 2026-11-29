"""Opt-in conservative effect profiles; no changes to Q state or reward."""
from dataclasses import dataclass, replace
import math

@dataclass(frozen=True)
class Profile:
    name: str = 'normal'
    lookahead: float = 0.
    gain: float = 1.

class ProfileTracker:
    def __init__(self): self.reset()
    def reset(self):
        self.key = self.frame = self.values = None
        self.counts = {}
    def observe(self, state, epoch, valid=True):
        if not valid or state is None:
            self.reset(); return Profile()
        key=(epoch,state.slot); frame=state.race_frame
        if key!=self.key or self.frame is None or frame<self.frame or frame-self.frame>120:
            self.reset(); self.key=key
        values={n:getattr(state,n+'_timer') for n in ('star','mega','shock','crush')}
        if frame!=self.frame:
            for n,v in values.items():
                old=self.values.get(n,0) if self.values else 0
                # Require an observed countdown, not merely a nonzero memory word.
                self.counts[n]=self.counts.get(n,0)+1 if 0<v<old<=2000 else (self.counts.get(n,0) if 0<v==old<=2000 else 0)
            self.frame=frame; self.values=values
        active={n for n,v in values.items() if 0<v<=2000 and self.counts.get(n,0)>=2}
        if active & {'shock','crush'}: return Profile('reduced')
        name='mega' if 'mega' in active else 'boosted' if 'star' in active else 'normal'
        # Speed alone is a kinematic observation, not proof of an item effect.
        if name=='normal' and math.isfinite(state.speed) and state.speed>=105: name='high_speed_unknown'
        if name=='normal': return Profile()
        excess=max(0.,min(50.,state.speed-90.)) if math.isfinite(state.speed) else 0.
        return Profile(name,excess*8.,1.+excess*.003)

def usable(profile,state,nav):
    return (profile.name in ('mega','boosted','high_speed_unknown') and profile.lookahead>0
            and not state.air_time and nav.surface is not None and nav.surface.normal.y>=.85
            and abs(nav.heading_error)<.8 and not state.is_respawning)

def adapt(action,profile):
    return replace(action,steer=max(-1.,min(1.,action.steer*profile.gain)))
