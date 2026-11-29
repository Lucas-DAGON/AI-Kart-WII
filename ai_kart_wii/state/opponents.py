"""Diagnostic-only opponent tracking; velocities in world units per game second."""
from dataclasses import dataclass
import math
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.ipc.backend import ResourceRequest
from ai_kart_wii.ipc.errors import GameManagerError

NAMES = ('RaceFrameCounter','PhysicsPositionX','PhysicsPositionY','PhysicsPositionZ','RacePosition','PreRespawnTimer','SolidOutOfBoundsTimer','RaceCompletion')

def is_enemy(own, other):
    return own % 2 != other % 2

@dataclass(frozen=True)
class Sample:
    frame: int
    pos: Vec3


def velocity(old, new):
    dt = new.frame - old.frame
    delta = new.pos - old.pos
    if not 0 < dt <= 15 or delta.norm() > min(4000, 250*dt):
        return None
    return delta.scaled(60/dt)


def closest_approach(r, u, horizon=0.75):
    """Horizontal closest approach; return time, horizontal and vertical separation."""
    uu = u.x*u.x + u.z*u.z
    t = max(0., min(horizon, -(r.x*u.x+r.z*u.z)/uu)) if uu > 1e-9 else 0.
    p = r + u.scaled(t)
    return t, p.horizontal_norm(), abs(p.y)


class OpponentTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = {}
        self.own = None
        self.last_frame = None

    def sample(self, backend, state):
        frame = state.race_frame
        if self.last_frame is not None and frame < self.last_frame:
            self.reset()
        if frame == self.last_frame:
            return []
        self.last_frame = frame
        own = Sample(frame, state.position)
        own_v = velocity(self.own, own) if self.own and not state.is_respawning else None
        self.own = None if state.is_respawning else own
        slots = [s for s in range(12) if is_enemy(state.slot,s)]
        requests = [ResourceRequest(n,s) for s in slots for n in NAMES]
        try:
            results = backend.get_many(requests)
        except GameManagerError:
            self.history.clear()
            return []
        if len(results) != len(requests):
            self.history.clear()
            return []
        observations = []
        for i, slot in enumerate(slots):
            group = results[i*len(NAMES):(i+1)*len(NAMES)]
            try:
                if not all(v.success for v in group[:-1]): raise ValueError()
                f,x,y,z,rank,pre,oob = [float(v.value) for v in group[:-1]]
                if not all(math.isfinite(v) for v in (f,x,y,z,rank,pre,oob)): raise ValueError()
                if not f.is_integer() or abs(f-frame)>3 or not rank.is_integer() or not 1<=rank<=12 or pre!=0 or oob!=0 or max(abs(x),abs(y),abs(z))>1e7: raise ValueError()
                new = Sample(int(f),Vec3(x,y,z))
            except (ValueError, TypeError, OverflowError):
                self.history.pop(slot,None)
                continue
            old = self.history.get(slot)
            v = velocity(old,new) if old else None
            self.history[slot] = new
            row = {'slot':slot,'frame':int(f),'position':new.pos.as_tuple(),'velocity':v.as_tuple() if v else None,'distance':(new.pos-own.pos).norm()}
            try:
                progress = float(group[-1].value) if group[-1].success else None
                if progress is not None and math.isfinite(progress) and -1 <= progress <= 12:
                    row['race_completion'] = progress
            except (ValueError, TypeError, OverflowError):
                pass
            if v is not None and own_v is not None:
                # Align positions to own game frame before predicting.
                r = new.pos + v.scaled((frame-f)/60) - own.pos
                t,d,h = closest_approach(r,v-own_v)
                row.update(tca=t, separation=d, vertical=h, candidate=d<400 and h<250 and abs(r.y)<250)
            observations.append(row)
        return observations
