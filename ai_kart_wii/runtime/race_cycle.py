"""Race lifecycle helpers for AI4c. No policy or platform dependencies."""
import math
from ai_kart_wii.control.actions import ControllerAction

class LapBoundary:
    """Require game lap advancement and a return to the start of the closed route.

    ENPT index is the flattened route segment, not the ENPH group ID.
    A projection wrap alone is not proof of a valid lap.
    """
    def __init__(self):
        self.reset()
    def reset(self):
        self.saw_first=False
        self.saw_end=False
    def observe(self, lap, index, count, progress):
        if lap == 1:
            self.saw_first=True
            if progress >= .80 and index >= count* .75:
                self.saw_end=True
        if self.saw_first and self.saw_end and lap == 2 and index <= 2 and progress <= .08:
            self.reset()
            return True
        return False

class CountdownStart:
    """Conservative A pulses until sustained horizontal driving is verified."""
    def __init__(self, now, state):
        self.start=now
        self.origin=state.position.as_tuple()
        self.previous=self.origin
        self.frame=state.race_frame
        self.moving=False
        self.motion_samples=0
        self.motion_frame=None
        self.pulse_start=None
        self.release_start=now
        self.release_frame=self.frame
    def tick(self, now, state, route_index=None, route_count=None):
        neutral=ControllerAction()
        gas=ControllerAction(buttons=frozenset({'A'}))
        if now-self.start > 30:
            return 'failed', neutral
        pos=state.position.as_tuple()
        if state.is_respawning or not all(math.isfinite(v) for v in (*pos,state.speed)):
            self.pulse_start=None; self.release_start=now; self.release_frame=state.race_frame
            self.motion_samples=0; self.motion_frame=None; self.moving=False
            self.origin=self.previous=pos; self.frame=state.race_frame
            return 'waiting', neutral
        if state.race_frame != self.frame:
            dx,dz=pos[0]-self.previous[0],pos[2]-self.previous[2]
            distance=math.hypot(dx,dz)
            reset=state.race_frame<self.frame or math.dist(pos,self.previous)>4000 or not math.isfinite(distance)
            direction=getattr(state,'direction',None)
            forward=direction is None or dx*direction.x+dz*direction.z>0
            if reset:
                self.origin=pos; self.motion_samples=0; self.motion_frame=None; self.moving=False
                self.pulse_start=None; self.release_start=now; self.release_frame=state.race_frame
            elif not self.moving:
                if distance>=2 and state.speed>=3 and forward:
                    if self.motion_samples==0: self.motion_frame=self.frame
                    self.motion_samples+=1
                    if (self.motion_samples>=2 and state.race_frame-self.motion_frame>=2
                            and math.hypot(pos[0]-self.origin[0],pos[2]-self.origin[2])>=5):
                        self.moving=True
                else:
                    self.motion_samples=0; self.motion_frame=None; self.origin=pos
            self.previous=pos; self.frame=state.race_frame
        if self.moving:
            if route_index is None or route_count is None or route_index>=route_count-2:
                return 'approach', gas
            return 'ready', gas
        # Use explicit press/release phases: no modulo timer that can skip a release.
        if self.pulse_start is not None:
            t,f=self.pulse_start
            if now-t>=.065 or state.race_frame-f>=4:
                self.pulse_start=None; self.release_start=now; self.release_frame=state.race_frame
                return 'waiting',neutral
            return 'waiting',gas
        if now-self.release_start>=.50 and state.race_frame-self.release_frame>=24:
            self.pulse_start=(now,state.race_frame)
            return 'waiting',gas
        return 'waiting',neutral

class TrickTimer:
    """One short D-pad pulse per identified launch, not per airborne frame."""
    RAMP_TYPES=frozenset((7,8,0x13))  # boost ramp, jump pad; verify in real KCL
    def __init__(self): self.reset()
    def reset(self):
        self.last_ramp=None; self.last_pulse=-10000; self.until=-1; self.airborne=False
    def tick(self, frame, air_time, surface_type, speed, trickable=False):
        if (surface_type in self.RAMP_TYPES or trickable) and air_time<=0:
            self.last_ramp=frame
        airborne=air_time>0
        recent=self.last_ramp is not None and 0<=frame-self.last_ramp<=30
        if airborne and not self.airborne and recent and speed>20 and frame-self.last_pulse>=45:
            self.last_pulse=frame; self.until=frame+8; self.last_ramp=None
        self.airborne=airborne
        return frame<self.until

class ItemTimer:
    def __init__(self):
        self.reset()
    def reset(self):
        self.due=None; self.until=None
    def tick(self, frame):
        if self.due is None:
            self.due=frame+300
        if frame>=self.due:
            self.due=frame+300; self.until=frame+8
        return self.until is not None and frame<self.until
    def suspend(self):
        self.until=None
