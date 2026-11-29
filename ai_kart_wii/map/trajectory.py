"""Experimental short-horizon static KCL screening and opponent separation.
No game physics guarantee. Screen-independent inputs; no controller or Q ownership.
"""
from dataclasses import dataclass
import math
import time
from ai_kart_wii.geometry import Vec3, clamp, YAW_POSITIVE_IS_RIGHT

@dataclass(frozen=True)
class Forecast:
    supported: bool
    reason: str
    points: tuple = ()  # (frames ahead, world position)
    clearance: float | None = None

@dataclass(frozen=True)
class Advice:
    reason: str = 'disabled'
    baseline: Forecast | None = None
    alternative: Forecast | None = None
    steer: float | None = None

# Conservative whitelist: ordinary road, boost pad. Ramps/jumps/halfpipe excluded.
ROAD = (0, 6)


def eligible(state, surface):
    return (surface is not None and surface.surface_type in ROAD and not surface.trickable
            and surface.normal.y >= .85 and abs(state.position.y-surface.height)<=250
            and not state.air_time and not state.is_respawning and 35<=state.speed<=120
            and math.isfinite(state.yaw))


def forecast(collision, state, surface, steer, opponents=(), deadline=None):
    """18-frame arc, 3-frame increments, three footprint probes per step.
    Approximate constant speed and yaw response (-.018 rad/frame/full stick).
    """
    if not eligible(state,surface) or not hasattr(collision,'raycast'):
        return Forecast(False,'unsupported_context')
    yaw=state.yaw; p=state.position; h=surface.height; offset=p.y-h
    points=[]; minimum=math.inf
    for frame in range(3,19,3):
        if deadline is not None and time.perf_counter()>=deadline:
            return Forecast(False,"budget_exceeded",tuple(points))
        turn=(1 if YAW_POSITIVE_IS_RIGHT else -1)*.018*steer*3
        mid=yaw+turn/2; yaw+=turn
        step=Vec3(math.sin(mid)*state.speed*3,0,math.cos(mid)*state.speed*3)
        q=p+step
        # Follow the local surface height, but reject drops and steep/unknown geometry.
        ground=collision.query(Vec3(q.x,h+100,q.z),max_drop=280,above=100)
        if ground is not None and ground.trickable:
            return Forecast(False,"special_surface",tuple(points))
        if ground is None or ground.surface_type not in ROAD or ground.normal.y<.75 or abs(ground.height-h)>180:
            return Forecast(False,'center_support',tuple(points))
        right=Vec3(math.cos(yaw),0,-math.sin(yaw))
        for side in (-150,150):
            probe=q+right.scaled(side)
            g=collision.query(Vec3(probe.x,ground.height+100,probe.z),max_drop=250,above=100)
            if g is not None and g.trickable:
                return Forecast(False,"special_surface",tuple(points))
            if g is None or g.surface_type not in ROAD or g.normal.y<.75 or abs(g.height-ground.height)>120:
                return Forecast(False,'footprint_support',tuple(points))
        q=Vec3(q.x,ground.height+offset,q.z)
        for side in (-150,0,150):
            start=p+right.scaled(side)+Vec3(0,100,0)
            hit=collision.raycast(start,q-p,(q-p).norm())
            if hit and abs(hit[1].normal.y)<.65:
                return Forecast(False,'wall',tuple(points))
        p=q; h=ground.height; points.append((frame,p))
        for row in opponents:
            if row.get('velocity') is None or row['slot']%2==state.slot%2 or not -3<=state.race_frame-row['frame']<=12: continue
            # Align each opponent to this own sample and then extrapolate.
            t=(state.race_frame-row['frame']+frame)/60
            enemy=Vec3(*row['position'])+Vec3(*row['velocity']).scaled(t)
            delta=enemy-p
            if abs(delta.y)<250: minimum=min(minimum,delta.horizontal_norm())
    if deadline is not None and time.perf_counter()>=deadline:
        return Forecast(False,"budget_exceeded",tuple(points))
    return Forecast(True,'supported',tuple(points),minimum if math.isfinite(minimum) else None)


def advise(collision,state,surface,steer,max_steer,*,opponents=(),cloud=False,curve_steer=None,deadline=None):
    if not eligible(state,surface) or collision is None:
        return Advice('unsupported_context')
    original=forecast(collision,state,surface,steer,opponents if cloud else (),deadline)
    if original.reason in ("unsupported_context","special_surface","budget_exceeded"):
        return Advice(original.reason,original)
    cloud_risk=cloud and original.supported and original.clearance is not None and original.clearance<400
    if original.supported and not cloud_risk:
        return Advice('baseline_supported',original)
    candidates=[steer-.15,steer+.15,steer-.30,steer+.30]
    if curve_steer is not None: candidates.append(clamp(curve_steer,steer-.30,steer+.30))
    for candidate in sorted(set(clamp(s,-max_steer,max_steer) for s in candidates),key=lambda s:(abs(s-steer),s)):
        if abs(candidate-steer)<.001: continue
        result=forecast(collision,state,surface,candidate,opponents if cloud else (),deadline)
        if result.reason=="budget_exceeded": return Advice("budget_exceeded",original)
        if not result.supported: continue
        if cloud_risk and (result.clearance is None or result.clearance<400 or result.clearance<original.clearance+75): continue
        # Static support always wins over retention when the original path is unsafe.
        return Advice('cloud_avoidance' if original.supported else 'static_correction',original,result,candidate)
    return Advice('no_supported_alternative',original)
