"""Experimental surface-relative navigation, separate from the 2D baseline."""
from dataclasses import dataclass, replace
import math
import numpy as np
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.navigation import Navigator, NavHint

@dataclass(frozen=True, slots=True)
class SpatialHint(NavHint):
    signed_offset: float = 0.
    height_error: float = 0.
    rays: tuple = ()
    support: tuple = ()
    planner_angle: float | None = None
    planner_scores: tuple = ()


def unit(v):
    length=np.linalg.norm(v)
    return v/length if length>1e-8 else None

class SpatialNavigator(Navigator):
    def __init__(self, track, geometry_first=False, **kwargs):
        super().__init__(track, **kwargs)
        self.geometry_first=geometry_first
        self._a=self.route if self.closed else self.route[:-1]
        self._delta=(np.roll(self.route,-1,axis=0) if self.closed else self.route[1:])-self._a
        self._len2=np.sum(self._delta**2,axis=1)
        self._lengths=np.sqrt(self._len2)
        self._cum=np.r_[0.,np.cumsum(self._lengths)]
        self._total=float(self._cum[-1])

    def short_curve_steer(self, state, hint):
        """Alternative shorter lookahead, without changing route state or Q indices."""
        along=hint.route_progress*self._total
        distance=max(400., min(800.,hint.lookahead_distance*.35))
        s=(along+distance)%self._total if self.closed else min(along+distance,self._total)
        j=min(int(np.searchsorted(self._cum,s,side='right')-1),len(self._lengths)-1)
        target=self._a[j]+self._delta[j]*((s-self._cum[j])/max(self._lengths[j],1e-9))
        delta=target-np.asarray(state.position.as_tuple())
        d=np.asarray(state.direction.as_tuple())
        error=math.atan2(d[2]*delta[0]-d[0]*delta[2],d[0]*delta[0]+d[2]*delta[2])
        from ai_kart_wii.geometry import YAW_POSITIVE_IS_RIGHT, clamp
        return clamp((1 if YAW_POSITIVE_IS_RIGHT else -1)*error*3.2,-1.,1.)

    def hint(self,state,speed_scale=0.):
        p=np.asarray(state.position.as_tuple()); d=np.asarray(state.direction.as_tuple())
        if self._last_lap is not None and state.lap<self._last_lap: self.reset()
        self._last_lap=state.lap
        i,t,offset=self._nearest(p); self._last_index=i
        closest=self._a[i]+t*self._delta[i]
        along=self._cum[i]+t*self._lengths[i]
        look=max(self.min_lookahead,min(self.max_lookahead,self.min_lookahead+max(0.,state.speed)*self.speed_lookahead+max(0.,speed_scale)))
        s=(along+look)%self._total if self.closed else min(along+look,self._total)
        j=min(int(np.searchsorted(self._cum,s,side='right')-1),len(self._lengths)-1)
        target=self._a[j]+self._delta[j]*((s-self._cum[j])/max(self._lengths[j],1e-9))
        collision=self.track.collision
        surface=collision.query(state.position) if collision else None
        # A downward hit far below the kart is not evidence of its current contact plane.
        if surface and abs(state.position.y-surface.height)>500: surface=None
        n=unit(np.asarray(surface.normal.as_tuple())) if surface else np.array([0.,1.,0.])
        if n is None: n=np.array([0.,1.,0.])
        def tangent(v): return unit(v-n*np.dot(v,n))
        f=tangent(d); goal=tangent(target-p); route=tangent(self._delta[i])
        if f is None: f=tangent(np.array([d[0],0.,d[2]]))
        if f is None: f=route
        if f is None: f=np.array([0.,0.,1.])
        if goal is None: goal=route if route is not None else f
        right=unit(np.cross(n,f)); error=math.atan2(float(np.dot(n,np.cross(f,goal))),float(np.dot(f,goal)))
        route_right=unit(np.cross(n,route)) if route is not None else right
        signed=float(np.dot(p-closest,route_right)) if route_right is not None else 0.
        rays=[]; support=[]; scores=[]; planner_angle=None
        # Preserve the proven surface-relative reference on steep slopes and airborne sections.
        use_fan=self.geometry_first and surface is not None and n[1]>=.75 and not state.air_time
        if collision and hasattr(collision,'raycast') and right is not None:
            origin=p+n*120
            angles=range(-80,81,20) if use_fan else (-45,0,45)
            # Use the route tangent, not the vector pointing back toward its center.
            tangent_goal=tangent(self._delta[j])
            for angle in angles:
                a=math.radians(angle); direction=f*math.cos(a)+right*math.sin(a)
                hit=collision.raycast(Vec3(*origin),Vec3(*direction),2500)
                rays.append(None if hit is None else float(hit[0]))
                probe=origin+direction*1000
                ground=collision.raycast(Vec3(*probe),Vec3(*(-n)),1000)
                support.append(ground is not None)
                if use_fan:
                    # Only recognized road/boost/ramp types count as positive support.
                    # Unknown types are not assumed to be safe; no confident candidate => fallback.
                    supported=ground is not None and ground[1].surface_type in (0,6,7,8,0x13) and ground[1].normal.y>=.35 and ground[0]<=450
                    support[-1]=supported
                    clearance=2500. if hit is None else float(hit[0])
                    # A second, farther support sample reduces short-edge false positives.
                    far=collision.raycast(Vec3(*(origin+direction*min(2000.,look))),Vec3(*(-n)),1000)
                    far_ok=far is not None and far[1].surface_type in (0,6,7,8,0x13) and far[1].normal.y>=.35 and far[0]<=450
                    forward=float(np.dot(direction,tangent_goal)) if tangent_goal is not None else float(np.dot(direction,f))
                    score=(1.5*clearance/2500.+.8*float(far_ok)+.65*forward-.45*abs(a)) if supported and clearance>=700 and forward>0.1 else None
                    scores.append(score)
            if use_fan and any(v is not None for v in scores):
                best=max((k for k,v in enumerate(scores) if v is not None),key=lambda k:scores[k])
                planner_angle=math.radians(angles[best])
                # Heading-error sign is opposite the calibrated stick sign.
                error=-planner_angle
        return SpatialHint(i,Vec3(*target),error,float(np.linalg.norm(target-p)),offset,float(along/self._total),surface,j,look,signed,float(p[1]-closest[1]),tuple(rays),tuple(support),planner_angle,tuple(scores))
