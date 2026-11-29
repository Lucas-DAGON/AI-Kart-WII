from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from ai_kart_wii.agent.qlearning import QLearner
from ai_kart_wii.control.actions import DrivingAction
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.interface import CollisionHit
from ai_kart_wii.map.navigation3d import SpatialNavigator
from test_ai4b_geometry import make_track
from test_ai1f_navigation import state
from test_online_q import state as qstate, nav

class Road:
    def query(self,p): return CollisionHit(0,height=p.y,normal=Vec3(0,1,0))
    def raycast(self,o,d,l):
        return (120.,CollisionHit(0)) if d.y<-.5 else None

class WallAhead(Road):
    def raycast(self,o,d,l):
        if d.y<-.5: return super().raycast(o,d,l)
        if d.x<.3: return (200.,CollisionHit(12))
        return None

class UnknownRoad(Road):
    def raycast(self,o,d,l): return (120.,CollisionHit(31)) if d.y<-.5 else None

class Steep(Road):
    def query(self,p): return CollisionHit(0,height=p.y,normal=Vec3(.98,.2,0))

def hint(collision,enabled=True):
    t=replace(make_track([(0,0,0),(0,0,6000),(0,0,12000)]),collision=collision)
    n=SpatialNavigator(t,closed=False,geometry_first=enabled)
    return n.hint(state(800,1000))

def test_clear_road_does_not_seek_centerline():
    h=hint(Road()); old=hint(Road(),False)
    assert h.planner_angle==0 and h.heading_error==0 and old.heading_error!=0
    assert len(h.rays)==len(h.planner_scores)==9
    assert h.lateral_offset==old.lateral_offset and h.route_progress==old.route_progress

def test_wall_selects_right_with_calibrated_sign():
    h=hint(WallAhead()); assert h.planner_angle>0 and h.heading_error<0

def test_unrecognized_support_and_steep_fallback():
    h=hint(UnknownRoad()); assert h.planner_angle is None and all(s is None for s in h.planner_scores)
    h=hint(Steep()); assert h.planner_angle is None and len(h.rays)==3

def test_no_distance_reward_or_baseline_braking(tmp_path):
    q=QLearner(tmp_path/'new.json',epsilon=0,geometry_first=True)
    b=DrivingAction(steer=.3,accelerate=False,brake=True)
    n=nav(.2); n.lateral_offset=9000
    a=q.act(12,qstate(),n,b); assert a.accelerate and not a.brake
    n=nav(.21); n.lateral_offset=9000
    q.act(12,qstate(12),n,b)
    assert q.reward_sum==pytest.approx(.98)
    q.save()
    with pytest.raises(ValueError): QLearner(q.path)
    assert QLearner(q.path,geometry_first=True).q==q.q
