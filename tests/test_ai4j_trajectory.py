from dataclasses import replace
import time
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.interface import CollisionHit, PathGroup, PathPoint
from ai_kart_wii.map.collision import TriangleCollision
from ai_kart_wii.map.trajectory import forecast, advise
from ai_kart_wii.map.navigation3d import SpatialNavigator
from ai_kart_wii.testing.fake_track import make_oval_track
from test_ai1f_navigation import state


def road(lo=-3000,hi=3000,flag=0):
    return TriangleCollision([[(lo,0,-3000),(hi,0,-3000),(hi,0,3000)],[(lo,0,-3000),(hi,0,3000),(lo,0,3000)]],[(0,1,0)]*2,[flag]*2)


def test_supported_baseline_and_steering_sign():
    s=state(speed=80); c=road(); hit=c.query(s.position)
    a=advise(c,s,hit,0,.75)
    assert a.reason=='baseline_supported' and a.steer is None
    assert abs(a.baseline.points[-1][1].z-1440)<1e-6
    assert forecast(c,s,hit,.5).points[-1][1].x<0
    assert forecast(c,s,hit,-.5).points[-1][1].x>0


def test_bounded_edge_correction_and_static_priority():
    s=state(speed=100); c=road(lo=-225); hit=c.query(s.position)
    # Original +.5 crosses left edge; +.2 should be less aggressive, but may still fail footprint.
    a=advise(c,s,hit,.3,.75)
    assert a.reason=='static_correction' and a.alternative.supported
    assert 0<=.3-a.steer<=.30+1e-9
    e={'slot':1,'frame':0,'position':(0,0,800),'velocity':(0,0,0)}
    b=advise(c,s,hit,.3,.75,cloud=True,opponents=[e])
    assert b.reason=='static_correction' and b.alternative.supported


def test_cloud_avoidance_requires_safe_improvement():
    s=state(speed=100); c=road(); hit=c.query(s.position)
    # Target 390 units to left at end, with a slight opposite steering correction able to clear it.
    e={'slot':1,'frame':0,'position':(-390,0,1800),'velocity':(0,0,0)}
    a=advise(c,s,hit,0,.75,cloud=True,opponents=[e])
    assert a.reason=='cloud_avoidance' and a.steer<0
    assert a.alternative.clearance>=400 and a.alternative.clearance>=a.baseline.clearance+75
    narrow=road(-160,160)
    b=advise(narrow,s,narrow.query(s.position),0,.75,cloud=True,opponents=[e])
    assert b.reason=='no_supported_alternative' and b.steer is None


def test_cloud_filters_stale_allies_and_vertical():
    s=state(speed=100); c=road(); hit=c.query(s.position)
    base={'slot':1,'frame':0,'position':(0,0,900),'velocity':(0,0,0)}
    for e in (dict(base,slot=2),dict(base,frame=-20),dict(base,position=(0,1000,900)),dict(base,velocity=None)):
        assert advise(c,s,hit,0,.75,cloud=True,opponents=[e]).reason=='baseline_supported'
    assert advise(c,s,hit,0,.75,cloud=False,opponents=[base]).reason=='baseline_supported'


def test_excluded_conditions_budget_and_no_alternative():
    s=state(speed=80); c=road(); hit=c.query(s.position)
    for v in (replace(s,air_time=1),replace(s,pre_respawn_timer=1),replace(s,speed=145),replace(s,speed=10)):
        assert advise(c,v,hit,0,.75).reason=='unsupported_context'
    assert advise(c,s,CollisionHit(7),0,.75).reason=='unsupported_context'
    assert advise(c,s,hit,0,.75,deadline=time.perf_counter()-1).reason=='budget_exceeded'
    narrow=road(-80,80)
    assert advise(narrow,s,narrow.query(s.position),0,.75).steer is None


def test_curve_candidate_does_not_mutate_navigation():
    track=replace(make_oval_track(),enemy_paths=(PathGroup(0,(PathPoint(Vec3(0,0,0)),PathPoint(Vec3(0,0,800)),PathPoint(Vec3(800,0,800)),PathPoint(Vec3(3000,0,800)))),))
    n=SpatialNavigator(track,closed=False); s=state(z=100,speed=80)
    hint=n.hint(s); before=n._last_index
    assert abs(n.short_curve_steer(s,hint))<1
    assert n._last_index==before
