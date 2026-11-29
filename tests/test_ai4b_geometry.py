from dataclasses import replace
from types import SimpleNamespace as NS
import math
import pytest
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.interface import PathGroup,PathPoint,CollisionHit
from ai_kart_wii.map.navigation3d import SpatialNavigator
from ai_kart_wii.testing.fake_track import make_oval_track
from ai_kart_wii.agent.qlearning import QLearner,ACTIONS
from ai_kart_wii.control.actions import DrivingAction,ControlScheme
from ai_kart_wii.runtime.training_stats import AttemptStats
from test_ai1f_navigation import state

class Collision:
    def query(self,p): return CollisionHit(0,height=p.y,normal=Vec3(0,1,0))
    def raycast(self,o,d,l): return (500.,CollisionHit(0)) if d.y<-.5 else None

def make_track(pts):
    return replace(make_oval_track(),enemy_paths=(PathGroup(0,tuple(PathPoint(Vec3(*p)) for p in pts)),),collision=Collision())

def test_stacked_routes_and_sensors():
    track=make_track([(0,0,0),(0,0,4000),(0,4000,4000),(0,4000,0),(0,4000,-4000)])
    n=SpatialNavigator(track,closed=False)
    h=n.hint(replace(state(0,2000),position=Vec3(0,4000,2000),direction=Vec3(0,0,-1)))
    assert h.nearest_index==2 and h.lateral_offset==0
    assert h.rays==(None,None,None) and h.support==(True,True,True)

def test_flat_heading_sign_and_signed_offset():
    n=SpatialNavigator(make_track([(0,0,0),(0,0,4000),(4000,0,4000)]),closed=False)
    a=n.hint(state(500,1000)); n.reset(); b=n.hint(state(-500,1000))
    assert a.signed_offset>0>b.signed_offset and a.heading_error<0<b.heading_error

def test_all_actions_no_manual_drift(tmp_path):
    q=QLearner(tmp_path/'q.json'); s=state(speed=80)
    for i in range(len(ACTIONS)):
        assert ControlScheme().to_controller(q.action(i,DrivingAction(drift=True),s)).r==0
    q.save(); original=q.path.read_bytes()
    e=QLearner(q.path,training=False); e.update('test',0,10); e.save()
    assert e.updates==0 and not e.q and q.path.read_bytes()==original
    with pytest.raises(ValueError): QLearner(tmp_path/'missing.json',training=False)

def test_stats_assisted(tmp_path):
    q=QLearner(tmp_path/'q.json'); stats=AttemptStats(tmp_path/'stats.csv'); stats.assisted=True
    stats.observe(state(speed=80),NS(route_progress=.2)); stats.observe(replace(state(speed=80),race_frame=60),NS(route_progress=.3))
    stats.write('manual_stop',q,12)
    import csv
    row=next(csv.DictReader(stats.path.open())); assert row['assisted']=='1' and row['elapsed_game_frames']=='60' and row['reason']=='manual_stop'
