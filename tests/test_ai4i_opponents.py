from types import SimpleNamespace
import pytest
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.ipc.backend import ResourceResult
from ai_kart_wii.state.opponents import OpponentTracker, Sample, velocity, closest_approach, is_enemy


def test_parity():
    assert [i for i in range(12) if is_enemy(0,i)] == [1,3,5,7,9,11]
    assert is_enemy(1,2) and not is_enemy(1,3)


def test_closest():
    assert closest_approach(Vec3(100,0,0),Vec3(-200,0,0)) == pytest.approx((.5,0,0))
    assert closest_approach(Vec3(100,500,0),Vec3(-200,0,0)) == pytest.approx((.5,0,500))
    assert closest_approach(Vec3(100,0,0),Vec3(200,0,0)) == (0,100,0)
    assert closest_approach(Vec3(100,0,0),Vec3()) == (0,100,0)


def test_velocity_rejects_invalid_intervals():
    a=Sample(10,Vec3())
    for f,x in [(10,0),(9,0),(26,0),(13,4000)]:
        assert velocity(a,Sample(f,Vec3(x,0,0))) is None
    assert velocity(a,Sample(13,Vec3(30,0,0))) == Vec3(600,0,0)


class Backend:
    def __init__(self): self.frame=10; self.x=100; self.y=0; self.pre=0; self.requests=[]
    def get_many(self, requests):
        self.requests=requests
        values=dict(RaceFrameCounter=self.frame, PhysicsPositionX=self.x,PhysicsPositionY=self.y,PhysicsPositionZ=0,RacePosition=2,PreRespawnTimer=self.pre,SolidOutOfBoundsTimer=0,RaceCompletion=.7)
        return [ResourceResult(r.player_id==1, values[r.resource]) for r in requests]


def state(f,x=0): return SimpleNamespace(race_frame=f,position=Vec3(x,0,0),slot=0,is_respawning=False)


def test_tracker_filters_and_predicts():
    b=Backend(); t=OpponentTracker()
    assert t.sample(b,state(10))[0]['velocity'] is None
    assert {r.player_id for r in b.requests} == {1,3,5,7,9,11}
    b.frame=13; b.x=90
    r=t.sample(b,state(13,10))[0]
    assert r['candidate'] and r['tca']==pytest.approx(.2)
    assert t.sample(b,state(13,10)) == []
    b.frame=16; b.y=500; b.x=80
    assert not t.sample(b,state(16,20))[0].get('candidate',False)
    b.frame=19; b.pre=1
    assert t.sample(b,state(19)) == []
    b.frame=22; b.pre=0
    assert t.sample(b,state(22))[0]['velocity'] is None
    b.frame=1
    assert t.sample(b,state(1))[0]['velocity'] is None


def test_frame_skew_and_failed_slot():
    b=Backend(); t=OpponentTracker()
    assert t.sample(b,state(20)) == []

def test_progress_optional():
    b=Backend(); t=OpponentTracker()
    assert t.sample(b,state(10))[0]['race_completion']==.7
    old=b.get_many
    def missing(req):
        return [ResourceResult(False,None) if r.resource=='RaceCompletion' else v for r,v in zip(req,old(req))]
    b.get_many=missing; b.frame=13
    assert 'race_completion' not in t.sample(b,state(13))[0]
