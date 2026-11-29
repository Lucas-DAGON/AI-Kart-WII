from ai_kart_wii.agent.qlearning import speed_penalty
from ai_kart_wii.runtime.race_cycle import TrickTimer

def test_speed_penalty():
    assert speed_penalty(80,80)==0
    assert speed_penalty(80,78)==0
    assert speed_penalty(100,10)>speed_penalty(100,50)>0
    assert speed_penalty(0,0)>0
    assert speed_penalty(0,80)==0

def test_ramp_trick():
    t=TrickTimer()
    assert not t.tick(10,0,7,90)
    assert t.tick(11,1,None,90)
    assert t.tick(18,8,None,90)
    assert not t.tick(19,9,None,90)
    assert not t.tick(100,90,None,90)
    assert not t.tick(101,0,0,90)
    assert not t.tick(102,1,None,90)
    t.reset(); assert not t.tick(0,1,None,90)

def test_trickable_raw_flag():
    from ai_kart_wii.map.interface import CollisionHit
    assert CollisionHit(0,raw_flags=0x2000).trickable
    assert CollisionHit(0x13).trickable
    assert not CollisionHit(0).trickable
    t=TrickTimer(); assert not t.tick(100,0,0,80,True)
    assert t.tick(101,1,None,80)

def test_reward_transition_speed_loss(tmp_path):
    from ai_kart_wii.agent.qlearning import QLearner
    from ai_kart_wii.control.actions import DrivingAction
    from test_online_q import state,nav
    fast=QLearner(tmp_path/'fast.json',epsilon=0); slow=QLearner(tmp_path/'slow.json',epsilon=0)
    for q in (fast,slow): q.act(12,state(0,100),nav(.2),DrivingAction())
    fast.act(12,state(12,100),nav(.21),DrivingAction()); slow.act(12,state(12,10),nav(.21),DrivingAction())
    assert fast.reward_sum>slow.reward_sum

def test_shadow_capture_worker(tmp_path):
    from ai_kart_wii.capture.shadow import ShadowCapture
    from ai_kart_wii.capture.source import SyntheticFrameSource
    import time
    w=ShadowCapture(lambda:SyntheticFrameSource(32,24),None,tmp_path)
    w.note(200,10); w.start()
    try:
        end=time.monotonic()+2
        while not list(tmp_path.glob('*.jpg')) and time.monotonic()<end: time.sleep(.02)
        assert list(tmp_path.glob('frame_200_*.jpg'))
        assert w.latest_prediction() is None
    finally: w.close()

def test_startup_position_change_and_straight_approach():
    from ai_kart_wii.runtime.race_cycle import CountdownStart
    from test_race_cycle import sample
    c=CountdownStart(0,sample(0))
    assert c.tick(.2,sample(1,z=.1),144,145)[0]=='waiting'
    assert c.tick(.4,sample(2,z=5000,speed=90),144,145)[0]=='waiting'
    assert c.tick(.6,sample(3,z=5002),144,145)[0]=='waiting'
    assert c.tick(.8,sample(6,z=5035,speed=20),144,145)[0]=='waiting'
    status,pad=c.tick(.85,sample(9,z=5070,speed=20),144,145)
    assert status=='approach' and pad.buttons=={'A'} and pad.stick_x==0
    assert c.tick(1.,sample(18,z=5200,speed=30),0,145)[0]=='ready'


def test_startup_duplicate_samples_vertical_motion_and_reverse():
    from ai_kart_wii.runtime.race_cycle import CountdownStart
    from test_race_cycle import sample
    from ai_kart_wii.geometry import Vec3
    c=CountdownStart(0,sample(0))
    for f in range(1,10):
        s=sample(f,speed=20); s.position=Vec3(0,f*30,0)
        assert c.tick(f*.1,s,144,145)[0]=='waiting'
    for f in range(10,15):
        s=sample(f,z=-f*30,speed=20); s.direction=Vec3(0,0,1)
        assert c.tick(f*.1,s,144,145)[0]=='waiting'
    s=sample(15,z=100,speed=20)
    for i in range(10): assert c.tick(1.5+i*.01,s,144,145)[0]=='waiting'

def test_warm_start_keeps_old_table(tmp_path):
    import json
    from ai_kart_wii.agent.qlearning import QLearner,ACTIONS
    old=tmp_path/'old.json'; new=tmp_path/'new.json'
    old.write_text(json.dumps({'schema':'geometry-auto-q-v2','actions':ACTIONS,'q':{'state':[1.]*len(ACTIONS)},'updates':100,'episodes':5}))
    original=old.read_bytes()
    q=QLearner(new,warm_start=old); assert q.q['state']==[1.]*len(ACTIONS) and q.updates==q.episodes==0
    q.save(); assert old.read_bytes()==original
    assert QLearner(new).q==q.q
