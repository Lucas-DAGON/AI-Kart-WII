from types import SimpleNamespace as NS
from ai_kart_wii.agent.qlearning import QLearner
from ai_kart_wii.control.actions import DrivingAction,ControlScheme
from ai_kart_wii.runtime.episode import RestartEpisode

def state(frame=0,speed=80):
    return NS(race_frame=frame,speed=speed,air_time=0,drift_state=0,lap=1)
def nav(progress):
    return NS(nearest_index=0,heading_error=0.,lateral_offset=0.,surface=None,route_progress=progress)
def test_reward_and_persistence(tmp_path):
    q=QLearner(tmp_path/'q.json',epsilon=0)
    base=DrivingAction(steer=.1)
    q.act(12,state(),nav(.98),base)
    q.act(12,state(11),nav(.99),base); assert q.updates==0
    q.act(12,state(12),nav(.01),base); assert q.updates==1 and q.reward_sum>0
    q.end(-8.,episode=True)
    r=QLearner(q.path,epsilon=0)
    assert r.updates==2 and r.episodes==1 and r.q==q.q

def test_controls(tmp_path):
    q=QLearner(tmp_path/'q.json'); a=q.action(3,DrivingAction(),state())
    p=ControlScheme().to_controller(a)
    assert p.r==0 and p.stick_x<0 and 'A' in p.buttons
    assert ControlScheme().to_controller(DrivingAction(trick='up',use_item=True)).buttons >= {'DPAD_UP'}

def test_restart_sequence_and_verification():
    r=RestartEpisode(0,1,12,5000)
    assert r.tick(.2,state(5000),1,12,0,True)[1].buttons=={'START'}
    assert r.tick(1.,state(5000),1,12,0,False)[1].buttons=={'DPAD_DOWN'}
    assert r.tick(1.55,state(5000),1,12,0,False)[1].buttons=={'A'}
    assert r.tick(3.,state(5000),1,12,0,True)[0]=='waiting'
    assert r.tick(4.,state(100),2,12,0,True)[0]=='waiting'
    assert r.tick(5.,state(101),2,12,0,True)[0]=='ready'
    assert r.tick(46.,None,1,12,0,False)[0]=='failed'
    assert r.tick(3.,state(101),2,25,0,True)[0]=='failed'
