from types import SimpleNamespace as NS
import pytest
from ai_kart_wii.agent.qlearning import QLearner, speed_penalty
from ai_kart_wii.items.speed_rewards import SpeedRewardWindow
from ai_kart_wii.control.actions import DrivingAction
from test_online_q import nav


def state(frame, speed=88, limit=88, ink=0, shock=0, **kwargs):
    fields=dict(race_frame=frame,speed=speed,raw={'SoftSpeedLimit':limit,'BlooperCharacterInkTimer':ink*256},shock_timer=shock,boost_types=0,star_timer=0,mega_timer=0,crush_timer=0,air_time=0,is_respawning=False)
    fields.update(kwargs)
    return NS(**fields)

@pytest.mark.parametrize('ink,shock',[(1,0),(0,300),(1,300)])
def test_external_onset(ink,shock):
    w=SpeedRewardWindow(); w.reset(state(0))
    w.observe(state(6,64,64,ink,shock)); w.observe(state(12,54,64,ink,shock))
    assert w.credit(88,54)==24
    assert speed_penalty(88,54,24)==pytest.approx(speed_penalty(64,54))

@pytest.mark.parametrize('kwargs',[{'boost_types':4},{'star_timer':20},{'mega_timer':20},{'crush_timer':20},{'air_time':1},{'is_respawning':True},{'limit':float('nan')}])
def test_ambiguous_window(kwargs):
    w=SpeedRewardWindow(); w.reset(state(0)); w.observe(state(6,**kwargs)); w.observe(state(12,64,64,1))
    assert w.credit(88,64)==0

def test_no_effect_no_credit_and_duplicate():
    w=SpeedRewardWindow(); w.reset(state(0)); w.observe(state(0,64,64,1)); w.observe(state(12,50,64))
    assert w.credit(88,50)==0

def test_expiration_and_missing_limit():
    w=SpeedRewardWindow(); w.reset(state(0)); w.observe(state(6,64,64,1)); w.observe(state(12,60,60))
    assert w.credit(88,60)==0
    w.reset(state(0,limit=None)); w.observe(state(12,64,64,1)); assert w.credit(88,64)==0

def test_q_integration_and_checkpoint(tmp_path):
    old=QLearner(tmp_path/'old.json',epsilon=0); old.save(); original=old.path.read_bytes()
    new=QLearner(tmp_path/'new.json',epsilon=0,warm_start=old.path,dynamic_speed_rewards=True)
    for q in (old,new):
        q.act(12,state(0),nav(.2),DrivingAction())
        q.act(12,state(6,64,64,1),nav(.205),DrivingAction())
        q.act(12,state(12,54,64,1),nav(.21),DrivingAction())
    assert new.updates==1 and new.last_external_speed_loss==24
    assert new.reward_sum>old.reward_sum
    new.save(); assert old.path.read_bytes()==original
    with pytest.raises(ValueError): QLearner(new.path)
    assert QLearner(new.path,dynamic_speed_rewards=True).q==new.q
    new.end(-8); assert new.last_external_speed_loss==0


def test_limit_loss_before_onset_not_credited():
    w=SpeedRewardWindow(); w.reset(state(0))
    w.observe(state(4,70,75)); w.observe(state(12,55,65,1))
    assert w.credit(88,55)==10


def test_recorded_blooper_during_shock():
    w=SpeedRewardWindow(); w.reset(state(2776,56.097,58.62584,shock=351))
    w.observe(state(2779,52.626,52.62584,1,348))
    w.observe(state(2782,45.097,45.0968,1,345))
    assert w.credit(56.097,45.097)==pytest.approx(11.)
    # Only the momentum term is adjusted; absolute low speed still matters.
    assert speed_penalty(56.097,45.097,11.)==pytest.approx(.20*(60-45.097)/60)
