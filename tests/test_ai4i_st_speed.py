from types import SimpleNamespace
import pytest
from ai_kart_wii.items.st_speed import (st_multiplier, inked_byte, expected_speed,
    unexplained_loss, BulletTracker, speed_diagnostics)

@pytest.mark.parametrize('gap,mult',[(0,1.04),(5999,1.04),(6000,1.05),(12000,1.06),(25000,1.10),(45000,1.10)])
def test_st_thresholds(gap,mult):
    assert st_multiplier(gap)==mult

def test_ink_byte_and_reward_diagnostic():
    assert inked_byte(0x0100)==1
    assert inked_byte(1)==0
    assert inked_byte(-1)==255
    assert inked_byte(None) is None
    assert expected_speed(1,50000)==64
    assert expected_speed(0,leader=True)==pytest.approx(82.4)
    assert expected_speed(0) is None
    assert unexplained_loss(88,68,88,68)==0
    assert unexplained_loss(88,53,88,68)==15

def state(frame,speed): return SimpleNamespace(slot=0,race_frame=frame,speed=speed)

def test_bullet_control():
    t=BulletTracker()
    assert not t.observe(state(10,120),1).suppress
    assert t.observe(state(11,145),1).suppress
    for _ in range(10): assert not t.observe(state(11,145),1).active
    assert t.observe(state(17,145),1).active
    assert t.observe(state(19,90),1).suppress
    assert t.observe(state(25,90),1).ended
    assert not t.observe(state(26,90),1).suppress

def test_bullet_reset():
    t=BulletTracker()
    t.observe(state(10,145),1)
    assert t.observe(state(16,145),1).active
    assert not t.observe(state(17,145),1,False).suppress
    assert not t.observe(state(20,145),2).active

def test_diagnostics():
    s=SimpleNamespace(race_position=2,raw={'BlooperCharacterInkTimer':256,'STLegacyBlooperMultiplier0':.8,'STLeaderGap':30000})
    assert speed_diagnostics(s)[5]==64
