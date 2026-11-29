from types import SimpleNamespace as NS
from ai_kart_wii.items.profiles import ProfileTracker, usable, adapt
from ai_kart_wii.control.actions import DrivingAction

def state(f, **kw):
    return NS(**(dict(slot=0,race_frame=f,star_timer=0,mega_timer=0,shock_timer=0,crush_timer=0,speed=90,air_time=0,is_respawning=False)|kw))

def test_timer_requires_countdown_and_unique_frames():
    t=ProfileTracker()
    assert t.observe(state(1,star_timer=100),1).name=='normal'
    assert t.observe(state(2,star_timer=99),1).name=='normal'
    assert t.observe(state(2,star_timer=99),1).name=='normal'
    assert t.observe(state(3,star_timer=98),1).name=='boosted'
    assert t.observe(state(4,star_timer=0),1).name=='normal'

def test_speed_profile_and_slope_guard():
    p=ProfileTracker().observe(state(1,speed=140),1)
    assert p.name=='high_speed_unknown' and p.lookahead==400
    nav=NS(surface=NS(normal=NS(y=1)),heading_error=.2)
    assert usable(p,state(1,speed=140),nav)
    assert not usable(p,state(1,speed=140,air_time=1),nav)
    nav.surface.normal.y=.1
    assert not usable(p,state(1,speed=140),nav)
    assert adapt(DrivingAction(steer=.5),p).steer==.575

def test_reset_invalid():
    t=ProfileTracker()
    for f in range(3): p=t.observe(state(f,mega_timer=100-f),1)
    assert p.name=='mega'
    assert t.observe(state(3,mega_timer=97),1,False).name=='normal'
    assert t.observe(state(4,mega_timer=96),1).name=='normal'
