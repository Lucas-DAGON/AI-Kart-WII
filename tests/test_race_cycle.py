from types import SimpleNamespace as NS
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.runtime.race_cycle import LapBoundary, CountdownStart, ItemTimer
from ai_kart_wii.control.actions import ControlScheme, DrivingAction


def sample(frame, z=0, speed=0, lap=1, respawning=False):
    return NS(race_frame=frame, position=Vec3(0,0,z), speed=speed, lap=lap, is_respawning=respawning)


def test_only_confirmed_lap_can_restart():
    lap=LapBoundary()
    for _ in range(2000):
        assert not lap.observe(1, 25, 145, .20)
    assert not lap.observe(1, 135, 145, .91)
    assert not lap.observe(1, 144, 145, .99)
    assert not lap.observe(1, 0, 145, .0)  # projection wrap alone is insufficient
    assert lap.observe(2, 1, 145, .01)
    assert not lap.observe(2, 1, 145, .01)  # one-shot


def test_lap_counter_alone_cannot_restart_at_midcourse():
    lap=LapBoundary()
    assert not lap.observe(1, 125, 145, .86)
    assert not lap.observe(2, 40, 145, .3)
    lap.reset()
    assert not lap.observe(2, 0, 145, .0)


def test_countdown_taps_a_no_other_controls_and_waits_for_motion():
    start=CountdownStart(0., sample(100))
    assert not start.tick(.2,sample(110))[1].buttons
    assert start.tick(.5,sample(130))[1].buttons=={'A'}
    assert not start.tick(.57,sample(134))[1].buttons
    assert not start.tick(.9,sample(160))[1].buttons
    for t,f,z,speed in [(1.1,166,2,0),(1.2,172,5,0),(1.3,178,9,2)]:
        status,pad=start.tick(t,sample(f,z,speed),144,145)
        assert status=='waiting' and pad.buttons <= {'A'} and pad.stick_x==pad.stick_y==pad.l==pad.r==0
    assert start.tick(2,sample(180,40,20),144,145)[0]=='waiting'
    assert start.tick(2.05,sample(183,75,20),144,145)[0]=='approach'
    assert start.tick(2.2,sample(192,200,30),0,145)[0]=='ready'


def test_countdown_respawn_and_timeout():
    start=CountdownStart(0,sample(0))
    assert start.tick(1,sample(60,200,50,respawning=True))[0]=='waiting'
    assert start.tick(2,sample(120,400,50,respawning=True))[0]=='waiting'
    status,pad=start.tick(31,sample(130))
    assert status=='failed' and not pad.buttons


def test_items_every_five_game_seconds_and_reset():
    t=ItemTimer()
    for f in range(100,400): assert not t.tick(f)
    for f in range(400,408):
        assert ControlScheme().to_controller(DrivingAction(use_item=t.tick(f))).l==1
    for f in range(408,700): assert not t.tick(f)
    assert t.tick(700)
    t.suspend(); assert not t.tick(701)
    t.reset(); assert not t.tick(0); assert not t.tick(299); assert t.tick(300)


def test_low_speed_start_qualifies_without_high_speed_or_large_displacement():
    start=CountdownStart(0,sample(0))
    assert start.tick(.5,sample(30),144,145)[1].buttons=={'A'}
    assert start.tick(.55,sample(31,z=3,speed=3),144,145)[0]=='waiting'
    assert start.tick(.56,sample(31,z=3,speed=3),144,145)[0]=='waiting'
    status,pad=start.tick(.58,sample(32,z=6,speed=3),144,145)
    assert status=='approach' and pad.buttons=={'A'} and pad.stick_x==0
    assert start.tick(.7,sample(39,z=20,speed=8),0,145)[0]=='ready'
