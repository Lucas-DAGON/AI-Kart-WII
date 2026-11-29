from types import SimpleNamespace as S
from ai_kart_wii.items.smart import SmartItems
from ai_kart_wii.items.effects import LABELS
from ai_kart_wii.geometry import Vec3

def visual(name):
    return S(held='tex1_64x64_'+next(k for k,v in LABELS.items() if v==name)+'_5')
def state(f):
    return S(race_frame=f,slot=0,race_completion=0.5,boost_types=0,star_timer=0,mega_timer=0,position=Vec3(0,0,0),direction=Vec3(0,0,1))
def tick(p,f,name,bullet=False,safe=True,valid=True,opponents=()):
    return p.tick(state(f),1,visual(name),valid=valid,bullet=bullet,safe=safe,opponents=opponents)
def test_triple_bullet_reactivation():
    p=SmartItems(); assert tick(p,1,'bullet_bill').pulse
    assert not tick(p,10,'bullet_bill',True).pulse
    assert tick(p,91,'bullet_bill',True).pulse
    assert tick(p,181,'bullet_bill',True).pulse

def test_bullet_waste_and_offense():
    for item in ('star','golden_mushroom'):
        assert not tick(SmartItems(),1,item,True).pulse
    assert tick(SmartItems(),1,'lightning',True).pulse

def test_safety_and_target():
    assert not tick(SmartItems(),1,'golden_mushroom',safe=False).pulse
    assert not tick(SmartItems(),1,'bullet_bill',valid=False).pulse
    p=SmartItems(); assert not tick(p,1,'red_shell').pulse
    assert tick(p,2,'red_shell',opponents=[{'slot':3,'position':[0,0,1000],'race_completion':0.6}]).target==3

def test_long_boost():
    p=SmartItems(); s=state(1); s.boost_types=4
    assert not p.tick(s,1,visual('golden_mushroom'),valid=True,bullet=False,safe=True).pulse

def test_old_capture_not_retriggered():
    p=SmartItems(); v=visual('bullet_bill')
    assert p.tick(state(1),1,v,valid=True,bullet=False,safe=True).pulse
    assert not p.tick(state(100),1,v,valid=True,bullet=True,safe=True).pulse

def test_interlock_preserves_cooldown_and_capture():
    p=SmartItems(); assert tick(p,1,'bullet_bill').pulse
    assert not tick(p,10,'bullet_bill',True,valid=False).pulse
    assert not tick(p,15,'bullet_bill',True).pulse
    assert tick(p,91,'bullet_bill',True).pulse

def test_progress_not_distance_and_bomb_disposal():
    rows=[{'slot':1,'race_completion':.4,'position':[0,0,500]},
          {'slot':3,'race_completion':1.2,'position':[0,900,-20000]},
          {'slot':2,'race_completion':.7,'position':[0,0,500]}]
    assert tick(SmartItems(),1,'triple_red_shell',opponents=rows).target==3
    assert not tick(SmartItems(),1,'red_shell',opponents=rows[:1]).pulse
    d=tick(SmartItems(),1,'bob_omb'); assert d.pulse and d.reason=='discard_bob_omb'
    assert tick(SmartItems(),1,'bob_omb',opponents=rows).target==1


def test_manual_cloud_one_pulse_then_retention():
    p=SmartItems()
    assert tick(p,1,'thunder_cloud',safe=False).reason=='activate_thunder_cloud'
    assert tick(p,5,'thunder_cloud').pulse
    assert not tick(p,9,'thunder_cloud').pulse
    assert tick(p,500,'thunder_cloud').reason=='retain_cloud'
    assert not tick(p,501,'thunder_cloud',valid=False).pulse
    assert tick(p,502,'thunder_cloud').reason=='retain_cloud'
    assert tick(p,503,'lightning').pulse
    assert tick(p,563,'thunder_cloud').reason=='activate_thunder_cloud'


def test_cloud_rearm_after_sustained_fresh_absence():
    p=SmartItems(); assert tick(p,1,'thunder_cloud',bullet=True).pulse
    def empty(f):
        return p.tick(state(f),1,S(held=None),valid=True,bullet=False,safe=True)
    empty(10); empty(20)
    assert tick(p,30,'thunder_cloud').reason=='retain_cloud'
    for f in range(40,231,10): empty(f)
    assert tick(p,240,'thunder_cloud').reason=='activate_thunder_cloud'


def test_cloud_capture_outage_is_not_new_item():
    p=SmartItems(); assert tick(p,1,'thunder_cloud').pulse
    for f in (20,250,500):
        assert not p.tick(state(f),1,None,valid=True,bullet=False,safe=True).pulse
    assert tick(p,510,'thunder_cloud').reason=='retain_cloud'
    assert tick(p,1,'thunder_cloud').reason=='activate_thunder_cloud'
