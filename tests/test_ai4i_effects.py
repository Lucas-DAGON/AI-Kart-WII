from types import SimpleNamespace
from ai_kart_wii.items.effects import EffectTracker, label, LABELS
from ai_kart_wii.items.hd import VisualItems
from pathlib import Path

def state(frame=10, **kw):
    return SimpleNamespace(**(dict(slot=0,race_frame=frame,star_timer=0,mega_timer=0,shock_timer=0,crush_timer=0,boost_types=0)|kw))

def visual(key):
    return VisualItems('tex1_64x64_'+key+'_5',.97,.3)

def test_all_templates_have_candidate():
    p=Path(__file__).resolve().parents[1]/'ai_kart_wii/items/templates'
    assert {f.stem.split('_')[2] for f in p.glob('*.png')} == set(LABELS)
    assert label(None)=='unknown'

def test_activation_is_not_confirmation():
    t=EffectTracker(); v=visual('6cc1d92a974febf6')
    assert t.update(state(),v,True,1).requested=='bullet_bill'
    assert t.update(state(11),None,False,1).activation_evidence==''
    o=t.update(state(12),visual('cd25e7e91654053b'),False,1)
    assert o.activation_evidence=='confirmed_hud_change_not_consumption'
    assert o.game_controlled=='unknown'

def test_timers_independent_and_range_checked():
    o=EffectTracker().update(state(star_timer=200,mega_timer=-1,shock_timer=20,boost_types=4),None,False,1)
    assert o.timers=='star|shock' and o.invalid_timers=='mega' and o.boost_bits=='0x4'

def test_reset_and_timeout():
    t=EffectTracker(); v=visual('cd25e7e91654053b')
    t.update(state(),v,True,1)
    assert t.update(state(191),None,False,1).activation_evidence=='unconfirmed_timeout'
    t.update(state(192),v,True,1)
    assert not t.update(state(1),None,False,2).activation_evidence
    assert t.update(state(2),v,True,2,valid=False).held=='unknown'


def test_confirmed_item_names():
    assert LABELS == {'fefa69ba11d9a9fc': 'golden_mushroom', '6cc1d92a974febf6': 'bullet_bill', '42ec5433a2643fa4': 'thunder_cloud', '48aaa9a028cefa99': 'mega_mushroom', '83c0e7dde3f16e33': 'pow', '8577fc723181eba1': 'blue_shell', '096759a33d45dde0': 'fake_item_box', '3122159a28b8bc00': 'bob_omb', 'b04b0fa452e5e4f5': 'triple_fake_item_box', 'c8048a3af61581f2': 'triple_red_shell', 'cd25e7e91654053b': 'star', 'dfde75cbd9f572cb': 'blooper', 'e0d47ae354b06906': 'red_shell', 'f2b8364178f0d057': 'lightning'}
    assert label("tex1_64x64_deadbeef_5") == "unknown_custom"
