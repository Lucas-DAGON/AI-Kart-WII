from dataclasses import replace
import pytest
from ai_kart_wii.map.navigation import override_branch, flatten_main_route
from ai_kart_wii.map.interface import PathGroup, PathPoint
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.testing.fake_track import make_oval_track
from ai_kart_wii.agent.qlearning import QLearner

def test_branch():
    groups=tuple(PathGroup(i,(PathPoint(Vec3(i,0,0)),),n) for i,n in enumerate([(1,2),(3,),(3,),(0,)]))
    track=replace(make_oval_track(),enemy_paths=groups)
    assert list(flatten_main_route(track.enemy_paths)[:,0])==[0,1,3]
    alt=override_branch(track,0,2)
    assert list(flatten_main_route(alt.enemy_paths)[:,0])==[0,2,3]
    assert track.enemy_paths==groups
    with pytest.raises(ValueError): override_branch(track,0,3)
    with pytest.raises(ValueError): override_branch(track,2,3)

def test_checkpoint_isolation(tmp_path):
    p=tmp_path/'original.json'; QLearner(p).save(); before=p.read_bytes()
    with pytest.raises(ValueError): QLearner(p,route_signature='c-3-5')
    q=tmp_path/'alt.json'; QLearner(q,route_signature='c-3-5').save()
    with pytest.raises(ValueError): QLearner(q)
    with pytest.raises(ValueError): QLearner(q,route_signature='c-3-4')
    assert QLearner(q,route_signature='c-3-5',training=False).updates==0
    assert p.read_bytes()==before
