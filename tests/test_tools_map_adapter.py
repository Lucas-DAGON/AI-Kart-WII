import struct
from types import SimpleNamespace
from ai_kart_wii.map.gamemanager_tools import convert_course

class FakeKmp:
    def __init__(self, sections): self.sections = sections
    def FindSection(self, key):
        return SimpleNamespace(Entries=self.sections[key]) if key in self.sections else None

def test_course_adapts_to_python_track():
    p0=struct.pack('>ffff', 1.,2.,3.,4.)+b'\0'*4
    p1=struct.pack('>ffff', 5.,6.,7.,8.)+b'\0'*4
    grp=bytes([0,2,255,255,255,255,255,255,0,255,255,255,255,255,0,0])
    course=SimpleNamespace(Kmp=FakeKmp({'STGI': [bytes([8])+bytes(11)], 'ENPT':[p0,p1], 'ENPH':[grp], 'ITPT':[], 'ITPH':[]}), Checkpoints=SimpleNamespace(Checkpoints=[SimpleNamespace(Index=0,LeftX=0,LeftZ=1,RightX=2,RightZ=3,Type=255)]))
    track=convert_course(course, 25, 'Ghost Valley')
    assert track.lap_count==8
    assert track.enemy_paths[0].points[1].position.z==7
    assert track.checkpoints[0].right==(2,3)
    assert track.collision is None

def test_invalid_laps_rejected():
    import pytest
    c=SimpleNamespace(Kmp=FakeKmp({'STGI':[bytes(12)]}),Checkpoints=SimpleNamespace(Checkpoints=[]))
    with pytest.raises(ValueError,match='lap'):
        convert_course(c,0,'invalid')
