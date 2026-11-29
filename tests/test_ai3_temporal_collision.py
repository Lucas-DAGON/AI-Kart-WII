import numpy as np
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.collision import TriangleCollision
from ai_kart_wii.training.temporal import model,TemporalPolicy
from ai_kart_wii.capture.frame import Frame
import pytest

def test_height_and_vertical_ray():
    q=TriangleCollision([[(0,0,0),(10,0,0),(0,0,10)],[(0,5,0),(10,5,0),(0,5,10)],[(8,0,0),(8,10,0),(8,0,10)]],[(0,1,0),(0,1,0),(-1,0,0)],[0,33,12],cell=4)
    hit=q.query(Vec3(1,10,1)); assert hit.height==5 and hit.surface_type==1 and hit.variant==1
    assert q.query(Vec3(20,10,20)) is None
    d,hit=q.raycast(Vec3(1,2,1),Vec3(1,0,0),20); assert abs(d-7)<1e-6 and hit.normal.x==-1

def test_temporal_inference(tmp_path):
    torch=pytest.importorskip('torch'); from ai_kart_wii.training.temporal import MODEL_TYPE,GAP,SIZE
    p=tmp_path/'model.pt';torch.save({'model_type':MODEL_TYPE,'gap':GAP,'size':SIZE,'state_dict':model().state_dict()},p)
    m=TemporalPolicy(p);im=np.zeros((48,64,3),np.uint8)
    assert m.predict(Frame(im,0,0)) is None
    assert m.predict(Frame(im,1,66_666_667)) is None
    assert m.predict(Frame(im,2,133_333_333)) is not None
    m.reset();assert m.predict(Frame(im,3,200_000_000)) is None
