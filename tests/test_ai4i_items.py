from pathlib import Path
import cv2
import numpy as np
from ai_kart_wii.items.hd import HDItems

T=Path(__file__).resolve().parents[1]/'ai_kart_wii/items/templates'
def test_confirm_and_clear():
    d=HDItems(T); name='tex1_64x64_fefa69ba11d9a9fc_5'; im=np.zeros((1057,1920,3),np.uint8)
    im[80:273,123:316]=cv2.resize(d.templates[name],(193,193))
    assert d.detect(im).held is None
    assert d.detect(im).held is None
    assert d.detect(im).held==name
    assert d.detect(np.zeros_like(im)).held is None

def test_hostile_temporal():
    d=HDItems(T); im=np.zeros((600,1000,3),np.uint8)
    cv2.circle(im,(500,330),15,(200,0,180),-1)
    assert not d.hazards(im)
    assert d.hazards(im)
    assert not d.hazards(np.zeros_like(im))
