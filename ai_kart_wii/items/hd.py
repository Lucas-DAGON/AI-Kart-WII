"""Calibrated TW HUD matching and experimental screen-space hazard observations."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

@dataclass(frozen=True)
class VisualItems:
    held: str | None = None
    score: float = 0.
    margin: float = 0.
    hazards: tuple = ()

class HDItems:
    def __init__(self, directory, own_team='blue'):
        self.templates={p.stem:cv2.imread(str(p)) for p in Path(directory).glob('*.png')}
        self.templates={k:v for k,v in self.templates.items() if v is not None}
        if not self.templates: raise ValueError('No HD item templates found')
        self.scaled={name:{size:cv2.resize(t,(size,size),interpolation=cv2.INTER_AREA) for size in (58,62,64,66,70)} for name,t in self.templates.items()}
        self.own_team=own_team; self.last=None; self.count=0; self.previous=()
    def detect(self,image):
        h,w=image.shape[:2]
        # Normalize to the calibration width, preserving aspect ratio.
        roi=image[int(h*.045):int(h*.29),int(w*.035):int(w*.19)]
        roi=cv2.resize(roi,None,fx=640/w,fy=640/w,interpolation=cv2.INTER_AREA)
        results=[]
        for name,template in self.templates.items():
            best=-1.
            for size in (58,62,64,66,70):
                if min(roi.shape[:2])<size: continue
                t=self.scaled[name][size]
                best=max(best,float(cv2.matchTemplate(roi,t,cv2.TM_CCOEFF_NORMED).max()))
            results.append((best,name))
        results.sort(reverse=True)
        score,name=results[0]; margin=score-(results[1][0] if len(results)>1 else -1.)
        raw=name if score>=.85 and margin>=.10 else None
        self.count=self.count+1 if raw==self.last else 1; self.last=raw
        return VisualItems(raw if self.count>=3 else None,score,margin,self.hazards(image))
    def hazards(self,image):
        # Screen-space candidates ONLY: purple scenery/nameplates can match too.
        h,w=image.shape[:2]; x0,x1=int(w*.23),int(w*.77); y0,y1=int(h*.36),int(h*.77)
        crop=cv2.resize(image[y0:y1,x0:x1],(320,180),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        lo,hi=(125,165) if self.own_team=='blue' else (95,124)
        mask=cv2.inRange(hsv,(lo,100,70),(hi,255,255))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        candidates=[]
        for c in contours:
            x,y,a,b=cv2.boundingRect(c); area=cv2.contourArea(c)
            if not (18<=area<=2500 and .45<=a/max(b,1)<=2.2 and area/(a*b)>.45): continue
            candidates.append((round((x0+(x+a/2)*(x1-x0)/320)/w,3),round((y0+(y+b/2)*(y1-y0)/180)/h,3),round(area,1)))
        stable=tuple(c for c in candidates if any(abs(c[0]-p[0])<.08 and abs(c[1]-p[1])<.08 for p in self.previous))
        self.previous=tuple(candidates)
        return stable
