"""Kart-only temporal imitation. Three RGB frames spaced 4 video frames (~67ms)."""
from collections import deque
import json
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np
from ai_kart_wii.training.vision import SIZE, LABELS, preprocess, video_for_run
from ai_kart_wii.control.actions import DrivingAction
GAP=4
MODEL_TYPE='kart_rgb3_v1'

def collect(run, stride=6, limit=2000):
    run=Path(run); meta=json.loads((run/'meta.json').read_text())
    if meta.get('source')!='dtm': raise ValueError('Expected DTM run')
    rows={}
    for line in (run/'samples.jsonl').read_text().splitlines():
        r=json.loads(line); a=(r.get('human') or {}).get('driving')
        if a and r.get('has_frame',True) and not a.get('rear_view',False): rows[int(r['i'])]=a
    eligible=[i for i in sorted(rows) if i%stride==0 and all(j in rows for j in range(i-2*GAP,i+1))]
    if not eligible: raise ValueError('No continuous temporal samples')
    if len(eligible)>limit: eligible=[eligible[j] for j in np.linspace(0,len(eligible)-1,limit,dtype=int)]
    selected=set(eligible); hist=deque(maxlen=2*GAP+1); x=[]; y=[]
    path=video_for_run(run,meta)
    # Decode and resize in FFmpeg if available. No fps filter: one output per input frame.
    exe=shutil.which('ffmpeg'); proc=None; cap=None
    try:
        if exe:
            proc=subprocess.Popen([exe,'-v','error','-threads','2','-i',str(path),'-an','-vf',f'scale={SIZE[0]}:{SIZE[1]}:flags=area','-filter_threads','1','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        else:
            cap=cv2.VideoCapture(str(path))
            if not cap.isOpened(): raise OSError(f'Cannot open {path}')
        for i in range(eligible[-1]+1):
            if proc:
                buf=proc.stdout.read(SIZE[0]*SIZE[1]*3)
                if len(buf)!=SIZE[0]*SIZE[1]*3: raise ValueError(f'Video ended at {i}')
                im=np.frombuffer(buf,dtype=np.uint8).reshape(SIZE[1],SIZE[0],3)
            else:
                ok,im=cap.read()
                if not ok: raise ValueError(f'Video ended at {i}')
            hist.append(preprocess(im))
            if i in selected:
                x.append(np.concatenate([hist[0],hist[GAP],hist[-1]]))
                y.append([float(rows[i][k]) for k in LABELS])
    finally:
        if cap: cap.release()
        if proc:
            proc.stdout.close(); proc.terminate(); proc.wait()
    return np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32)

def model():
    from ai_kart_wii.training.vision import make_model
    import torch.nn as nn
    m=make_model(); m[0]=nn.Conv2d(9,16,5,2,2); return m

def train(runs, output, epochs=5, stride=6, max_samples=4000, device='auto'):
    import torch
    import torch.nn.functional as F
    if len(runs)<1 or max_samples<40*len(runs) or epochs<1 or stride<1: raise ValueError('Invalid training settings')
    torch.manual_seed(42); torch.set_num_threads(min(4,torch.get_num_threads()))
    device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    m=model().to(device); opt=torch.optim.Adam(m.parameters(),lr=.001)
    train_x=[];train_y=[];val_x=[];val_y=[]; counts=[]
    for r in runs:
        x,y=collect(r,stride,max_samples//len(runs)); cut=int(.8*len(x)); gap=max(1,2*GAP//stride+1)
        if cut<gap+1 or len(x)-cut<1: raise ValueError('Run too short')
        train_x.append(x[:cut-gap]);train_y.append(y[:cut-gap]);val_x.append(x[cut:]);val_y.append(y[cut:]);counts.append({'run':str(r),'samples':len(x)})
    tx,ty,vx,vy=[torch.from_numpy(np.concatenate(a)) for a in (train_x,train_y,val_x,val_y)]
    weights=((1-ty[:,1:].mean(0))/ty[:,1:].mean(0).clamp(min=.01)).clamp(1,10).to(device)
    def loss(x,y):
        p=m(x.to(device)); y=y.to(device); return F.smooth_l1_loss(p[:,0].tanh(),y[:,0])+.5*F.binary_cross_entropy_with_logits(p[:,1:],y[:,1:],pos_weight=weights)
    best=float('inf'); report={}; output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(epochs):
        m.train()
        for ids in torch.randperm(len(tx)).split(64):
            opt.zero_grad(); l=loss(tx[ids],ty[ids]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl=sum(float(loss(x,y))*len(x) for x,y in zip(vx.split(64),vy.split(64)))/len(vx)
            preds=torch.cat([m(x.to(device)).cpu() for x in vx.split(64)])
            mae=float((preds[:,0].tanh()-vy[:,0]).abs().mean())
            drift=preds[:,3]>0; truth=vy[:,3]>.5
            tp=int((drift&truth).sum()); fp=int((drift&~truth).sum()); fn=int((~drift&truth).sum())
        print(f'epoch {epoch+1}: val_loss={vl:.4f} steering_MAE={mae:.4f} drift_F1={2*tp/max(1,2*tp+fp+fn):.3f}',flush=True)
        if vl<best:
            best=vl; report={'runs':counts,'train':len(tx),'validation_samples':len(vx),'validation_loss':vl,'steering_mae':mae,'drift_f1':2*tp/max(1,2*tp+fp+fn),'epoch':epoch+1,'device':device,'validation':'chronological holdout within each recording; not unseen-track validation'}
            torch.save({'model_type':MODEL_TYPE,'size':SIZE,'gap':GAP,'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()}},output)
            output.with_suffix('.json').write_text(json.dumps(report,indent=2))
    return report

class TemporalPolicy:
    def __init__(self,path):
        import torch
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(obj, dict) or obj.get('model_type')!=MODEL_TYPE or obj.get('gap')!=GAP or tuple(obj.get('size',()))!=SIZE:
            actual = obj.get('model_type', 'unversioned') if isinstance(obj, dict) else type(obj).__name__
            raise ValueError(f'Incompatible checkpoint {path}: found {actual!r}; expected {MODEL_TYPE!r} (size={SIZE}, gap={GAP}). Use kart_rgb3_provisional.pt or a model produced by train-kart, not train-imitation.')
        torch.set_num_threads(min(2,torch.get_num_threads())); self.net=model(); self.net.load_state_dict(obj['state_dict']);self.net.eval(); self.reset()
    def reset(self): self.history=deque(maxlen=30)
    def predict(self,frame):
        import torch
        now=frame.timestamp_ns/1e9; self.history.append((now,preprocess(frame.image)))
        targets=[now-2*GAP/60,now-GAP/60,now]
        if self.history[0][0]>targets[0]+.02: return None
        samples=[min(self.history,key=lambda p:abs(p[0]-t)) for t in targets]
        if any(abs(s[0]-t)>.035 for s,t in zip(samples,targets)) or len({s[0] for s in samples})!=3: return None
        with torch.no_grad(): p=self.net(torch.from_numpy(np.concatenate([s[1] for s in samples])[None]))[0].numpy()
        if not np.isfinite(p).all(): return None
        return DrivingAction(steer=float(np.tanh(p[0])),accelerate=bool(p[1]>0),brake=bool(p[2]>0),drift=bool(p[3]>0))
