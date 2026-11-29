"""Independent optional capture: never commands the virtual pad or Q policy."""
from collections import deque
import logging
import threading
import time
from pathlib import Path

log=logging.getLogger(__name__)

class ShadowCapture:
    def __init__(self, factory, model, output, items=False, own_team="blue"):
        self.factory=factory; self.model=model; self.output=Path(output)
        self.stop=threading.Event(); self.lock=threading.Lock()
        self.items=items; self.own_team=own_team; self.item_observation=None
        self.prediction=None; self.request=None; self.last_saved=-10000
        self.thread=threading.Thread(target=self.run,daemon=True)
    def start(self): self.thread.start()
    def note(self, frame, speed):
        with self.lock:
            if frame<self.last_saved: self.last_saved=-10000
            if speed<35 and frame-self.last_saved>=120:
                self.request=(frame,time.monotonic_ns()); self.last_saved=frame
    def latest_prediction(self):
        with self.lock:
            if self.prediction is None or time.monotonic()-self.prediction[0]>.25: return None
            return self.prediction[1]
    def latest_items(self):
        with self.lock:
            if self.item_observation is None or time.monotonic()-self.item_observation[0]>.4: return None
            return self.item_observation[1]
    def run(self):
        source=None
        try:
            source=self.factory(); policy=None; history=deque(maxlen=5)
            detector=None; next_items=0.
            if self.items:
                from ai_kart_wii.items.hd import HDItems
                detector=HDItems(Path(__file__).resolve().parents[1]/"items"/"templates",self.own_team)
            if self.model:
                from ai_kart_wii.training.temporal import TemporalPolicy
                policy=TemporalPolicy(self.model)
            self.output.mkdir(parents=True,exist_ok=True)
            log.info('Diagnostic capture active: %s',self.output)
            while not self.stop.is_set():
                start=time.monotonic(); frame=source.grab(); prediction=None
                if frame is not None and frame.image.max()>0:
                    history.append(frame)
                    if detector and start>=next_items:
                        result=detector.detect(frame.image); next_items=start+.1
                        with self.lock: self.item_observation=(time.monotonic(),result)
                    if policy: prediction=policy.predict(frame)
                    with self.lock:
                        req=self.request; self.request=None
                    if req is not None:
                        import cv2
                        for i, sample in enumerate(list(history)[-5::2]):
                            cv2.imwrite(str(self.output/f'frame_{req[0]}_{req[1]}_{i}_{sample.timestamp_ns}.jpg'),sample.image)
                else:
                    history.clear()
                    if detector: detector.last=None; detector.count=0; detector.previous=()
                    with self.lock: self.item_observation=None
                    if policy: policy.reset()
                with self.lock: self.prediction=(time.monotonic(),prediction)
                self.stop.wait(max(0.,1/30-(time.monotonic()-start)))
        except Exception:
            log.exception('Diagnostic capture stopped; geometry driving remains independent')
        finally:
            if source: source.close()
    def close(self):
        self.stop.set(); self.thread.join(timeout=2)
