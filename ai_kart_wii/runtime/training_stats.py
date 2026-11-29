"""Per-attempt statistics; partial/assisted runs are explicitly marked."""
import csv
from pathlib import Path

class AttemptStats:
    def __init__(self,path):
        self.path=Path(path); self.reset()
    def reset(self):
        self.first=None; self.last=None; self.speed_sum=0.; self.frames=0; self.falls=0; self.progress=0.; self.assisted=False; self.lap_completed=False; self.start_lap=None
    def observe(self,state,nav):
        f=state.race_frame
        if self.first is None: self.first=f; self.start_lap=state.lap
        if self.last is not None and f>self.last:
            dt=min(f-self.last,120); self.frames+=dt; self.speed_sum+=max(0.,state.speed)*dt
        self.last=f
        if state.lap==1: self.progress=max(self.progress,nav.route_progress)
        if self.start_lap==1 and state.lap>1: self.lap_completed=True
    def write(self,reason,learner,track):
        if self.first is None: return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        header=not self.path.exists() or self.path.stat().st_size==0
        with self.path.open('a',newline='') as f:
            w=csv.writer(f)
            if header: w.writerow(['track','episode','reason','start_lap','elapsed_game_frames','max_lap1_route_fraction','lap_transition_observed','falls_detected','mean_speed','reward','q_updates_total','q_states','epsilon','assisted','training'])
            w.writerow([track,learner.episodes,reason,self.start_lap,self.last-self.first,round(self.progress,5),int(self.lap_completed),self.falls,round(self.speed_sum/max(1,self.frames),3),round(learner.reward_sum,4),learner.updates,len(learner.q),learner.epsilon,int(self.assisted),int(learner.training)])
        self.reset(); learner.reward_sum=0.
