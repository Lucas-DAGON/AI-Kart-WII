"""AI4b: track-specific residual Q-learning for automatic drift mode."""
from __future__ import annotations
import json, math, random
from dataclasses import replace
from pathlib import Path

# No R trigger. Biases are relative to the geometry-based steering reference.
ACTIONS=((0.,False),(-.35,False),(.35,False),(-.7,False),(.7,False),(0.,True))
SCHEMA='geometry-auto-speed-q-v3'
def speed_penalty(previous, current, external_loss=0.):
    # Reward preservation of momentum, not high speed at any cost.
    drop=max(0., min(100., previous-current-external_loss-5.))
    slow=max(0., 60.-max(0.,current))
    return .60*drop/100. + .20*slow/60.

class RecoveryMonitor:
    """Game-frame based progress monitor; never advances on duplicate snapshots."""
    def __init__(self): self.reset()
    def reset(self):
        self.frame=None; self.progress=None; self.slow=0; self.stalled=0
        self.gain=0.; self.stage=0
    def observe(self,state,progress):
        frame=state.race_frame
        if self.frame is None or frame<self.frame or frame-self.frame>120:
            self.reset(); self.frame=frame; self.progress=progress; return self.stage
        dt=frame-self.frame
        if not dt: return self.stage
        delta=(progress-self.progress+.5)%1-.5
        self.frame=frame; self.progress=progress
        self.slow=self.slow+dt if state.speed<10 else 0
        self.gain+=delta if abs(delta)<.06 else 0.
        self.stalled+=dt
        if self.gain>=.001:
            self.gain=0.; self.stalled=0
        self.stage=3 if self.stalled>=240 else 2 if self.stalled>=120 else 1 if self.slow>=60 else 0
        return self.stage

class QLearner:
    def __init__(self,path,epsilon=.15,seed=None,training=True,warm_start=None,geometry_first=False,dynamic_speed_rewards=False,route_signature=None):
        if dynamic_speed_rewards and geometry_first: raise ValueError("Dynamic rewards require stable navigation")
        self.dynamic_speed_rewards=dynamic_speed_rewards
        from ai_kart_wii.items.speed_rewards import SpeedRewardWindow
        self.speed_window=SpeedRewardWindow(); self.speed_window.reset()
        self.last_external_speed_loss=0.
        self.geometry_first=geometry_first; self.schema="geometry-first-q-v4" if geometry_first else SCHEMA
        if dynamic_speed_rewards: self.schema="geometry-auto-st-reward-q-v5"
        if route_signature is not None:
            if warm_start is not None: raise ValueError("Branch-specific states require fresh Q table")
            self.schema += "-branch-" + route_signature
        self.path=Path(path); self.epsilon=epsilon; self.rng=random.Random(seed); self.training=training
        self.q={}; self.updates=0; self.episodes=0; self.pending=None; self.reward_sum=0.; self.last_speed_penalty=0.
        self.recovery=RecoveryMonitor(); self.last_recovery_action=None; self.last_idle_penalty=0.
        if self.path.exists():
            d=json.loads(self.path.read_text())
            if d.get('schema')!=self.schema or d.get('actions')!=[list(a) for a in ACTIONS]:
                raise ValueError(f'Incompatible Q checkpoint; expected {self.schema}')
            self.q=d['q']; self.updates=d['updates']; self.episodes=d['episodes']
            if any(len(v)!=len(ACTIONS) or not all(math.isfinite(x) for x in v) for v in self.q.values()): raise ValueError('Invalid Q values')
        elif not training: raise ValueError('Evaluation requires an existing Q checkpoint')
        elif warm_start is not None:
            if self.geometry_first: raise ValueError("Geometry-first states differ; use a new checkpoint")
            d=json.loads(Path(warm_start).read_text())
            if d.get('schema')!=(SCHEMA if dynamic_speed_rewards else 'geometry-auto-q-v2') or d.get('actions')!=[list(a) for a in ACTIONS]:
                raise ValueError('Warm start requires compatible source schema and identical actions')
            self.q=d['q']
            if any(len(v)!=len(ACTIONS) or not all(math.isfinite(x) for x in v) for v in self.q.values()):
                raise ValueError('Invalid warm-start Q values')
            # New reward objective: reset run counters; old estimates are only priors.

    def key(self,track,state,nav,baseline):
        slope=nav.surface.normal.y if nav.surface else None
        def bucket(x,step,limit): return max(-limit,min(limit,round(x/step)))
        rays=getattr(nav,'rays',()); support=getattr(nav,'support',())
        key=':'.join(map(str,(track,nav.nearest_index,
            bucket(math.degrees(nav.heading_error),20,4),bucket(getattr(nav,'signed_offset',0.),750,3),
            max(0,min(3,int(state.speed//40))),-1 if slope is None else max(0,min(3,int(slope*4))),
            bucket(getattr(nav,'height_error',0.),1000,2),int(state.air_time>0),
            ''.join('0' if x is None else '1' if x>800 else '2' for x in rays),
            ''.join(str(int(x)) for x in support))))
        if self.geometry_first:
            angle=getattr(nav,'planner_angle',None)
            key+= ':plan'+('fallback' if angle is None else str(round(math.degrees(angle))))
        return key+f':recovery{self.recovery.stage}' if self.recovery.stage else key
    def values(self,key): return self.q.setdefault(key,[0.]*len(ACTIONS)) if self.training else self.q.get(key,[0.]*len(ACTIONS))
    def available(self,state):
        return list(range(6)) if state.speed>35 and not self.recovery.stage else list(range(5))
    def choose(self,key,state):
        available=self.available(state)
        stage=self.recovery.stage
        if stage>=2:
            candidates=[3,4] if stage==3 else [1,2,3,4,0]
            candidates=[i for i in candidates if i!=self.last_recovery_action]
            # Evaluation uses a deterministic alternative; no random exploration.
            rate=max(self.epsilon,.8 if stage==3 else .4)
            if self.training and self.rng.random()<rate: idx=self.rng.choice(candidates)
            else: idx=max(candidates,key=lambda i:self.values(key)[i])
            self.last_recovery_action=idx
            return idx
        self.last_recovery_action=None
        if self.training and self.rng.random()<self.epsilon: return self.rng.choice(available)
        return max(available,key=lambda i:self.values(key)[i])
    def update(self,key,action,reward,next_key=None,next_state=None):
        if not self.training: return
        row=self.values(key); available=range(len(ACTIONS)) if next_state is None else self.available(next_state)
        target=reward+(.95*max(self.values(next_key)[i] for i in available) if next_key is not None else 0.)
        row[action]+=.2*(target-row[action]); self.updates+=1; self.reward_sum+=reward
    def end(self,penalty=0.,episode=False):
        if self.pending and penalty: self.update(self.pending[0],self.pending[1],penalty)
        self.pending=None; self.last_speed_penalty=0.
        self.speed_window.reset(); self.last_external_speed_loss=0.
        self.recovery.reset(); self.last_recovery_action=None; self.last_idle_penalty=0.
        if episode and self.training: self.episodes+=1; self.save()
    def act(self,track,state,nav,baseline):
        previous_stage=self.recovery.stage
        stage=self.recovery.observe(state,nav.route_progress)
        # The baseline itself can release A for sharp turns, even at zero speed.
        # Override that behavior when slow or recovering, before selecting an action.
        if self.geometry_first or state.speed<20 or stage:
            baseline=replace(baseline,accelerate=True,brake=False)
        if stage>=2: baseline=replace(baseline,steer=0.)
        key=self.key(track,state,nav,baseline)
        if self.pending:
            old,idx,frame,progress,offset,previous_speed=self.pending
            if self.dynamic_speed_rewards: self.speed_window.observe(state)
            elapsed=state.race_frame-frame
            if elapsed<0 or elapsed>120: self.pending=None
            elif (stage!=previous_stage or idx not in self.available(state)) and elapsed<12:
                # Do not attribute an interrupted action to the next selected action.
                self.pending=None
            elif elapsed<12: return self.action(idx,baseline,state)
            else:
                delta=(nav.route_progress-progress+.5)%1-.5
                reward=max(-2.,min(2.,delta*100.)) if abs(delta)<.06 else -1.
                reward-=.02
                if not self.geometry_first: reward-=.03*min(3.,nav.lateral_offset/1500.)
                if delta<=.0002: reward-=.15
                self.last_external_speed_loss=(self.speed_window.credit(previous_speed,state.speed) if self.dynamic_speed_rewards else 0.)
                self.last_speed_penalty=speed_penalty(previous_speed,state.speed,self.last_external_speed_loss)
                reward-=self.last_speed_penalty
                self.last_idle_penalty=min(.6,.15*max(0.,self.recovery.stalled-60)/60.)
                reward-=self.last_idle_penalty
                self.update(old,idx,reward,key,state); self.pending=None
        idx=self.choose(key,state)
        self.pending=(key,idx,state.race_frame,nav.route_progress,nav.lateral_offset,state.speed)
        if self.dynamic_speed_rewards: self.speed_window.reset(state)
        return self.action(idx,baseline,state)
    @staticmethod
    def action(idx,baseline,state):
        bias,brake=ACTIONS[idx]
        brake=brake and state.speed>35
        if state.speed<20: baseline=replace(baseline,accelerate=True,brake=False)
        return replace(baseline,steer=max(-1.,min(1.,baseline.steer+bias)),drift=False,
                       accelerate=baseline.accelerate and not brake,brake=baseline.brake or brake)
    def save(self):
        if not self.training: return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix(self.path.suffix+'.tmp')
        tmp.write_text(json.dumps({'schema':self.schema,'actions':ACTIONS,'q':self.q,'updates':self.updates,'episodes':self.episodes,'revision':'AI4i3c-dynamic-speed-rewards' if self.dynamic_speed_rewards else 'AI4h-geometry-first' if self.geometry_first else 'AI4g-active-recovery'}))
        tmp.replace(self.path)
