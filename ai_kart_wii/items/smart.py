"""Optional deterministic item policy. Never changes driving controls."""
from dataclasses import dataclass
from .effects import label
import math

@dataclass(frozen=True)
class Decision:
    pulse: bool = False
    reason: str = 'wait'
    target: int | None = None

class SmartItems:
    def __init__(self):
        self.reset()
    def reset(self):
        self.key = self.frame = self.last_visual = None
        self.due = self.until = -1
        self.pulse_item = None
        self.cloud_requested = False
        self.cloud_absent_since = None
        self.cloud_visual = None
    def tick(self, state, epoch, visual, *, valid, bullet, safe, opponents=()):
        if state is None:
            self.until=-1
            self.cloud_absent_since = None
            return Decision(reason='interlock')
        f=state.race_frame
        if self.key != (epoch,state.slot) or (self.frame is not None and f<self.frame):
            self.reset(); self.key=(epoch,state.slot)
        self.frame=f
        if not valid:
            self.until=-1
            self.cloud_absent_since = None
            return Decision(reason='interlock')
        held=label(visual.held if visual else None)
        # A manual TW cloud needs one L pulse, then retention. The HUD may
        # keep displaying the same icon while the cloud is active.
        if held == 'thunder_cloud':
            self.cloud_absent_since = None
        elif held not in ('unknown', 'unknown_custom'):
            self.cloud_requested = False
            self.cloud_absent_since = None
        elif visual is None:
            # Capture outage is not evidence of item disappearance.
            self.cloud_absent_since = None
        elif visual is not self.cloud_visual:
            if self.cloud_absent_since is None:
                self.cloud_absent_since = f
            elif f - self.cloud_absent_since >= 180:
                self.cloud_requested = False
        self.cloud_visual = visual
        # Never continue an existing pulse into a forbidden or unidentified item.
        if held in ('unknown','unknown_custom') or (bullet and held in ('star','golden_mushroom')):
            self.until=-1
            return Decision(reason='bullet_waste_guard' if bullet and held in ('star','golden_mushroom') else 'unknown_or_empty')
        if f<self.until and held==self.pulse_item:
            return Decision(True,'pulse')
        if held == 'thunder_cloud' and self.cloud_requested:
            return Decision(reason='retain_cloud')
        if f<self.due or visual is self.last_visual:
            return Decision(reason='cooldown_or_old_capture')
        target=None
        if held in ('golden_mushroom','star','mega_mushroom','fake_item_box','triple_fake_item_box') and not bullet and not safe:
            return Decision(reason='unsafe_trajectory')
        if held=='golden_mushroom' and state.boost_types:
            return Decision(reason='boost_already_active')
        if held=='star' and state.star_timer>0 or held=='mega_mushroom' and state.mega_timer>0:
            return Decision(reason='effect_already_active')
        if held in ('red_shell','triple_red_shell'):
            own=state.race_completion
            candidates=[(row['race_completion']-own,row['slot']) for row in opponents
                        if row['slot']%2!=state.slot%2 and row.get('race_completion') is not None
                        and math.isfinite(own) and -1<=own<=12 and math.isfinite(row['race_completion'])
                        and own<row['race_completion']<=12]
            if not candidates: return Decision(reason='no_enemy_ahead_progress')
            target=min(candidates)[1]
        if held=='bob_omb':
            candidates=[]
            for row in opponents:
                if row['slot']%2==state.slot%2: continue
                x,y,z=row['position']; dx=x-state.position.x; dz=z-state.position.z
                d=math.hypot(dx,dz); dot=dx*state.direction.x+dz*state.direction.z
                if abs(y-state.position.y)<250 and 0<d< 2000 and dot>.7*d:
                    candidates.append((d,row['slot']))
            if candidates: target=min(candidates)[1]
        self.last_visual=visual
        if held == 'thunder_cloud':
            self.cloud_requested = True
        self.pulse_item=held
        self.until=f+8
        self.due=f+(90 if held=='bullet_bill' else 120 if held=='golden_mushroom' else 60)
        return Decision(True,'discard_bob_omb' if held=='bob_omb' and target is None else 'activate_'+held,target)
