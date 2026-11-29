"""Legacy TW ST speed diagnostics and fixed-speed Bullet Bill detection."""
from dataclasses import dataclass
import math


def st_multiplier(distance, leader=False):
    if leader: return 1.03
    if distance is None or not math.isfinite(distance): return None
    return 1.04 if distance < 6000 else 1.05 if distance < 12000 else 1.06 if distance < 25000 else 1.10


def inked_byte(raw):
    # Existing signed big-endian halfword at +0x18E; lbz reads its high byte.
    if raw is None: return None
    try: return (int(raw) & 0xffff) >> 8
    except (ValueError, TypeError, OverflowError): return None


def expected_speed(inked, distance=None, leader=False, base=80., blooper=.80):
    if inked is None: return None
    mult = blooper if inked == 1 else st_multiplier(distance, leader)
    return None if mult is None else base * mult


def unexplained_loss(previous, current, expected_previous, expected_current):
    if expected_previous is None or expected_current is None: return None
    return max(0., previous-current-(expected_previous-expected_current))


@dataclass(frozen=True)
class BulletObservation:
    active: bool = False
    suppress: bool = False
    ended: bool = False


class BulletTracker:
    """Suppress immediately on candidate speed; confirm with fresh advancing frames.
    Exit after six frames away from target. Duplicate samples cannot confirm.
    """
    def __init__(self): self.reset()
    def reset(self):
        self.key = self.frame = self.start = None
        self.active = False
        self.near = None
    def observe(self, state, epoch, valid=True):
        if not valid or state is None or not math.isfinite(state.speed):
            self.reset(); return BulletObservation()
        key=(epoch,state.slot); frame=state.race_frame
        if key != self.key or self.frame is None or frame < self.frame or frame-self.frame > 12:
            self.reset(); self.key=key
        near=abs(state.speed-145.)<=.5
        if frame != self.frame:
            if near != self.near: self.start=frame; self.near=near
            self.frame=frame
        ended=False
        if self.near and frame-self.start>=6: self.active=True
        if self.active and not self.near and frame-self.start>=6:
            self.active=False; ended=True
        return BulletObservation(self.active, self.active or near, ended)


def speed_diagnostics(state):
    raw=state.raw
    ink=inked_byte(raw.get("BlooperCharacterInkTimer"))
    gap=raw.get("STLeaderGap")
    leader=state.race_position==1
    mult=raw.get("STLegacyBlooperMultiplier0")
    base=raw.get("STLegacyBaseSpeed0")
    valid_mult=isinstance(mult,(int,float)) and math.isfinite(mult) and 0<mult<=1
    valid_base=isinstance(base,(int,float)) and math.isfinite(base) and 30<=base<=120
    # EVA backup is the class-branch input candidate, not proven equal to incoming f31 while inked.
    estimate=expected_speed(ink,gap,leader,80.,mult if valid_mult else .80)
    return (ink, gap, st_multiplier(gap,leader) if ink is not None and ink!=1 else None,
            mult if valid_mult else None, base if valid_base else None, estimate,
            raw.get("BaseSpeed"), raw.get("SoftSpeedLimit"))
