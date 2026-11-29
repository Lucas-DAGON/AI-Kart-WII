"""Conservative, opt-in compensation for externally imposed speed-limit drops."""
from dataclasses import dataclass
import math
from .st_speed import inked_byte

@dataclass(frozen=True)
class SpeedSample:
    limit: float
    inked: bool
    shock: bool


def sample(state):
    raw = state.raw
    limit = raw.get('SoftSpeedLimit')
    ink = inked_byte(raw.get('BlooperCharacterInkTimer'))
    shock = state.shock_timer
    # Do not infer external speed reductions from boosts, crush, jumps or bad data.
    if (not isinstance(limit, (int, float)) or not math.isfinite(limit)
            or not 20 <= limit <= 120 or ink not in (0, 1)
            or not 0 <= shock <= 2000 or state.boost_types or state.star_timer
            or state.mega_timer or state.crush_timer or state.air_time
            or state.is_respawning or not math.isfinite(state.speed)
            or not 0 <= state.speed <= 120):
        return None
    return SpeedSample(float(limit), ink == 1, shock > 0)


class SpeedRewardWindow:
    """Track evidence across one Q action, not across unrelated actions."""
    def reset(self, state=None):
        self.first = self.last = sample(state) if state is not None else None
        self.frame = state.race_frame if state is not None else None
        self.valid = self.first is not None
        self.onset = False
        self.pre_onset_limit = None

    def observe(self, state):
        if not self.valid or state.race_frame == self.frame:
            return
        current = sample(state)
        if current is None or not 0 < state.race_frame-self.frame <= 12:
            self.valid = False
            return
        if ((self.last.inked and not current.inked)
                or (self.last.shock and not current.shock)):
            self.valid = False
            return
        onset = ((current.inked and not self.last.inked)
                 or (current.shock and not self.last.shock))
        if onset and not self.onset:
            self.pre_onset_limit = self.last.limit
        self.onset |= onset
        self.last = current
        self.frame = state.race_frame

    def credit(self, previous_speed, current_speed):
        if not self.valid or not self.onset:
            return 0.
        return max(0., min(previous_speed-current_speed, self.first.limit-self.last.limit,
                           self.pre_onset_limit-self.last.limit))
