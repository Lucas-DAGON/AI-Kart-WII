"""Shadow-only semantic observations. No controller or learner dependencies."""
from dataclasses import dataclass

# User-confirmed texture identities, matched byte-for-byte to Items(1).zip.
# These are semantic names, not numeric game memory IDs.
LABELS = {
    'fefa69ba11d9a9fc': 'golden_mushroom',
    '6cc1d92a974febf6': 'bullet_bill',
    '42ec5433a2643fa4': 'thunder_cloud',
    '48aaa9a028cefa99': 'mega_mushroom',
    '83c0e7dde3f16e33': 'pow',
    '8577fc723181eba1': 'blue_shell',
    '096759a33d45dde0': 'fake_item_box',
    '3122159a28b8bc00': 'bob_omb',
    'b04b0fa452e5e4f5': 'triple_fake_item_box',
    'c8048a3af61581f2': 'triple_red_shell',
    'cd25e7e91654053b': 'star',
    'dfde75cbd9f572cb': 'blooper',
    'e0d47ae354b06906': 'red_shell',
    'f2b8364178f0d057': 'lightning',
}

def label(texture):
    return LABELS.get(texture.split('_')[2], 'unknown_custom') if texture and len(texture.split('_')) == 4 else 'unknown'

@dataclass(frozen=True)
class EffectObservation:
    held: str = 'unknown'
    requested: str = ''
    activation_evidence: str = ''
    timers: str = ''
    invalid_timers: str = ''
    boost_bits: str = ''
    game_controlled: str = 'unknown'

class EffectTracker:
    """Logs timer evidence and L rising edges; never claims that L consumed an item."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.frame = None
        self.last_l = False
        self.pending = None
        self.last_visual = None

    def update(self, state, visual, applied_l, epoch, valid=True):
        if not valid or state is None:
            self.reset()
            return EffectObservation()
        key = (epoch, state.slot)
        if key != self.key or (self.frame is not None and state.race_frame < self.frame):
            self.reset()
        self.key, self.frame = key, state.race_frame
        held = label(visual.held if visual else None)
        names = ('star', 'mega', 'shock', 'crush')
        active, invalid = [], []
        for name in names:
            value = getattr(state, name+'_timer')
            if not 0 <= value <= 2000:
                invalid.append(name)
            elif value > 0:
                active.append(name)
        boost = state.boost_types
        evidence = requested = ''
        # Only a different confirmed texture on a later capture is evidence of HUD change.
        # Missing recognition is NOT proof of consumption.
        if self.pending:
            texture, frame, previous_visual = self.pending
            if self.frame-frame > 180:
                evidence = 'unconfirmed_timeout'; self.pending = None
            elif self.frame > frame and visual is not None and visual is not previous_visual and visual.held and visual.held != texture:
                evidence = 'confirmed_hud_change_not_consumption'; self.pending = None
        if applied_l and not self.last_l:
            requested = held
            if visual and visual.held:
                self.pending = (visual.held, self.frame, visual)
                evidence = evidence or 'activation_requested'
            else:
                evidence = evidence or 'unknown_item_requested'
        self.last_l = bool(applied_l)
        return EffectObservation(held, requested, evidence, '|'.join(active), '|'.join(invalid),
                                 hex(boost) if 0 <= boost <= 65535 else 'invalid')
