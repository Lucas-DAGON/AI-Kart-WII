"""Conservative residual blend; geometry assists, never claims collision prediction."""
from dataclasses import replace
from ai_kart_wii.geometry import Vec3

def combine(baseline, learned, state, nav, collision, weight=.35, drift=False):
    hit=collision.query(state.position) if collision else None
    # A vertical ray cannot see vertical walls. Missing ground is not proof of falling.
    slope=hit.normal.y if hit else None
    if learned is None: return baseline, hit, 'no temporal vision'
    # On steep surfaces allow vision to contribute more; no blind steering on missing ground.
    w=weight if hit is not None else 0.0
    if slope is not None and slope<.65: w=min(.6,w+.15)
    if abs(nav.heading_error)>1.2 and (slope is None or slope>=.65): w=0
    # Avoid fighting the route when far away. The route itself is not a hard track boundary.
    if nav.lateral_offset>1500: w=0
    if not w: return baseline,hit,'KMP fallback'
    steer=(1-w)*baseline.steer+w*learned.steer
    return replace(baseline,steer=steer,drift=bool(drift and learned.drift and baseline.accelerate and state.speed>35 and abs(steer)>.15),brake=baseline.brake or (learned.brake and not baseline.accelerate)),hit,'hybrid'
