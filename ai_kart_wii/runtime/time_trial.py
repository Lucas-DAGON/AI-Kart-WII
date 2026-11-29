"""Opt-in KMP/hybrid run for Dolphin races.

Vision is optional. All motion commands are gated.
Do not rearm after stale telemetry or an unexpected race change.
An explicitly requested training restart may rearm after verification.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ai_kart_wii.agent.waypoint import WaypointFollowerAgent
from ai_kart_wii.control.actions import ControlScheme, ControllerAction
from ai_kart_wii.env.observation import Observation
from ai_kart_wii.items.detector import ItemDetection
from ai_kart_wii.map.navigation import Navigator
from ai_kart_wii.runtime.freshness import TelemetryWatchdog
from ai_kart_wii.runtime.pacer import Pacer

log = logging.getLogger(__name__)

# School-project showcase configuration; do not modify the on-disk KMP.
SHOWCASE_LAPS = 3


@dataclass
class TrialGate:
    expected_track: int | None = 25
    max_steer: float = 0.4
    armed: bool = False
    armed_epoch: int | None = None
    reason: str = "waiting for ARM"

    def arm(self, *, epoch: int, track_id: int | None, slot: int | None,
            fresh: bool, route_ready: bool) -> bool:
        if not fresh or self.expected_track is None or track_id != self.expected_track or slot != 0 or not route_ready:
            self.disarm("ARM rejected: telemetry, track, player slot or route not ready")
            return False
        self.armed = True
        self.armed_epoch = epoch
        self.reason = "armed"
        return True

    def disarm(self, reason: str) -> None:
        self.armed = False
        self.armed_epoch = None
        self.reason = reason

    def allowed(self, *, epoch: int, track_id: int | None, slot: int | None,
                fresh: bool, route_ready: bool) -> bool:
        if not self.armed:
            return False
        if not fresh or epoch != self.armed_epoch or track_id != self.expected_track or slot != 0 or not route_ready:
            self.disarm("safety interlock: stale data / changed race, track, slot or route")
            return False
        return True

    def capped(self, action: ControllerAction) -> ControllerAction:
        from dataclasses import replace
        return replace(action, stick_x=max(-self.max_steer, min(self.max_steer, action.stick_x)))


def command_reader(commands: queue.Queue[str], stop: threading.Event) -> None:
    """Blocking stdin belongs to a daemon; the control loop is never blocked by it."""
    while not stop.is_set():
        try:
            command = input().strip().lower()
        except (EOFError, OSError):
            return
        commands.put(command)
        if command in ("quit", "exit", "q"):
            return


def run_time_trial(*, cfg, backend, reader, poller, controller, map_provider, args) -> None:
    """Owns the run only; caller closes backend/poller/controller in finally."""
    gate = TrialGate(expected_track=args.track_id, max_steer=args.max_steer)
    watchdog = TelemetryWatchdog()
    scheme = ControlScheme()
    agent = WaypointFollowerAgent()
    vision = capture = None
    if getattr(args, 'model', None) and not getattr(args,'observe_vision',False):
        from ai_kart_wii.training.temporal import TemporalPolicy
        from ai_kart_wii.main import make_frame_source
        vision=TemporalPolicy(args.model)
        capture=make_frame_source(cfg)
    from ai_kart_wii.agent.qlearning import QLearner
    from ai_kart_wii.runtime.episode import RestartEpisode
    from ai_kart_wii.runtime.race_cycle import LapBoundary, CountdownStart, ItemTimer, TrickTimer
    lap_boundary=LapBoundary(); countdown=None; item_timer=ItemTimer(); trick_timer=TrickTimer()
    from ai_kart_wii.items.smart import SmartItems, Decision
    smart=SmartItems(); smart_enabled=getattr(args,"smart_items",False)
    from ai_kart_wii.map.trajectory import Advice, advise
    from ai_kart_wii.items.effects import label
    safety_mode=getattr(args,"trajectory_safety","off")
    geometry_first=getattr(args,'geometry_first',False)
    learner = QLearner(args.q_file or Path(cfg.paths.models)/('kart_q_geometry_v4.json' if geometry_first else 'kart_q_auto_v3.json'),args.epsilon,training=not getattr(args,'q_evaluate',False),warm_start=getattr(args,'q_warm_start',None),geometry_first=geometry_first,dynamic_speed_rewards=getattr(args,"dynamic_speed_rewards",False),route_signature=(f"{args.track_id:x}-{args.enph_branch[0]}-{args.enph_branch[1]}" if getattr(args,"enph_branch",None) else None)) if getattr(args,'q_learning',False) else None
    from ai_kart_wii.runtime.training_stats import AttemptStats
    stats = AttemptStats(Path(cfg.paths.logs)/f"q_attempts_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    takeover = False
    restart = None
    recovery_until = 0.0
    was_respawning = False
    shadow = None
    if getattr(args,"observe_vision",False):
        from ai_kart_wii.capture.shadow import ShadowCapture
        from ai_kart_wii.main import make_frame_source
        shadow=ShadowCapture(lambda: make_frame_source(cfg),getattr(args,"model",None),Path(cfg.paths.logs)/f"vision_{time.strftime('%Y%m%d_%H%M%S')}",getattr(args,"item_vision",False),getattr(args,"own_team","blue"))
    from ai_kart_wii.items.effects import EffectTracker
    effect_tracker = EffectTracker()
    from ai_kart_wii.items.profiles import ProfileTracker, Profile, usable, adapt
    profile_tracker = ProfileTracker()
    from ai_kart_wii.items.st_speed import BulletTracker, speed_diagnostics, unexplained_loss
    bullet_tracker = BulletTracker()
    st_enabled = getattr(args,"st_effects",False)
    was_bullet = False
    previous_st = None
    bullet_completed_lap = False
    profiles_enabled = getattr(args,"item_profiles",False)
    last_save = time.monotonic()
    navigator = None
    map_epoch = -1
    loaded_track_id = None
    stop = threading.Event()
    commands: queue.Queue[str] = queue.Queue()
    threading.Thread(target=command_reader, args=(commands, stop), daemon=True).start()
    log_dir = Path(cfg.paths.logs)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"time_trial_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    deadline = time.monotonic() + args.seconds if args.seconds > 0 else math.inf
    pacer = Pacer(args.hz)
    next_report = 0.0
    previous_reason = None
    was_allowed = False
    previous_position = None
    previous_frame = None
    teleport_count = 0
    last_respawn_warning = None
    controller.neutral()
    print(f"Virtual pad connected; neutral. Track={args.track_id if args.track_id is not None else 'AUTO'}, slot=0.", flush=True)
    if args.enable_input:
        print("Type ARM and Enter to drive; STOP and Enter to release; QUIT to exit. Ctrl+C also stops.", flush=True)
    else:
        print("DRY RUN: controller will remain neutral. Use --enable-input to permit ARM.", flush=True)
    poller.start()
    if shadow: shadow.start()
    try:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("time_s", "race_frame", "epoch", "track_id", "slot", "lap", "speed", "x", "y", "z", "nearest", "heading_error_rad", "lateral_offset", "requested_steer", "applied_steer", "armed", "fresh", "reason", "target_x", "target_z", "target_distance", "direction_x", "direction_z", "position_jump", "target_index", "lookahead_units", "respawn_id", "suspected_forced_motion", "learned_steer", "policy", "kcl_height", "kcl_normal_y", "kcl_type", "drift", "forward_hit_distance", "forward_hit_normal_y", "forward_hit_type", "q_action", "q_updates", "q_episodes", "q_reward", "applied_r", "applied_l", "applied_buttons", "signed_offset", "height_error", "kcl_rays", "kcl_support", "takeover", "speed_penalty", "recovery_stage", "stalled_frames", "idle_penalty", "applied_a", "applied_b", "planner_angle", "planner_scores", "held_texture", "item_score", "item_margin", "hostile_candidates", "held_item_candidate", "item_activation_requested", "item_activation_evidence", "active_timer_candidates", "invalid_effect_timers", "boost_bits", "game_controlled", "star_timer", "mega_timer", "shock_timer", "crush_timer", "driving_profile", "profile_applied", "profile_lookahead_bonus", "profile_gain", "bullet_active", "bullet_suppressed", "inked_byte", "distance_to_leader", "class_speed_multiplier", "blooper_multiplier", "eva_base_speed", "expected_base_speed_estimate", "memory_base_speed", "memory_soft_limit", "unexplained_speed_loss_estimate", "dynamic_speed_rewards", "q_external_speed_loss", "opponent_frame", "opponent_age_ms", "opponent_ipc_ms", "opponent_count", "opponent_observations", "item_policy_reason", "item_target_slot", "enph_branch", "trajectory_reason", "trajectory_baseline", "trajectory_alternative", "trajectory_suggested_steer", "trajectory_applied", "trajectory_cloud", "trajectory_ms", "trajectory_baseline_clearance", "trajectory_alternative_clearance"))
            start = time.monotonic()
            while not stop.is_set() and time.monotonic() < deadline:
                state = poller.latest()
                epoch = poller.epoch
                track_id = poller.track_id
                slot = poller.own_slot
                if state is not None and (epoch != map_epoch or track_id != loaded_track_id):
                    if map_epoch != -1 and restart is None:
                        if learner: learner.end(); stats.write("unexpected_race_change",learner,loaded_track_id)
                        lap_boundary.reset(); item_timer.reset(); effect_tracker.reset(); profile_tracker.reset(); countdown=None
                        gate.disarm("race/track changed; manual ARM required")
                        controller.neutral()
                    map_epoch = epoch
                    loaded_track_id = track_id
                    navigator = None
                    if vision: vision.reset()
                    previous_position = None
                    previous_frame = None
                    was_respawning = False
                    # With AUTO, bind the gate to the observed ID only after its KMP is loaded.
                    # An explicit --track-id remains a strict allowlist.
                    if args.track_id is None:
                        gate.expected_track = None
                    if track_id is not None and (args.track_id is None or track_id == args.track_id) and slot == 0:
                        try:
                            track_data = map_provider.load_track(track_id)
                            if getattr(args,"enph_branch",None):
                                from ai_kart_wii.map.navigation import override_branch
                                track_data=override_branch(track_data,*args.enph_branch)
                                log.info("ENPH override %s",args.enph_branch)
                            from ai_kart_wii.map.navigation3d import SpatialNavigator
                            candidate = (SpatialNavigator(replace(track_data, lap_count=SHOWCASE_LAPS),geometry_first=geometry_first) if learner else Navigator(replace(track_data, lap_count=SHOWCASE_LAPS)))
                            if learner and track_data.collision is None:
                                raise ValueError("Q geometry mode requires KCL; rebuild/copy GameManager.Tools DLL")
                            if candidate.track.le_code_track_id != track_id:
                                raise ValueError("KMP provider returned a different track ID")
                            navigator = candidate
                            gate.expected_track = track_id
                            log.info("Loaded KMP route for LE-CODE track %d: %d points; AI showcase laps=%d (KMP original=%d)",
                                     track_id, len(navigator.route), navigator.track.lap_count, track_data.lap_count)
                        except Exception as exc:
                            log.error("Cannot load track navigation for LE-CODE track %s: %s", track_id, exc)
                    else:
                        log.warning("Track/slot mismatch (track=%s slot=%s); driving disabled", track_id, slot)
                fresh_status = watchdog.check(state, epoch)
                route_ready = navigator is not None
                while True:
                    try:
                        command = commands.get_nowait()
                    except queue.Empty:
                        break
                    if command == "takeover" and learner and restart is None:
                        takeover=True; stats.assisted=True; learner.end(); controller.neutral(); countdown=None; item_timer.suspend(); effect_tracker.reset(); profile_tracker.reset()
                        print("TAKEOVER: learning suspended; RESUME to continue.",flush=True)
                    elif command == "resume" and learner and takeover:
                        takeover=False; learner.end(); previous_position=previous_frame=None
                        lap_boundary.reset(); item_timer.reset(); effect_tracker.reset(); profile_tracker.reset(); countdown=None
                        if navigator: navigator.reset()
                        print("RESUME: route reacquisition; ARM if disarmed.",flush=True)
                    elif command == "arm":
                        if restart is not None:
                            print("Restart in progress; STOP cancels.",flush=True)
                            continue
                        if not args.enable_input:
                            print("ARM rejected: dry-run mode; start with --enable-input", flush=True)
                        elif gate.arm(epoch=epoch, track_id=track_id, slot=slot,
                                      fresh=fresh_status.safe, route_ready=route_ready):
                            if learner and state is not None and state.lap<=1 and abs(state.speed)<10:
                                countdown=CountdownStart(time.monotonic(),state)
                            print("ARMED. Autonomous control active; type STOP to disarm.", flush=True)
                        else:
                            print(gate.reason, flush=True)
                    elif command == "restart":
                        if learner and not takeover and restart is None and gate.armed and fresh_status.safe and route_ready and state is not None and not state.is_respawning and state.lap >= 1:
                            learner.end(episode=True)
                            stats.write("manual_restart",learner,track_id)
                            restart=RestartEpisode(time.monotonic(),epoch,track_id,state.race_frame)
                            controller.neutral()
                            print('Manual training restart requested.',flush=True)
                        else:
                            print('RESTART requires armed Q-learning and fresh active race telemetry.',flush=True)
                    elif command in ("stop", "neutral", "disarm"):
                        restart = None
                        takeover=False; lap_boundary.reset(); item_timer.reset(); effect_tracker.reset(); profile_tracker.reset(); countdown=None
                        if learner: learner.end(); stats.write("manual_stop",learner,track_id)
                        if learner and args.enable_input: learner.save()
                        gate.disarm("manual STOP")
                        controller.neutral()
                        print("DISARMED; controller neutral (still connected).", flush=True)
                    elif command in ("quit", "exit", "q"):
                        stop.set()
                    elif command:
                        print("Commands: ARM, STOP, RESTART, TAKEOVER, RESUME, QUIT", flush=True)
                if stop.is_set():
                    break
                if restart is not None:
                    status, pad = restart.tick(time.monotonic(),state,epoch,track_id,slot,fresh_status.safe)
                    controller.apply(pad)
                    if status == 'ready' and route_ready:
                        gate.arm(epoch=epoch,track_id=track_id,slot=slot,fresh=True,route_ready=True)
                        navigator.reset(); previous_frame=previous_position=None
                        was_respawning=False
                        lap_boundary.reset(); item_timer.reset(); effect_tracker.reset(); profile_tracker.reset()
                        recovery_until=0.0
                        trick_timer.reset(); bullet_tracker.reset(); smart.reset(); bullet_completed_lap=False; previous_st=None
                        countdown=CountdownStart(time.monotonic(),state)
                        restart=None; print('Restart verified; waiting for kart movement (A pulses).',flush=True)
                    elif status == 'failed':
                        restart=None; gate.disarm('restart unverified; manual ARM required')
                        print(gate.reason,flush=True)
                    pacer.wait(); continue
                bullet = bullet_tracker.observe(state, epoch, valid=bool(st_enabled and fresh_status.safe and gate.armed and not takeover and countdown is None and state is not None and not state.is_respawning))
                if was_bullet and not bullet.suppress and navigator:
                    navigator.reset(); previous_position=previous_frame=None
                    learner.end(); trick_timer.reset(); item_timer.reset()
                was_bullet = bullet.suppress
                if bullet.suppress:
                    learner.end(); item_timer.suspend(); trick_timer.reset()
                position_jump = 0.0
                if state is not None:
                    if previous_frame is not None and state.race_frame > previous_frame and previous_position is not None:
                        position_jump = math.dist(state.position.as_tuple(), previous_position)
                        if position_jump > 4000 and not bullet.suppress:
                            teleport_count += 1
                            if gate.armed:
                                if learner and not takeover:
                                    if not was_respawning: stats.falls+=1; learner.end(-8.)
                                    learner.save()
                                recovery_until=time.monotonic()+1.0
                                controller.neutral()
                                log.warning("Possible respawn/teleport; neutral recovery, retaining ARM")
                    if previous_frame is None or state.race_frame != previous_frame:
                        previous_position = state.position.as_tuple()
                        previous_frame = state.race_frame
                allowed = gate.allowed(epoch=epoch, track_id=track_id, slot=slot,
                                       fresh=fresh_status.safe, route_ready=route_ready)
                if (not allowed or takeover) and learner:
                    learner.end(); bullet_completed_lap=False
                if countdown is not None:
                    if not allowed or takeover:
                        countdown=None; controller.neutral()
                    elif state is not None:
                        start_hint=navigator.hint(state)
                        status,pad=countdown.tick(time.monotonic(),state,start_hint.nearest_index,len(navigator.route))
                        controller.apply(pad)
                        if status=='ready':
                            countdown=None; navigator.reset(); learner.end(); item_timer.reset(); effect_tracker.reset(); profile_tracker.reset()
                            print('Start line reached; normal driving and learning resumed.',flush=True)
                        elif status=='failed':
                            countdown=None; gate.disarm('countdown movement not verified'); controller.neutral()
                            print(gate.reason,flush=True)
                    pacer.wait(); continue
                if not allowed or takeover or (state is not None and state.is_respawning) or time.monotonic()<recovery_until:
                    item_timer.suspend(); trick_timer.reset(); effect_tracker.reset(); profile_tracker.reset()
                    if learner and (not allowed or takeover or time.monotonic()<recovery_until): learner.end()
                nav = None
                steer = 0.0
                learned = hit = forward_hit = None
                policy = "KMP"
                requested = None
                item_obs=shadow.latest_items() if shadow else None
                item_decision=Decision(reason="disabled")
                profile=Profile(); profile_applied=False
                applied = ControllerAction()
                if state is not None and navigator is not None and fresh_status.safe:
                    if navigator.track.respawn_count is not None and navigator.track.respawn_count > 0:
                        if not 0 <= state.respawn_id < navigator.track.respawn_count:
                            warning = (state.respawn_id, navigator.track.respawn_count)
                            if warning != last_respawn_warning:
                                log.warning("Assigned respawn ID %d outside KMP JGPT count %d; check indexing/layout",
                                            *warning)
                                last_respawn_warning = warning
                        else:
                            last_respawn_warning = None
                    if position_jump > 4000:
                        navigator.reset()  # reacquire after large teleport/respawn
                        lap_boundary.reset()
                        if vision: vision.reset()
                    nav = navigator.hint(state)
                    if profiles_enabled:
                        profile=profile_tracker.observe(state,epoch,valid=allowed and not takeover and position_jump<=4000 and time.monotonic()>=recovery_until and not state.is_respawning)
                        profile_applied=allowed and not takeover and not bullet.suppress and position_jump<=4000 and time.monotonic()>=recovery_until and usable(profile,state,nav) and learner.recovery.stage==0
                    obs = Observation(None, state, fresh_status.sample_age_seconds * 1000,
                                      nav, ItemDetection(None, 0.0), 0)
                    requested = agent.act(obs)
                    if vision:
                        from ai_kart_wii.agent.hybrid import combine
                        frame=capture.grab()
                        if frame is None or frame.image.max()==0:
                            vision.reset()
                            gate.disarm("vision capture unavailable; manual ARM required")
                            allowed=False
                        else:
                            learned=vision.predict(frame)
                        requested,hit,policy=combine(requested,learned,state,nav,navigator.track.collision,args.vision_weight,args.learned_drift)
                        from ai_kart_wii.geometry import Vec3
                        if navigator.track.collision:
                            forward_hit=navigator.track.collision.raycast(state.position+Vec3(0,100,0),state.direction,2500)
                    if learner:
                        hit=nav.surface
                        policy='Q geometry first' if geometry_first else 'Q geometry auto'
                        if allowed and not takeover: stats.observe(state,nav)
                        if bullet.suppress and allowed:
                            bullet_completed_lap = lap_boundary.observe(state.lap,nav.nearest_index,len(navigator.route),nav.route_progress) or bullet_completed_lap
                        
                        if not bullet.suppress and state.is_respawning and not was_respawning and allowed and not takeover and position_jump<=4000:
                            stats.falls+=1; learner.end(-8.)
                        was_respawning=state.is_respawning
                        if state.is_respawning: learner.end()
                        if allowed and not takeover and not bullet.suppress and time.monotonic()>=recovery_until and not state.is_respawning:
                            completed=lap_boundary.observe(state.lap,nav.nearest_index,len(navigator.route),nav.route_progress) or bullet_completed_lap
                            bullet_completed_lap=False
                            if completed and not args.no_auto_restart and learner.training:
                                learner.end(episode=True)
                                print(f'Episode {learner.episodes}: full lap confirmed; restarting',flush=True)
                                stats.write("full_lap",learner,track_id)
                                restart=RestartEpisode(time.monotonic(),epoch,track_id,state.race_frame)
                                controller.neutral(); pacer.wait(); continue
                            if profile_applied:
                                # Do not credit modified controls to the unmodified Q action.
                                learner.end()
                                key=learner.key(track_id,state,nav,requested)
                                choices=learner.available(state)
                                idx=max(choices,key=lambda i:learner.q.get(key,[0.]*6)[i])
                                boosted_nav=navigator.hint(state,speed_scale=profile.lookahead)
                                boosted_base=agent.act(replace(obs,nav=boosted_nav))
                                requested=adapt(learner.action(idx,boosted_base,state),profile)
                            else:
                                requested=learner.act(track_id,state,nav,requested)
                            tricking=trick_timer.tick(state.race_frame,state.air_time,hit.surface_type if hit else None,state.speed,hit.trickable if hit else False)
                            item_pulse=not smart_enabled and args.periodic_items and item_timer.tick(state.race_frame)
                            if getattr(args,"confirmed_items_only",False): item_pulse=item_pulse and bool(item_obs and item_obs.held)
                            requested=replace(requested,use_item=item_pulse,
                                              trick='up' if args.tricks and tricking else None)
                        if args.enable_input and time.monotonic()-last_save>=20:
                            learner.save(); last_save=time.monotonic()
                    if shadow:
                        learned=shadow.latest_prediction()
                        if allowed and not takeover:
                            shadow.note(state.race_frame,state.speed)
                    steer = requested.steer
                    if learner and allowed and not learner.training and state.lap > SHOWCASE_LAPS:
                        gate.disarm("showcase lap limit reached"); allowed=False
                        stats.write("lap_limit",learner,track_id)
                    if allowed and (poller.epoch != epoch or not watchdog.check(poller.latest(), poller.epoch).safe):
                        gate.disarm("telemetry became stale during inference")
                        allowed=False
                    if allowed and not takeover and not bullet.suppress and time.monotonic()>=recovery_until and not (learner and state.is_respawning):
                        applied = gate.capped(scheme.to_controller(requested))
                elif vision:
                    vision.reset()
                # Apply neutral every disarmed tick: preserve pad connection, no lingering buttons.
                advice=Advice("disabled" if safety_mode=="off" else "interlock"); safety_applied=False; cloud=False; safety_ms=0.
                opponents=()
                if smart_enabled or safety_mode!="off":
                    batch=poller.latest_opponents() if getattr(args,"track_opponents",False) else None
                    if batch and state is not None:
                        oe,of,ot,_,rows=batch
                        if oe==epoch and 0<=state.race_frame-of<=9 and 0<=(time.perf_counter_ns()-ot)/1e6<=150:
                            opponents=rows
                if (safety_mode!="off" and state is not None and nav is not None and learner and allowed and fresh_status.safe
                        and not takeover and not bullet.suppress and not state.is_respawning and position_jump<=4000
                        and time.monotonic()>=recovery_until and learner.recovery.stage==0
                        and "A" in applied.buttons and "B" not in applied.buttons and args.enable_input):
                    cloud=bool(getattr(args,"thunder_cloud_retention",False) and item_obs and label(item_obs.held)=="thunder_cloud")
                    curve=navigator.short_curve_steer(state,nav) if getattr(args,"curve_aware",False) else None
                    started=time.perf_counter()
                    advice=advise(navigator.track.collision,state,nav.surface,applied.stick_x,args.max_steer,opponents=opponents,cloud=cloud,curve_steer=curve,deadline=started+.025)
                    safety_ms=(time.perf_counter()-started)*1000
                    if safety_mode=="assist" and advice.steer is not None and (time.perf_counter_ns()-state.received_ns)/1e6<=100:
                        applied=replace(applied,stick_x=advice.steer); learner.end(); safety_applied=True
                    if poller.epoch!=epoch or not watchdog.check(poller.latest(),poller.epoch).safe:
                        gate.disarm("telemetry became stale during trajectory prediction"); allowed=False; applied=ControllerAction(); learner.end(); safety_applied=False
                if smart_enabled:
                    safe=bool(nav and nav.surface and nav.surface.normal.y>=.85 and not state.air_time and abs(nav.heading_error)<.35 and abs(applied.stick_x)<.35 and not "B" in applied.buttons)
                    if safety_mode=="assist" and advice.baseline is not None and advice.baseline.reason not in ("budget_exceeded","unsupported_context"):
                        safe=safe and (advice.alternative.supported if safety_applied and advice.alternative else advice.baseline.supported)
                    valid=bool(state is not None and allowed and fresh_status.safe and not takeover and not state.is_respawning and position_jump<=4000 and time.monotonic()>=recovery_until and args.enable_input and learner and learner.recovery.stage==0 and countdown is None and (not bullet.suppress or bullet.active))
                    item_decision=smart.tick(state,epoch,item_obs,valid=valid,bullet=bullet.suppress,safe=safe,opponents=opponents)
                    applied=replace(applied,l=1.0 if item_decision.pulse else 0.0)
                controller.apply(applied)
                effect = effect_tracker.update(state, item_obs, applied.l > 0, epoch,
                    valid=bool(getattr(args,"item_vision",False) and state is not None and allowed and fresh_status.safe and not takeover and not state.is_respawning and position_jump <= 4000 and time.monotonic() >= recovery_until and args.enable_input))
                if was_allowed and not allowed:
                    if learner: learner.end(); stats.write("disarmed",learner,track_id)
                    print(f"DISARMED: {gate.reason}", flush=True)
                was_allowed = allowed
                if state is not None:
                    st_values = speed_diagnostics(state) if st_enabled else (None,)*8
                    loss = None
                    if st_enabled and allowed and not takeover and not bullet.suppress and not state.is_respawning and position_jump<=4000 and not state.boost_types and not any((state.star_timer,state.mega_timer,state.shock_timer,state.crush_timer)):
                        if previous_st and previous_st[0]==epoch and 0<state.race_frame-previous_st[1]<=12:
                            loss=unexplained_loss(previous_st[2],state.speed,previous_st[3],st_values[5])
                        previous_st=(epoch,state.race_frame,state.speed,st_values[5])
                    else: previous_st=None
                    opponent_fields = ("",)*5
                    batch = poller.latest_opponents() if getattr(args,"track_opponents",False) else None
                    if batch is not None:
                        oe, of, ot, latency, observations = batch
                        age = (time.perf_counter_ns()-ot)/1e6
                        if oe == epoch and 0 <= state.race_frame-of <= 9 and 0 <= age <= 150 and fresh_status.safe:
                            opponent_fields = (of, round(age,2), round(latency,2), len(observations), json.dumps(observations,separators=(",",":")))
                    writer.writerow((round(time.monotonic()-start, 3), state.race_frame, epoch,
                                     track_id, slot, state.lap, round(state.speed, 3),
                                     round(state.position.x, 2), round(state.position.y, 2), round(state.position.z, 2),
                                     nav.nearest_index if nav else "", round(nav.heading_error, 4) if nav else "",
                                     round(nav.lateral_offset, 2) if nav else "", round(steer, 3),
                                     round(applied.stick_x, 3), int(allowed), int(fresh_status.safe),
                                     gate.reason if not allowed else "armed",
                                     round(nav.target.x, 2) if nav else "", round(nav.target.z, 2) if nav else "",
                                     round(nav.distance_to_target, 1) if nav else "",
                                     round(state.direction.x, 4), round(state.direction.z, 4),
                                     round(position_jump, 1),
                                     nav.target_index if nav else "",
                                     round(nav.lookahead_distance, 1) if nav else "",
                                     state.respawn_id,
                                     int(state.speed >= 130.0), learned.steer if learned else "", policy, hit.height if hit else "", hit.normal.y if hit else "", hit.surface_type if hit else "", int(bool(requested and requested.drift)), forward_hit[0] if forward_hit else "", forward_hit[1].normal.y if forward_hit else "", forward_hit[1].surface_type if forward_hit else "", learner.pending[1] if learner and learner.pending else "", learner.updates if learner else "", learner.episodes if learner else "", learner.reward_sum if learner else "", applied.r, applied.l, "|".join(sorted(applied.buttons)), getattr(nav,"signed_offset",""), getattr(nav,"height_error",""), getattr(nav,"rays",""), getattr(nav,"support",""), int(takeover), learner.last_speed_penalty if learner else "", learner.recovery.stage if learner else "", learner.recovery.stalled if learner else "", learner.last_idle_penalty if learner else "", int("A" in applied.buttons), int("B" in applied.buttons), getattr(nav,"planner_angle",""), getattr(nav,"planner_scores",""), item_obs.held if item_obs else "", item_obs.score if item_obs else "", item_obs.margin if item_obs else "", item_obs.hazards if item_obs else "", effect.held, effect.requested, effect.activation_evidence, effect.timers, effect.invalid_timers, effect.boost_bits, effect.game_controlled, state.star_timer, state.mega_timer, state.shock_timer, state.crush_timer, profile.name, int(profile_applied), profile.lookahead if profile_applied else 0, profile.gain if profile_applied else 1, int(bullet.active), int(bullet.suppress), *st_values, loss, int(getattr(args,"dynamic_speed_rewards",False)), learner.last_external_speed_loss if learner else "", *opponent_fields, item_decision.reason, item_decision.target, ":".join(map(str,args.enph_branch)) if getattr(args,"enph_branch",None) else "default", advice.reason, advice.baseline.reason if advice.baseline else "", advice.alternative.reason if advice.alternative else "", advice.steer, int(safety_applied), int(cloud), round(safety_ms,3), advice.baseline.clearance if advice.baseline else None, advice.alternative.clearance if advice.alternative else None))
                now = time.monotonic()
                if now >= next_report:
                    next_report = now + 1
                    print(f"frame={state.race_frame if state else '-'} lap={state.lap if state else '-'} "
                          f"speed={state.speed:.1f} " if state else "waiting for race... ", end="", flush=True)
                    print(f"steer={steer:+.2f} applied={applied.stick_x:+.2f} "
                          f"heading={math.degrees(nav.heading_error):+.1f}deg "
                          f"wp={nav.nearest_index}/{len(navigator.route)} "
                          f"offset={nav.lateral_offset:.0f} targetDist={nav.distance_to_target:.0f} "
                          f"lookahead={nav.lookahead_distance:.0f} " if nav else "no route ", end="", flush=True)
                    if vision or learner:
                        print(f"policy={policy} visionSteer={learned.steer if learned else None} kclNormalY={hit.normal.y if hit else None} ",end="",flush=True)
                    if learner:
                        print(f"Qupdates={learner.updates} episodes={learner.episodes} reward={learner.reward_sum:.2f} recovery={learner.recovery.stage} stalled={learner.recovery.stalled} ",end="",flush=True)
                    print(f"{'ARMED' if allowed else 'NEUTRAL'} ({'fresh' if fresh_status.safe else fresh_status.reason})", flush=True)
                if previous_reason != gate.reason:
                    previous_reason = gate.reason
                    log.info("Trial gate: %s", gate.reason)
                pacer.wait()
    finally:
        stop.set()
        controller.neutral()
        if learner and args.enable_input:
            learner.end(); stats.write("session_end",learner,loaded_track_id); learner.save()
        if capture: capture.close()
        if shadow: shadow.close()
        print(f"Trial ended; virtual pad neutral. Diagnostic CSV: {path}", flush=True)
