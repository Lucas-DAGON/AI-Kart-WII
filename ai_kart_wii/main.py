"""Command line entry point.

    python -m ai_kart_wii demo         # fake game, no Dolphin needed (works anywhere)
    python -m ai_kart_wii check        # connect to the real GameManager, read & validate state
    python -m ai_kart_wii run          # AI plays (needs Dolphin, GameManager, ViGEmBus)
    python -m ai_kart_wii record       # record your own play for imitation learning
    python -m ai_kart_wii fake-server  # Windows: fake GameManager on the real pipe
    python -m ai_kart_wii dtm-info FILE.dtm
    python -m ai_kart_wii import-dtm FILE.dtm --video FILE.mp4 [--offset N | --auto-sync]
    python -m ai_kart_wii calibrate-yaw  # steer left/right for ~15 s during a race
"""

from __future__ import annotations

import argparse
from pathlib import Path
import logging
import math
import threading
import time

from ai_kart_wii.agent.waypoint import WaypointFollowerAgent
from ai_kart_wii.config import AppConfig
from ai_kart_wii.ipc.backend import GameManagerBackend
from ai_kart_wii.ipc.errors import GameManagerError
from ai_kart_wii.logging_setup import setup_logging
from ai_kart_wii.runtime.loop import DrivingLoop
from ai_kart_wii.state.poller import StatePoller
from ai_kart_wii.state.reader import RaceStateReader
from ai_kart_wii.state.validation import StateValidator

log = logging.getLogger("ai_kart_wii")


def connect_with_retry(backend: GameManagerBackend, cfg: AppConfig, stop: threading.Event) -> bool:
    """Retry periodically until GameManager accepts us (it may start after the AI)."""
    while not stop.is_set():
        try:
            backend.connect(cfg.game_manager.connect_timeout_s)
            backend.register(cfg.game_manager.client_name)
            log.info("Connected to GameManager as '%s'", cfg.game_manager.client_name)
            return True
        except GameManagerError as exc:
            log.warning("GameManager connection failed: %s (retry in %.1fs)", exc, cfg.game_manager.retry_interval_s)
            stop.wait(cfg.game_manager.retry_interval_s)
    return False


def make_real_backend(cfg: AppConfig) -> GameManagerBackend:
    from ai_kart_wii.ipc.pythonnet_client import PythonNetBackend

    return PythonNetBackend(cfg.game_manager.dll_path, cfg.game_manager.runtime_config)


def make_frame_source(cfg: AppConfig):
    from ai_kart_wii.capture.source import MssFrameSource
    from ai_kart_wii.capture.window import FixedRegionLocator, Region, Win32RegionLocator

    c = cfg.capture
    if c.fixed_region:
        locator = FixedRegionLocator(Region(*c.fixed_region))
    else:
        locator = Win32RegionLocator(
            c.window_title_regex, c.window_title_exclude_regex, c.min_window_size,
            (c.crop_left, c.crop_top, c.crop_right, c.crop_bottom),
        )
    return MssFrameSource(locator, c.relocate_every)


def cmd_demo(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Closed loop against the fake game: proves the whole pipeline end to end."""
    from ai_kart_wii.capture.source import SyntheticFrameSource
    from ai_kart_wii.map.interface import MapProvider  # noqa: F401
    from ai_kart_wii.testing.fake_backend import FakeBackend
    from ai_kart_wii.testing.fake_controller import FakeController
    from ai_kart_wii.testing.fake_race import FakeRace
    from ai_kart_wii.testing.fake_track import FakeMapProvider

    race = FakeRace()
    backend = FakeBackend(race)
    backend.connect()
    reader = RaceStateReader(backend, StateValidator(verbose=cfg.runtime.verbose_validation))
    poller = StatePoller(reader, own_slot=cfg.runtime.own_slot)
    controller = FakeController(race)
    loop = DrivingLoop(
        frames=SyntheticFrameSource(), poller=poller, agent=WaypointFollowerAgent(yaw_positive_is_right=True),
        controller=controller, maps=FakeMapProvider(),
    )
    race.begin_race()
    for i in range(args.frames):
        race.step()
        if i % 2 == 0:  # state polled at ~30 Hz, loop at 60 Hz
            poller.poll_once()
        loop.step()
    state = poller.latest()
    print(f"frames={args.frames} race_frame={race.race_frame} completion={race.completion:.2f} "
          f"lap={state.lap if state else '-'}/{race.lap_count}")
    print(reader.validator.summary())
    return 0


def cmd_check(cfg: AppConfig, args: argparse.Namespace) -> int:
    stop = threading.Event()
    backend = make_real_backend(cfg)
    if not connect_with_retry(backend, cfg, stop):
        return 1
    reader = RaceStateReader(backend, StateValidator(verbose=True))
    poller = StatePoller(reader, own_slot=cfg.runtime.own_slot)
    try:
        for _ in range(args.reads):
            if poller.poll_once():
                s = poller.latest()
                print(f"slot={s.slot} frame={s.race_frame} pos=({s.position.x:.0f},{s.position.y:.0f},{s.position.z:.0f}) "
                      f"speed={s.speed:.1f} lap={s.lap}/{s.max_lap} place={s.race_position} "
                      f"team={s.team_name} latency={s.read_latency_ms:.1f}ms")
            else:
                print(f"not ready (GameState={poller.game_state})")
            time.sleep(0.5)
    finally:
        print(reader.validator.summary())
        backend.close()
    return 0


def _build_live(cfg: AppConfig, stop: threading.Event):
    from ai_kart_wii.control.virtual_pad import ViGEmController

    backend = make_real_backend(cfg)
    if not connect_with_retry(backend, cfg, stop):
        raise SystemExit(1)
    reader = RaceStateReader(backend, StateValidator(verbose=cfg.runtime.verbose_validation))
    poller = StatePoller(reader, cfg.runtime.state_poll_hz, cfg.game_manager.retry_interval_s, cfg.runtime.own_slot)
    return backend, reader, poller, make_frame_source(cfg), ViGEmController()


def cmd_run(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.map.interface import PythonNetMapProvider

    stop = threading.Event()
    backend, reader, poller, frames, controller = _build_live(cfg, stop)
    loop = DrivingLoop(
        frames=frames, poller=poller, agent=WaypointFollowerAgent(), controller=controller,
        maps=PythonNetMapProvider(cfg.paths.szs_dir), item_every=cfg.runtime.item_detect_every,
    )
    poller.start()
    try:
        loop.run(stop, hz=cfg.runtime.control_hz)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set(); poller.stop(); controller.close(); frames.close(); backend.close()
        print(reader.validator.summary())
    return 0


def cmd_trial_drive(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Opt-in driving test in Dolphin races (not model training)."""
    from ai_kart_wii.control.virtual_pad import ViGEmController
    from ai_kart_wii.map.interface import PythonNetMapProvider
    from ai_kart_wii.runtime.time_trial import run_time_trial

    stop = threading.Event()
    backend = make_real_backend(cfg)
    controller = None
    poller = None
    try:
        if not connect_with_retry(backend, cfg, stop):
            return 1
        reader = RaceStateReader(backend, StateValidator(verbose=cfg.runtime.verbose_validation))
        reader.st_diagnostics = getattr(args, "st_effects", False)
        reader.st_course_length = getattr(args, "st_course_length", None)
        poller = StatePoller(reader, cfg.runtime.state_poll_hz, cfg.game_manager.retry_interval_s, own_slot=0)
        if getattr(args, "track_opponents", False):
            from ai_kart_wii.state.opponents import OpponentTracker
            poller.opponent_tracker = OpponentTracker()
        controller = ViGEmController()
        run_time_trial(cfg=cfg, backend=backend, reader=reader, poller=poller,
                       controller=controller, map_provider=PythonNetMapProvider(args.szs_dir or cfg.paths.szs_dir, collision=bool(args.model or args.q_learning)), args=args)
        print(reader.validator.summary())
        return 0
    except KeyboardInterrupt:
        print("Emergency stop (Ctrl+C): neutralizing controller.")
        return 130
    finally:
        stop.set()
        if controller is not None:
            controller.neutral()
        if poller is not None:
            poller.stop()
        if controller is not None:
            controller.close()
        backend.close()


def cmd_record(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.agent.base import Agent  # noqa: F401
    from ai_kart_wii.control.actions import DrivingAction
    from ai_kart_wii.control.fake_pad import NullController
    from ai_kart_wii.recording.recorder import MemoryInputSource, SessionRecorder

    class Passive:
        def reset(self) -> None: ...
        def act(self, observation): return DrivingAction()

    stop = threading.Event()
    backend = make_real_backend(cfg)
    if not connect_with_retry(backend, cfg, stop):
        return 1
    reader = RaceStateReader(backend, StateValidator(verbose=cfg.runtime.verbose_validation))
    poller = StatePoller(reader, cfg.runtime.state_poll_hz, cfg.game_manager.retry_interval_s, cfg.runtime.own_slot)
    frames = make_frame_source(cfg)
    poller.start()
    print("Waiting for a race... (Ctrl+C to stop)")
    recorder = None
    try:
        while poller.latest() is None and not stop.is_set():
            time.sleep(0.2)
        recorder = SessionRecorder(cfg.paths.recorded_runs, poller.track_id, poller.own_slot,
                                   cfg.capture.fps, args.label, MemoryInputSource(reader, poller))
        loop = DrivingLoop(frames=frames, poller=poller, agent=Passive(), controller=NullController(), recorder=recorder)
        print(f"Recording to {recorder.dir}")
        loop.run(stop, hz=cfg.capture.fps)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set(); poller.stop(); frames.close(); backend.close()
        if recorder:
            recorder.close()
    return 0


def cmd_fake_server(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.testing.fake_race import FakeRace
    from ai_kart_wii.testing.fake_server import FakePipeServer

    race = FakeRace()
    race.begin_race(instant=True)
    server = FakePipeServer(race)
    server.start()
    print("Fake GameManager running (Ctrl+C to stop). The kart does not move unless something steps the race.")
    try:
        while True:
            race.step()
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        server.stop()
    return 0


def cmd_dtm_info(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.recording import dtm

    from ai_kart_wii.recording.segments import driving_segments

    movie = dtm.load(args.dtm)
    for key, value in movie.summary().items():
        print(f"{key}: {value}")
    for start, end in driving_segments(movie):
        print(f"driving segment: frames {start}-{end} ({start / 60:.1f}s - {end / 60:.1f}s, {(end - start) / 60:.1f}s)")
    return 0


def cmd_dtm_starts(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.recording.dtm import load
    from ai_kart_wii.recording.start_anchor import find_a_hold_starts

    movie = load(args.dtm)
    candidates = find_a_hold_starts(movie, min_hold_frames=round(args.min_hold * 60))
    if not candidates:
        print("No sustained A presses found. Try a smaller --min-hold value.")
        return 0
    print("Potential sustained-A onsets in DTM (not automatic countdown detection):")
    for item in candidates:
        tag = "near estimated driving start" if item.near_driving_start else "other"
        print(f"  DTM frame {item.frame:6d}  t={item.seconds:8.3f}s  "
              f"held={item.duration_frames / 60:.2f}s  [{tag}]")
    print("Check the start of the long A press against the video around countdown '2'. "
          "For precise alignment use a visually verified common event, not just proximity.")
    return 0


def cmd_import_dtm(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.recording import dtm
    from ai_kart_wii.recording.dtm_import import import_dtm
    from ai_kart_wii.recording.sync import (
        estimate_offset, horizontal_shift_series, read_video_frames, steering_signal, video_info,
    )

    movie = dtm.load(args.dtm)
    fps, video_frames = video_info(args.video)
    print(f"video: {fps:.2f} fps, {video_frames} frames; dtm: {movie.header.frame_count} VI frames")
    offset = args.offset
    if video_frames != movie.header.frame_count:
        print(f"NOTE: frame counts differ by {video_frames - movie.header.frame_count:+d}. With exactly one video image "
              "per VI frame they would match (offset 0, scale 1). Use --scale if the video was re-encoded.")
    scale = args.scale
    if (args.video_anchor_frame is None) != (args.dtm_anchor_frame is None):
        raise SystemExit("Supply both --video-anchor-frame and --dtm-anchor-frame together")
    if args.video_anchor_frame is not None:
        if args.auto_sync:
            raise SystemExit("Manual countdown anchors cannot be combined with --auto-sync")
        from ai_kart_wii.recording.start_anchor import anchor_to_offset
        offset = anchor_to_offset(args.video_anchor_frame, args.dtm_anchor_frame, scale)
        print(f"Countdown anchor: video frame {args.video_anchor_frame} <-> "
              f"DTM frame {args.dtm_anchor_frame}; using offset={offset}, scale={scale:.6f}")
        print("CAUTION: align the SAME event in both streams. The beginning of A hold is "
              "not necessarily identical to the first disappearing frame of countdown 2.")
    if args.auto_sync or args.sync_report:
        from ai_kart_wii.recording.sync import estimate_offset_windows, fit_drift

        print("Measuring sync (experimental; reads the whole video)...")
        stick = steering_signal(movie)
        shift = horizontal_shift_series(read_video_frames(args.video))
        windows = estimate_offset_windows(stick, shift, windows=args.windows)
        for w in windows:
            print(f"  video frames {w.video_start:6d}-{w.video_end:6d}: offset {w.offset_frames:+5d}  "
                  f"|r|={w.correlation:.2f} confidence={w.confidence:.2f}")
        fit = fit_drift(windows)
        if fit is None:
            print("Too little confidence to fit anything; check the footage or pass --offset/--scale.")
        else:
            print(f"fit: scale={fit.scale:.5f} (1.0 = one video image per VI frame), offset at frame 0 = {fit.offset:+.1f}")
            drifting = abs(fit.scale - 1.0) > 0.002
            if args.auto_sync:
                offset = int(round(fit.offset))
                if drifting:
                    scale = fit.scale
                print(f"Using offset={offset}, scale={scale:.5f}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0
    ranges = None
    if args.only_driving:
        from ai_kart_wii.recording.segments import driving_segments

        ranges = driving_segments(movie)
        print(f"Importing only driving segments: {ranges}")
    out = import_dtm(movie, cfg.paths.recorded_runs, video_path=args.video, video_frames=video_frames,
                     offset_frames=offset, video_fps=fps, track_id=args.track_id, label=args.label,
                     scale=scale, frame_ranges=ranges)
    print(f"Imported to {out}")
    return 0


def cmd_capture_check(cfg, args):
    import cv2
    from pathlib import Path
    source=make_frame_source(cfg)
    try:
        frame=source.grab()
        if frame is None: raise RuntimeError("Dolphin render window not found")
        path=Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path),frame.image): raise RuntimeError("Cannot save capture")
        print(f"Capture {frame.size}: {path}")
    finally: source.close()
    return 0


def cmd_train_kart(cfg,args):
    from ai_kart_wii.training.temporal import train
    from pathlib import Path
    if not args.confirm_sync: raise SystemExit("Review sync and specify --confirm-sync")
    print(train([Path(p) for p in args.run], Path(args.output or cfg.paths.models / 'kart_rgb3_v1.pt'), args.epochs,args.stride,args.max_samples,args.device))
    return 0


def cmd_review_dtm(cfg: AppConfig, args: argparse.Namespace) -> int:
    from pathlib import Path
    from ai_kart_wii.training.vision import make_review_sheet
    output = Path(args.output or (Path(args.run) / "sync_review.jpg"))
    print(f"Review sheet saved: {make_review_sheet(args.run, output)}")
    print("CAUTION: this sheet is not proof of video/DTM alignment. Compare input events against Dolphin replay.")
    return 0


def cmd_train_imitation(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.training.train_imitation import train
    from ai_kart_wii.training.dataset import list_runs
    from pathlib import Path
    if not args.confirm_sync:
        raise SystemExit("Refusing to train: verify DTM/video alignment, then supply --confirm-sync")
    runs = list_runs(args.runs or cfg.paths.recorded_runs)
    output = Path(args.output) if args.output else cfg.paths.models / "imitation_rgb_v1.pt"
    train(runs, output, epochs=args.epochs, stride=args.stride, max_samples=args.max_samples,
          batch_size=args.batch_size, device=args.device)
    print(f"Model written: {output} (offline only; live controller still uses KMP baseline)")
    return 0


def cmd_calibrate_yaw(cfg: AppConfig, args: argparse.Namespace) -> int:
    from ai_kart_wii.calibration import estimate_yaw_sign

    stop = threading.Event()
    backend = make_real_backend(cfg)
    if not connect_with_retry(backend, cfg, stop):
        return 1
    reader = RaceStateReader(backend)
    poller = StatePoller(reader, own_slot=cfg.runtime.own_slot)
    samples = []
    print(f"Drive and steer clearly left and right for {args.seconds:.0f} s...")
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        if poller.poll_once():
            s = poller.latest()
            extra = reader.read_optional(s.slot, ("StickX",))
            samples.append((float(extra.get("StickX", 0.0)), s.direction.x, s.direction.z, s.speed))
        time.sleep(0.03)
    result = estimate_yaw_sign(samples)
    print(f"{result.note} (r={result.correlation:.2f}, {result.samples_used} samples)")
    if result.positive_yaw_is_right is not None:
        print(f"Set geometry.YAW_POSITIVE_IS_RIGHT = {result.positive_yaw_is_right}")
    backend.close()
    return 0


def cmd_pad_test(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Persistent virtual pad for Dolphin mapping and input calibration.

    Full stick deflections and a circular sweep can be sent without recreating
    the XInput device. Every timed action returns to neutral, including errors.
    """
    import math
    from ai_kart_wii.control.actions import ControllerAction
    from ai_kart_wii.control.virtual_pad import ViGEmController

    if not (-1.0 <= args.steer <= 1.0) or not (0.1 <= args.seconds <= 5.0):
        raise ValueError("steer must be in [-1,1] and seconds in [0.1,5]")

    pad = ViGEmController()

    def pulse(x: float = 0.0, y: float = 0.0, *,
              buttons: frozenset[str] = frozenset(), duration: float = 1.0, l: float = 0., r: float = 0.) -> None:
        try:
            pad.apply(ControllerAction(stick_x=x, stick_y=y, buttons=buttons,l=l,r=r))
            time.sleep(duration)
        finally:
            pad.neutral()

    def circle() -> None:
        """Trace the outside edge of the left stick for Dolphin calibration."""
        try:
            # A full revolution with samples along the circumference, including
            # all four cardinal directions; no sleep before pad creation.
            for step in range(96):
                # Two full rotations with ample time for Dolphin to sample all quadrants.
                angle = 2.0 * math.pi * step / 48
                pad.apply(ControllerAction(stick_x=math.cos(angle), stick_y=math.sin(angle)))
                time.sleep(0.12)
        finally:
            pad.neutral()

    directions = {
        "right": (1.0, 0.0), "left": (-1.0, 0.0),
        "up": (0.0, 1.0), "down": (0.0, -1.0),
        "up-right": (math.sqrt(0.5), math.sqrt(0.5)),
        "up-left": (-math.sqrt(0.5), math.sqrt(0.5)),
        "down-right": (math.sqrt(0.5), -math.sqrt(0.5)),
        "down-left": (-math.sqrt(0.5), -math.sqrt(0.5)),
    }

    def show_help() -> None:
        print("left | right | up | down (full analog stick, 1 second)")
        print("up-left | up-right | down-left | down-right (diagonals)")
        print("hold-left | hold-right | hold-up | hold-down (5-second axis diagnosis)")
        print("circle (two full analog-stick rotations, ~11.5 seconds)")
        print("dpad-up | dpad-down | dpad-left | dpad-right (tricks / wheelie)")
        print("drift (R trigger) | item (L trigger) | trick (D-pad up)")
        print("gas (A for 0.5 seconds) | neutral | test | help | quit")

    try:
        print("Virtual Xbox 360 controller connected; neutral input is active.")
        print("Leave this program running while mapping/calibrating in Dolphin.")
        show_help()
        while True:
            try:
                cmd = input("pad-test> ").strip().lower()
            except EOFError:
                break
            if cmd in {"quit", "exit", "q"}:
                break
            if cmd in {"help", "?"}:
                show_help()
            elif cmd == "neutral":
                pad.neutral()
                print("Neutral.")
            elif cmd in directions:
                x, y = directions[cmd]
                pulse(x, y)
            elif cmd == "circle":
                print("Sweeping two full rotations over ~11.5 seconds...")
                circle()
            elif cmd.startswith("hold-") and cmd[5:] in directions:
                x, y = directions[cmd[5:]]
                print(f"Holding {cmd[5:]} at full deflection for 5 seconds...")
                pulse(x, y, duration=5.0)
            elif cmd.startswith("dpad-") and cmd[5:] in {"up", "down", "left", "right"}:
                pulse(buttons=frozenset({"DPAD_" + cmd[5:].upper()}), duration=0.5)
            elif cmd == "drift":
                pulse(r=1., duration=2.)
            elif cmd == "item":
                pulse(l=1., duration=2.)
            elif cmd == "trick":
                pulse(buttons=frozenset({"DPAD_UP"}), duration=.5)
            elif cmd == "gas":
                pulse(buttons=frozenset({"A"}), duration=0.5)
            elif cmd == "test":
                if not args.confirm:
                    print("Custom test requires --confirm; no input sent.")
                else:
                    pulse(args.steer, 0.0,
                          buttons=frozenset({"A"} if args.accelerate else ()),
                          duration=args.seconds)
            elif cmd:
                print("Unknown command; type help.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        pad.close()
        print("Virtual controller disconnected.")
    return 0


def cmd_map_check(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Check real GameManager.Tools track decoding, without Dolphin or IPC."""
    from ai_kart_wii.map.interface import PythonNetMapProvider
    from ai_kart_wii.map.navigation import Navigator
    from dataclasses import replace

    provider = PythonNetMapProvider(args.szs_dir or cfg.paths.szs_dir)
    track = provider.load_track(args.track_id)
    print(f"Track: {track.name} (LE-CODE ID={track.le_code_track_id})")
    print(f"Laps: {track.lap_count}; checkpoints: {len(track.checkpoints)}; "
          f"enemy groups: {len(track.enemy_paths)}; item groups: {len(track.item_paths)}")
    print(f"Enemy points: {sum(len(g.points) for g in track.enemy_paths)}; "
          f"item points: {sum(len(g.points) for g in track.item_paths)}")
    print("KCL surface query: not yet implemented in GameManager.Tools (KCL decoding exists)")
    try:
        nav = Navigator(track)
        print(f"Navigation route: {len(nav.route)} points")
    except ValueError as exc:
        print(f"Navigation route unavailable: {exc}")
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai_kart_wii")
    parser.add_argument("--config", help="JSON config file")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo"); demo.add_argument("--frames", type=int, default=3000)
    check = sub.add_parser("check"); check.add_argument("--reads", type=int, default=20)
    sub.add_parser("run")
    trial = sub.add_parser("trial-drive", help="opt-in KMP/hybrid driving for Dolphin races")
    trial.add_argument("--q-learning", action="store_true", help="learn online from race rewards; no video model required")
    trial.add_argument("--geometry-first", action="store_true", help="experimental nine-direction KCL planner and no ENPT distance penalty; separate Q table")
    trial.add_argument("--q-file", help="persistent Q table JSON (default training/models/kart_q_auto_v3.json)")
    trial.add_argument("--q-warm-start", help="initialize a new table from v2 (normal) or v3 (dynamic rewards); never overwrites the source")
    trial.add_argument("--q-evaluate", action="store_true", help="read-only greedy Q policy; no learning or auto restart")
    trial.add_argument("--epsilon", type=float, default=.15)
    trial.add_argument("--restart-progress", type=float, default=.90, help="deprecated; ignored (restart requires full lap)")
    trial.add_argument("--no-auto-restart", action="store_true")
    trial.add_argument("--periodic-items", action=argparse.BooleanOptionalAction, default=True, help="pulse item every 300 game frames (Q mode)")
    trial.add_argument("--tricks", action=argparse.BooleanOptionalAction, default=True, help="pulse D-pad on a KCL ramp launch (Q mode)")
    trial.add_argument("--item-vision", action="store_true", help="experimental HUD and hostile-color observations in capture worker")
    trial.add_argument("--own-team", choices=("blue","purple"), default="blue")
    trial.add_argument("--st-course-length", type=float, help="exact game course length for ST leader-gap diagnostics")
    trial.add_argument("--dynamic-speed-rewards", action="store_true", help="experimental ST external speed-loss compensation; new Q schema")
    trial.add_argument("--enph-branch", help="experimental SOURCE:TARGET ENPH successor override")
    trial.add_argument("--trajectory-safety", choices=("off","observe","assist"), default="off", help="experimental static KCL trajectory screening")
    trial.add_argument("--curve-aware", action="store_true", help="include a shorter lookahead steering candidate")
    trial.add_argument("--thunder-cloud-retention", action="store_true", help="experimental opponent avoidance with static KCL screening")
    trial.add_argument("--smart-items", action="store_true", help="experimental item-only policy")
    trial.add_argument("--track-opponents", action="store_true", help="diagnostic odd-slot opponent tracking at up to 20 Hz")
    trial.add_argument("--st-effects", action="store_true", help="experimental ST diagnostics and Bullet Bill control suspension")
    trial.add_argument("--item-profiles", action="store_true", help="experimental speed-aware profiles on stable Q policy; freeze learning during altered control")
    trial.add_argument("--confirmed-items-only", action="store_true", help="gate periodic L pulses on confirmed visual item (requires --item-vision)")
    trial.add_argument("--observe-vision", action="store_true", help="capture gameplay in background worker for diagnostics; no steering influence")
    trial.add_argument("--model", help="optional kart_rgb3_v1 temporal checkpoint")
    trial.add_argument("--vision-weight", type=float, default=.35)
    trial.add_argument("--learned-drift", action="store_true", help="opt in after steering-only test")
    trial.add_argument("--enable-input", action="store_true", help="allow ARM to command the kart (default: neutral dry run)")
    trial.add_argument("--track-id", type=lambda s: None if s.lower() == "auto" else int(s, 0), default=None, help="LE-CODE track ID or auto (default: auto-detect current race)")
    trial.add_argument("--szs-dir", help="path to numbered SZS files")
    trial.add_argument("--seconds", type=float, default=0.0, help="session duration in seconds; 0 = unlimited (default)")
    trial.add_argument("--hz", type=float, default=30.0, help="controller update rate (10-60 Hz)")
    trial.add_argument("--max-steer", type=float, default=0.4, help="maximum absolute steering (0.1-1.0)")
    pt = sub.add_parser("pad-test", help="safe, manual ViGEm controller mapping check")
    pt.add_argument("--confirm", action="store_true", help="explicitly send requested input")
    pt.add_argument("--steer", type=float, default=0.0, help="left=-1, right=+1")
    pt.add_argument("--accelerate", action="store_true", help="press A; requires --confirm")
    pt.add_argument("--seconds", type=float, default=1.0, help="input duration, max 5 seconds")
    mp = sub.add_parser("map-check", help="test the GameManager.Tools DLL on an SZS without Dolphin")
    mp.add_argument("track_id", type=lambda s: int(s, 0), help="LE-CODE track ID (e.g. 0x19)")
    mp.add_argument("--szs-dir", help="folder holding the numbered .szs archives")
    rec = sub.add_parser("record"); rec.add_argument("--label", default="human")
    sub.add_parser("fake-server")
    info = sub.add_parser("dtm-info"); info.add_argument("dtm")
    starts = sub.add_parser("dtm-starts", help="list long A presses as possible countdown alignment anchors")
    starts.add_argument("dtm"); starts.add_argument("--min-hold", type=float, default=0.75, help="minimum A hold in seconds")
    imp = sub.add_parser("import-dtm"); imp.add_argument("dtm"); imp.add_argument("--video", required=True)
    imp.add_argument("--offset", type=int, default=0, help="video frame v = DTM frame v + offset")
    imp.add_argument("--scale", type=float, default=1.0, help="DTM frames per video frame (1.0 = one image per VI frame)")
    imp.add_argument("--video-anchor-frame", type=int, help="video frame at a manually verified synchronization event")
    imp.add_argument("--dtm-anchor-frame", type=int, help="DTM VI frame at that same synchronization event")
    imp.add_argument("--only-driving", action="store_true", help="skip menus/waiting (see recording/segments.py)")
    imp.add_argument("--dry-run", action="store_true", help="measure/compare only, write nothing")
    imp.add_argument("--sync-report", action="store_true", help="print per-window offsets and the drift fit (no import changes)")
    imp.add_argument("--windows", type=int, default=4, help="number of video slices for the sync report")
    imp.add_argument("--auto-sync", action="store_true"); imp.add_argument("--track-id", type=int, default=None)
    imp.add_argument("--label", default="dtm")
    review = sub.add_parser("review-dtm", help="labeled frame sheet to manually inspect imported DTM/video")
    review.add_argument("run", help="imported DTM run folder containing meta.json")
    review.add_argument("--output", help="output JPG")
    review.add_argument("--count", type=int, default=12)
    ml = sub.add_parser("train-imitation", help="train offline CNN using imported and verified DTM/video runs")
    ml.add_argument("--runs", help="imported recorded_runs directory")
    ml.add_argument("--output", help="trained model output .pt")
    ml.add_argument("--epochs", type=int, default=3)
    ml.add_argument("--stride", type=int, default=6)
    ml.add_argument("--max-samples", type=int, default=2500)
    ml.add_argument("--batch-size", type=int, default=64)
    ml.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ml.add_argument("--confirm-sync", action="store_true")
    capture = sub.add_parser("capture-check"); capture.add_argument("--output", default="capture_check.png")
    kart = sub.add_parser("train-kart", help="train 3-frame model on explicit kart-only imported runs")
    kart.add_argument("--run", action="append", required=True)
    kart.add_argument("--output"); kart.add_argument("--epochs", type=int, default=5)
    kart.add_argument("--stride",type=int,default=6); kart.add_argument("--max-samples",type=int,default=4000)
    kart.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); kart.add_argument("--confirm-sync",action="store_true")
    cal = sub.add_parser("calibrate-yaw"); cal.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args(argv)

    if args.command == "trial-drive":
        if args.enph_branch:
            try:
                source,target=map(int,args.enph_branch.split(':'))
                if not (0<=source<=255 and 0<=target<=255): raise ValueError()
                args.enph_branch=(source,target)
            except ValueError: parser.error("--enph-branch requires SOURCE:TARGET group IDs")
            if not args.q_learning or not args.q_file or args.track_id is None or args.q_warm_start or args.geometry_first:
                parser.error("--enph-branch requires explicit track and Q checkpoint, stable navigation, no warm start")
        if not 0 <= args.epsilon <= 1: parser.error("epsilon must be 0..1")
        if args.dynamic_speed_rewards and not args.st_effects: parser.error("--dynamic-speed-rewards requires --st-effects")
        if args.dynamic_speed_rewards and args.q_file and Path(args.q_file).name.lower() in ("kart_q_auto_v3.json", "kart_q_items_experimental.json", "kart_q_geometry_v4.json"): parser.error("Use a new dynamic-reward checkpoint")
        if args.st_course_length is not None and (not args.st_effects or not math.isfinite(args.st_course_length) or args.st_course_length <= 0): parser.error("--st-course-length requires --st-effects and a positive finite length")
        if args.st_effects and (not args.item_profiles or not args.q_file): parser.error("--st-effects requires --item-profiles and an experimental --q-file")
        if args.st_effects and Path(args.q_file).name.lower() == "kart_q_auto_v3.json": parser.error("Use a separate experimental Q checkpoint")
        if args.item_profiles and (not args.q_learning or args.geometry_first or args.model or not args.q_file): parser.error("--item-profiles requires stable Q mode, no model, and an explicit experimental --q-file")
        if args.trajectory_safety != "off" and (not args.q_learning or args.geometry_first or args.model): parser.error("Trajectory safety requires stable Q navigation, no vision model")
        if args.curve_aware and args.trajectory_safety == "off": parser.error("--curve-aware requires trajectory safety")
        if args.thunder_cloud_retention and (not args.smart_items or args.trajectory_safety == "off"): parser.error("Thunder Cloud retention requires smart items and trajectory safety")
        if args.smart_items and (not args.item_vision or not args.st_effects or not args.track_opponents): parser.error("--smart-items requires --item-vision, --st-effects and --track-opponents")
        if args.confirmed_items_only and not args.item_vision: parser.error("--confirmed-items-only requires --item-vision")
        if args.item_vision: args.observe_vision=True
        if args.geometry_first and not args.q_learning: parser.error("--geometry-first requires --q-learning")
        if args.geometry_first and args.q_warm_start: parser.error("Geometry-first uses a new Q table; omit --q-warm-start")
        if args.q_warm_start and (not args.q_learning or args.q_evaluate): parser.error("--q-warm-start requires Q training")
        if args.q_evaluate and not args.q_learning: parser.error("--q-evaluate requires --q-learning")
        if args.q_evaluate: args.epsilon=0.; args.no_auto_restart=True
        if args.q_learning and args.model and not args.observe_vision: parser.error("Use --observe-vision with --model for diagnostic-only visual predictions in Q mode")
        if not 0 <= args.vision_weight <= .6: parser.error("--vision-weight must be 0..0.6")
        if not math.isfinite(args.seconds) or (args.seconds != 0 and args.seconds < 5):
            parser.error("--seconds must be 0 (unlimited) or a finite duration of at least 5 seconds")
        if not 10 <= args.hz <= 60 or not 0.1 <= args.max_steer <= 1.0:
            parser.error("trial-drive requires --hz 10..60, --max-steer 0.1..1.0")
    cfg = AppConfig.load(args.config)
    setup_logging(cfg.paths.logs, args.verbose or cfg.runtime.verbose_validation)
    handlers = {"capture-check":cmd_capture_check, "train-kart":cmd_train_kart, "demo": cmd_demo, "check": cmd_check, "run": cmd_run, "trial-drive": cmd_trial_drive, "record": cmd_record, "fake-server": cmd_fake_server,
                "dtm-info": cmd_dtm_info, "dtm-starts": cmd_dtm_starts, "map-check": cmd_map_check, "pad-test": cmd_pad_test, "import-dtm": cmd_import_dtm, "train-imitation": cmd_train_imitation, "review-dtm": cmd_review_dtm, "calibrate-yaw": cmd_calibrate_yaw}
    return handlers[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
