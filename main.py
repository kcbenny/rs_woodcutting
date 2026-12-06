from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from boundary_guard import BoundaryGuard, BoundaryUncertain
from capture import WindowCapture
from input_ctrl import InputController
from minimap_vision import TREES_ROUTE
from models import Activity, Frame, Observation
from safety import EmergencyStop
from state_machine import Settings, State, StateMachine
from vision import Vision

log = logging.getLogger(__name__)


def _live_tree_observation(
    frame: Frame, obs: Observation, vision: Vision, machine: StateMachine, guard: BoundaryGuard,
) -> Observation:
    if machine.state is not State.CHOPPING:
        return obs
    if machine._pending is not None or obs.inventory_full is True:
        return obs
    if obs.tree is None or obs.at_trees is not True:
        return obs
    if obs.minimap_position is None or vision._prev_angle != 0.0:
        raise BoundaryUncertain("Tree-area position or angle is unknown")
    image = np.frombuffer(frame.image.rgb, dtype=np.uint8).reshape(
        frame.image.size[1], frame.image.size[0], 3,
    )
    tree = guard.select(image, obs.minimap_position, obs.tree, machine.rejected_tree_points)
    if tree != obs.tree:
        machine._cancel_hover()
        machine._counts.pop("tree_target", None)
        vision._prev_tree_point = (tree.left, tree.top)
        log.info("Boundary check rejected %s; checking alternative %s", obs.tree, tree)
        return replace(obs, tree=tree)
    return obs


def _live_start_issue(obs: Observation, angle: float | None) -> str | None:
    if obs.minimap_position is None:
        return "Minimap position could not be verified"
    if angle != 0.0:
        return "Camera angle is unknown or not calibrated"
    if obs.at_trees is not True:
        return "Player is not confirmed in the tree area"
    if obs.bank_open is not False:
        return "Close the bank and open the inventory"
    if obs.inventory_slots is None or obs.log_count is None:
        return "Inventory contents could not be verified"
    if (len(obs.inventory_slots) != 28
            or any(slot not in ("logs", "empty") for slot in obs.inventory_slots)
            or obs.log_count != obs.inventory_slots.count("logs")):
        return "Inventory must contain only logs or empty slots"
    return None


def _try_recenter_tree_area(obs: Observation, vision: Vision, machine: StateMachine) -> bool:
    if (vision.minimap_locator is None or obs.at_trees is not True or obs.scene_candidate != "trees"
            or obs.bank_open is not False or obs.inventory_full is not False
            or obs.minimap_position is None or vision._prev_angle != 0.0):
        return False
    prior_waypoints = frozenset(wp_id for wp_id, _ in TREES_ROUTE[:-1])
    waypoint_id, waypoint_rect, waypoint_reached, distance = vision.minimap_locator.route_step(
        obs.minimap_position, 0.0, "trees", prior_waypoints,
    )
    if (waypoint_id != TREES_ROUTE[-1][0] or waypoint_reached is not False
            or waypoint_rect is None or distance is None):
        return False
    if not machine.recenter_at_trees(prior_waypoints):
        return False
    log.info(
        "Tree-area check uncertain at %s; walking back to %s (distance=%.1f)",
        obs.minimap_position, waypoint_id, distance,
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="OSRS woodcutting bot (dry run by default)")
    parser.add_argument("--window-title", required=True, help="Unique, case-insensitive title fragment")
    parser.add_argument("--live", action="store_true", help="Enable supervised real input")
    parser.add_argument("--interval", type=float, default=0.25, help="Seconds between observations")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.interval <= 0:
        parser.error("--interval must be positive")

    vision = Vision()
    if args.live and not vision.ready:
        log.error("Live input requires all visual, route, tree-area and bank digit calibrations.")
        return 2

    stop = EmergencyStop()
    capture: WindowCapture | None = None
    frame: Frame | None = None
    try:
        guard = None
        if args.live:
            assert vision.tree_area is not None
            guard = BoundaryGuard(Path(__file__).resolve().parent / "tree_area_2.png", vision.tree_area)
        capture = WindowCapture(args.window_title)
        stop.start()
        clicker = InputController(capture, stop.event, live=args.live)

        def save_error(reason: str, failed_frame: Frame) -> None:
            assert capture is not None
            name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".png"
            capture.save_debug(failed_frame, Path("debug") / name)
            log.warning("Saved debug screenshot for %s: %s", reason, name)

        machine = StateMachine(
            clicker, Settings(max_errors=1) if args.live else Settings(), on_error=save_error,
        )
        log.info("Started %s mode. Press F12 or Ctrl+C to stop.", "LIVE" if args.live else "DRY RUN")
        for seconds in range(5, 0, -1):
            log.info("Starting in %d seconds; switch to the game window.", seconds)
            if stop.event.wait(1):
                log.info("Stopped before starting.")
                return 0
        start_deadline = time.monotonic() + 30.0
        start_signature = None
        started = not args.live
        uncertain_frames = 0
        last_recenter_progress: tuple[int, int] | None = None
        while not stop.event.is_set() and machine.state is not State.STOPPED:
            if not capture.is_foreground():
                raise RuntimeError("Game window is not the foreground window")
            frame = capture.grab()
            goal = (
                "bank" if machine.state is State.WALK_TO_BANK
                else "trees" if machine.state is State.WALK_TO_TREES
                else None
            )
            obs = vision.detect(
                frame, goal=goal, finished_waypoints=machine.finished_waypoints,
                rejected_tree_points=machine.rejected_tree_points,
                use_route_matcher=(machine.state is State.BANKING),
            )
            if not started:
                issue = _live_start_issue(obs, vision._prev_angle)
                if issue is not None:
                    raise RuntimeError(f"Live start refused: {issue}")
                signature = (obs.minimap_position, obs.inventory_slots)
                if obs.activity is Activity.IDLE and signature == start_signature:
                    started = True
                    log.info("Live start confirmed: position=%s logs=%s", obs.minimap_position, obs.log_count)
                else:
                    start_signature = signature if obs.activity is Activity.IDLE else None
                    if time.monotonic() >= start_deadline:
                        raise RuntimeError("Live start did not reach a stable idle state")
                    stop.event.wait(args.interval)
                    continue
            if guard is not None:
                try:
                    obs = _live_tree_observation(frame, obs, vision, machine, guard)
                except BoundaryUncertain as error:
                    machine._cancel_hover()
                    machine._counts.pop("tree_target", None)
                    uncertain_frames += 1
                    log.warning("Tree-area check uncertain (%d/5): %s", uncertain_frames, error)
                    if uncertain_frames >= 5:
                        progress = (machine.confirmed_logs, machine.bank_trips)
                        if last_recenter_progress != progress and _try_recenter_tree_area(obs, vision, machine):
                            last_recenter_progress = progress
                            uncertain_frames = 0
                            stop.event.wait(args.interval)
                            continue
                        raise RuntimeError("Tree-area check remained uncertain") from error
                    stop.event.wait(args.interval)
                    continue
                uncertain_frames = 0
            if stop.event.is_set() or not capture.is_foreground():
                break
            machine.step(frame, obs)
            stop.event.wait(args.interval)
        log.info(
            "Stopped: state=%s tree_attempts=%d confirmed_logs=%d bank_trips=%d",
            machine.state.name, machine.chop_attempts, machine.confirmed_logs, machine.bank_trips,
        )
        return 1 if machine.state is State.STOPPED else 0
    except KeyboardInterrupt:
        log.warning("Stopped by Ctrl+C")
        return 0
    except Exception:
        log.exception("Stopped because of an error")
        if capture is not None and frame is not None:
            try:
                name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".png"
                capture.save_debug(frame, Path("debug") / name)
                log.warning("Saved last captured frame: %s", name)
            except Exception:
                log.exception("Could not save debug screenshot")
        return 1
    finally:
        stop.close()
        if capture is not None:
            capture.close()


if __name__ == "__main__":
    sys.exit(main())
