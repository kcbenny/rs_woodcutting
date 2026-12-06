from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Protocol

from models import Activity, Frame, Observation, Rect

log = logging.getLogger(__name__)
MAX_UNVERIFIED_TREES = 5


class State(Enum):
    CHOPPING = auto()
    WALK_TO_BANK = auto()
    BANKING = auto()
    WALK_TO_TREES = auto()
    RECOVER = auto()
    STOPPED = auto()


@dataclass(frozen=True)
class Settings:
    confirmations: int = 2
    action_timeout: float = 8.0
    state_timeout: float = 45.0
    recovery_delay: float = 2.0
    max_errors: int = 3


class Clicker(Protocol):
    def click(self, target: Rect, captured_bounds: Rect, *, hold: bool = False) -> None: ...
    def hover(self, target: Rect, captured_bounds: Rect) -> Rect: ...
    def click_hovered(self, point: Rect, captured_bounds: Rect) -> None: ...


class StateMachine:
    def __init__(
        self,
        clicker: Clicker,
        settings: Settings = Settings(),
        on_error: Callable[[str, Frame], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (settings.confirmations < 1 or settings.action_timeout <= 0
                or settings.state_timeout <= 0 or settings.recovery_delay < 0
                or settings.max_errors < 1):
            raise ValueError("Invalid state machine settings")
        self.clicker, self.settings, self.on_error, self.clock = clicker, settings, on_error, clock
        self.state = State.CHOPPING
        self.entered = clock()
        self.last_progress = self.entered
        self.errors = 0
        self.chop_attempts = 0
        self.confirmed_logs = 0
        self.bank_trips = 0
        self._last_log_count: int | None = None
        self._counts: dict[str, tuple[object, int]] = {}
        self._pending: str | None = None
        self._pending_since = 0.0
        self._pending_tree: Rect | None = None
        self._pending_tree_idle_since: float | None = None
        self._pending_tree_idle_position: tuple[int, int] | None = None
        self._pending_tree_position: tuple[int, int] | None = None
        self._saw_motion = False
        self._pending_waypoint: str | None = None
        self._pending_waypoint_distance: float | None = None
        self._waypoint_retries = 0
        self._finished_waypoints: set[str] = set()
        self._rejected_tree_points: set[tuple[int, int]] = set()
        self._unresponsive_tree_points: dict[tuple[int, int], float] = {}
        self._last_frame_sequence = 0
        self._bank_phase = "open"
        self._bank_logs_before: int | None = None
        self._deposit_logs: int | None = None
        self._resume = State.CHOPPING
        self._hover_label: str | None = None
        self._hover_target: Rect | None = None
        self._hover_point: Rect | None = None
        self._hover_bounds: Rect | None = None
        self._hover_since = 0.0
        self._hover_evidence: object = None

    @property
    def finished_waypoints(self) -> frozenset[str]:
        return frozenset(self._finished_waypoints)

    @property
    def rejected_tree_points(self) -> frozenset[tuple[int, int]]:
        now = self.clock()
        return frozenset(self._rejected_tree_points | {
            point for point, expires in self._unresponsive_tree_points.items() if expires > now
        })

    def _stable(self, name: str, value: object) -> object | None:
        if value is None or value is Activity.UNKNOWN:
            self._counts.pop(name, None)
            return None
        previous, count = self._counts.get(name, (None, 0))
        count = count + 1 if value == previous else 1
        self._counts[name] = (value, count)
        return value if count >= self.settings.confirmations else None

    def _transition(self, state: State, now: float) -> None:
        log.info("State %s -> %s", self.state.name, state.name)
        self.state, self.entered, self.last_progress = state, now, now
        self._pending, self._saw_motion = None, False
        self._pending_tree = None
        self._pending_tree_idle_since = None
        self._pending_tree_idle_position = None
        self._pending_tree_position = None
        self._pending_waypoint = None
        self._pending_waypoint_distance = None
        self._waypoint_retries = 0
        self._finished_waypoints.clear()
        self._rejected_tree_points.clear()
        self._unresponsive_tree_points.clear()
        self._hover_label, self._hover_target, self._hover_point, self._hover_bounds = None, None, None, None
        self._hover_evidence = None
        self._counts.clear()
        if state is State.BANKING:
            self._bank_phase = "open"
            self._bank_logs_before = None
            self._deposit_logs = None
        if state is State.CHOPPING:
            self._last_log_count = None

    def _fail(self, reason: str, frame: Frame, now: float, *, fatal: bool = False) -> None:
        self.errors += 1
        log.warning("%s (consecutive errors: %d)", reason, self.errors)
        if self.on_error is not None:
            self.on_error(reason, frame)
        if fatal or self.errors >= self.settings.max_errors or self._pending in ("deposit", "close"):
            self._transition(State.STOPPED, now)
        else:
            self._resume = self.state
            self._transition(State.RECOVER, now)

    def _click(self, label: str, target: Rect, frame: Frame, now: float) -> None:
        self.clicker.click(target, frame.bounds, hold=label == "waypoint")
        self._pending, self._pending_since, self._saw_motion = label, now, False

    def _cancel_hover(self) -> None:
        self._hover_label, self._hover_target, self._hover_point, self._hover_bounds = None, None, None, None
        self._hover_evidence = None
        self._counts.pop("hover", None)

    def _reject_tree_candidate(self, frame: Frame, now: float) -> None:
        assert self._hover_point is not None
        point = (self._hover_point.left, self._hover_point.top)
        self._rejected_tree_points.add(point)
        log.warning("Rejecting tree candidate with unverified hover: %s", point)
        self._cancel_hover()
        self._counts.pop("tree_target", None)
        if len(self._rejected_tree_points) >= MAX_UNVERIFIED_TREES:
            self._fail("Too many unverified tree candidates", frame, now)

    def _expire_hover(self, label: str, hover_observed: str | None, frame: Frame, now: float) -> None:
        if label == "tree" and hover_observed != "tree" and self._hover_point is not None:
            self._reject_tree_candidate(frame, now)
            return
        self._fail(f"Timed out verifying {label} hover", frame, now, fatal=label == "deposit")

    def _guarded_click(
        self, label: str, target: Rect, frame: Frame, now: float,
        hover: object | None, hover_observed: str | None, evidence: object = None,
    ) -> bool:
        if self._hover_label is None:
            self._hover_point = self.clicker.hover(target, frame.bounds)
            self._hover_label, self._hover_target, self._hover_bounds = label, target, frame.bounds
            self._hover_since, self._hover_evidence = now, evidence
            self._counts.pop("hover", None)
            return False
        if now - self._hover_since >= self.settings.action_timeout:
            self._expire_hover(label, hover_observed, frame, now)
            return False
        if (self._hover_label != label or self._hover_bounds != frame.bounds
                or self._hover_evidence != evidence or self._hover_target is None):
            self._fail(f"Target or conditions changed while verifying {label}", frame, now, fatal=label == "deposit")
            return False
        if self._hover_target != target:
            old = self._hover_target
            dx = (target.left + target.width // 2) - (old.left + old.width // 2)
            dy = (target.top + target.height // 2) - (old.top + old.height // 2)
            if dx * dx + dy * dy > 12 * 12:
                if label == "tree" and hover_observed != "tree":
                    log.info("Tree hover no longer matches; discarding the old target")
                    self._cancel_hover()
                    return False
                self._fail(f"Target moved too far while verifying {label}", frame, now, fatal=label == "deposit")
                return False
            self._hover_point = self.clicker.hover(target, frame.bounds)
            self._hover_target = target
            self._counts.pop("hover", None)
            return False
        if hover != label:
            return False
        assert self._hover_point is not None
        self.clicker.click_hovered(self._hover_point, frame.bounds)
        self._hover_label, self._hover_target, self._hover_point, self._hover_bounds = None, None, None, None
        self._hover_evidence = None
        self._pending, self._pending_since, self._saw_motion = label, now, False
        return True

    def recenter_at_trees(self, finished_waypoints: frozenset[str] | set[str]) -> bool:
        """Walk back to the final tree waypoint when chopping drifts into an unverified edge."""
        if self.state is not State.CHOPPING or self._pending is not None:
            return False
        self._transition(State.WALK_TO_TREES, self.clock())
        self._finished_waypoints.update(finished_waypoints)
        return True

    def step(self, frame: Frame, obs: Observation) -> State:
        now = self.clock()
        if self.state is State.STOPPED:
            return self.state
        if frame.sequence <= self._last_frame_sequence:
            raise RuntimeError("Capture sequence did not advance; refusing to reuse a frame")
        self._last_frame_sequence = frame.sequence
        if self.state is State.RECOVER:
            if now - self.entered >= self.settings.recovery_delay:
                self._transition(self._resume, now)
            return self.state

        full = self._stable("full", obs.inventory_full)
        bank_open = self._stable("bank_open", obs.bank_open)
        at_bank = self._stable("at_bank", obs.at_bank)
        at_trees = self._stable("at_trees", obs.at_trees)
        deposited = self._stable("deposited", obs.deposit_verified)
        slots = self._stable("inventory_slots", obs.inventory_slots)
        bank_logs = self._stable(
            "bank_log_count",
            obs.bank_log_count
            if type(obs.bank_log_count) is int and obs.bank_log_count >= 0 else None,
        )
        waypoint_reached = self._stable(
            "waypoint_reached",
            (obs.waypoint_id, obs.waypoint_reached)
            if obs.waypoint_id is not None and obs.waypoint_reached is not None else None,
        )
        waypoint_position = self._stable(
            "waypoint_position",
            (obs.waypoint_id, obs.minimap_position, obs.waypoint_distance)
            if obs.waypoint_id is not None and obs.minimap_position is not None
            and obs.waypoint_distance is not None else None,
        )
        waypoint_target = self._stable(
            "waypoint_target",
            (obs.waypoint_id, obs.waypoint)
            if obs.waypoint_id is not None and obs.waypoint is not None else None,
        )
        activity = self._stable("activity", obs.activity)
        hover = self._stable("hover", obs.hover)
        tree_target = self._stable("tree_target", obs.tree)
        tree_position = self._stable("tree_position", obs.minimap_position)
        if self.state is State.CHOPPING:
            self._unresponsive_tree_points = {
                point: expires for point, expires in self._unresponsive_tree_points.items()
                if expires > now
            }
            if obs.activity is Activity.MOVING:
                self._rejected_tree_points.clear()
                self._unresponsive_tree_points.clear()
            if (self._hover_label == "tree"
                    and (obs.at_trees is not True or obs.bank_open is not False
                         or obs.inventory_full is not False or obs.activity is Activity.MOVING
                         or obs.tree is None)):
                self._cancel_hover()
            if self._hover_label == "tree" and hover == "not_tree":
                self._reject_tree_candidate(frame, now)
                if self.state is not State.CHOPPING:
                    return self.state
            if obs.log_count is not None and obs.log_count >= 0:
                count = self._stable("log_count", obs.log_count)
                if isinstance(count, int) and not isinstance(count, bool):
                    if self._last_log_count is not None and count > self._last_log_count:
                        self.confirmed_logs += count - self._last_log_count
                        self._rejected_tree_points.clear()
                        self._unresponsive_tree_points.clear()
                        if self._pending == "tree":
                            self._pending = None
                            self._pending_tree = None
                            self._pending_tree_idle_since = None
                            self._pending_tree_idle_position = None
                            self._pending_tree_position = None
                        self.last_progress = now
                        self.errors = 0
                        log.info("Confirmed logs gained: %d", self.confirmed_logs)
                    self._last_log_count = count
            if full is True:
                self.errors = 0
                self._transition(State.WALK_TO_BANK, now)
            elif (activity is Activity.IDLE and obs.activity is Activity.IDLE
                  and at_trees is False and tree_position is not None):
                self._fail(f"Player is outside tree zone at {tree_position}", frame, now, fatal=True)
            elif activity in (Activity.MOVING, Activity.CHOPPING):
                self._pending_tree_idle_since = None
                self._pending_tree_idle_position = None
                if self._pending == "tree" and not self._saw_motion:
                    self.last_progress = now
                    self._saw_motion = True
            elif (self._pending == "tree" and activity is Activity.IDLE
                  and obs.activity is Activity.IDLE and full is False and bank_open is False
                  and at_trees is True and tree_position is not None):
                if (self._pending_tree_idle_since is None
                        or tree_position != self._pending_tree_idle_position):
                    self._pending_tree_idle_since, self._pending_tree_idle_position = now, tree_position
                elif now - self._pending_tree_idle_since >= self.settings.action_timeout:
                    if (not self._saw_motion and self._pending_tree is not None
                            and self._pending_tree_position == tree_position):
                        tree = self._pending_tree
                        point = (
                            tree.left + (tree.width - 1) // 2,
                            tree.top + (tree.height - 1) // 2,
                        )
                        self._unresponsive_tree_points[point] = now + 2 * self.settings.action_timeout
                    log.info("Tree action idle for %.1fs at %s; selecting again",
                             now - self._pending_tree_idle_since, tree_position)
                    self._pending, self._saw_motion = None, False
                    self._pending_tree = None
                    self._pending_tree_idle_since = None
                    self._pending_tree_idle_position = None
                    self._pending_tree_position = None
                    self.last_progress = now
            elif self._pending == "tree":
                self._pending_tree_idle_since = None
                self._pending_tree_idle_position = None
            elif (full is False and bank_open is False and at_trees is True
                  and activity is Activity.IDLE and self._pending is None and obs.tree
                  and (obs.tree.left + (obs.tree.width - 1) // 2,
                       obs.tree.top + (obs.tree.height - 1) // 2) not in self.rejected_tree_points
                  and (self._hover_label == "tree" or tree_target == obs.tree)):
                if self._guarded_click("tree", obs.tree, frame, now, hover, obs.hover):
                    self._pending_tree = obs.tree
                    self._pending_tree_idle_since = None
                    self._pending_tree_idle_position = None
                    self._pending_tree_position = obs.minimap_position
                    self.chop_attempts += 1
                    log.info("Tree click attempts: %d position=%s target=%s",
                             self.chop_attempts, obs.minimap_position, obs.tree)
            elif (self._pending is None and obs.tree is None and full is False
                  and bank_open is False and at_trees is True and tree_position is not None
                  and activity is Activity.IDLE and obs.activity is Activity.IDLE):
                self.last_progress = now

        elif self.state in (State.WALK_TO_BANK, State.WALK_TO_TREES):
            arrived = (
                at_bank is True if self.state is State.WALK_TO_BANK
                else at_trees is True and obs.waypoint_is_final is True
                and waypoint_reached == (obs.waypoint_id, True)
            )
            if arrived is True:
                self.errors = 0
                self._transition(
                    State.BANKING if self.state is State.WALK_TO_BANK else State.CHOPPING, now
                )
            elif (self._pending == "waypoint" and self._pending_waypoint is not None
                    and waypoint_reached == (self._pending_waypoint, True)):
                if self.state is not State.WALK_TO_TREES or obs.waypoint_is_final is not True:
                    self._finished_waypoints.add(self._pending_waypoint)
                self._pending, self._pending_waypoint, self._saw_motion = None, None, False
                self._pending_waypoint_distance = None
                self._waypoint_retries = 0
                self.last_progress = now
                self._counts.pop("waypoint_reached", None)
            elif activity is Activity.MOVING and self._pending == "waypoint":
                self._saw_motion = True
                self._waypoint_retries = 0
            elif activity is Activity.IDLE:
                if (self._pending is None and isinstance(waypoint_reached, tuple)
                        and waypoint_reached[1] is True
                        and (self.state is not State.WALK_TO_TREES or obs.waypoint_is_final is not True)
                        and waypoint_reached[0] not in self._finished_waypoints):
                    self._finished_waypoints.add(waypoint_reached[0])
                    self.last_progress = now
                    self._counts.pop("waypoint_reached", None)
                elif (self._pending == "waypoint" and self._saw_motion
                        and self._pending_waypoint_distance is not None
                        and waypoint_reached == (self._pending_waypoint, False)
                        and isinstance(waypoint_position, tuple)
                        and waypoint_position[0] == self._pending_waypoint
                        and waypoint_position[2] <= self._pending_waypoint_distance - 3.0):
                    self._pending, self._pending_waypoint, self._saw_motion = None, None, False
                    self._pending_waypoint_distance = None
                    self.last_progress = now
                elif (self._pending is None and obs.waypoint and obs.waypoint_id
                        and obs.waypoint_id not in self._finished_waypoints
                        and waypoint_reached == (obs.waypoint_id, False)
                        and waypoint_target == (obs.waypoint_id, obs.waypoint)
                        and waypoint_position == (
                            obs.waypoint_id, obs.minimap_position, obs.waypoint_distance
                        )
                        and obs.minimap_position is not None and obs.waypoint_distance is not None):
                    self._click("waypoint", obs.waypoint, frame, now)
                    self._pending_waypoint = obs.waypoint_id
                    self._pending_waypoint_distance = obs.waypoint_distance
                    self._counts.pop("waypoint_reached", None)

        elif self.state is State.BANKING:
            if self._bank_phase == "open":
                if bank_open is True:
                    self._bank_phase, self._pending = "deposit", None
                    self._hover_label, self._hover_target, self._hover_point, self._hover_bounds = None, None, None, None
                    self._hover_evidence = None
                    self.last_progress = now
                elif bank_open is False and activity is Activity.IDLE and self._pending is None and obs.bank:
                    self._guarded_click("bank", obs.bank, frame, now, hover, obs.hover)
            elif self._bank_phase == "deposit":
                if bank_open is False:
                    self._fail("Bank closed before deposit was verified", frame, now, fatal=True)
                    return self.state
                if (self._pending == "deposit" and deposited is True and bank_open is True
                        and slots == ("empty",) * 28
                        and self._bank_logs_before is not None and self._deposit_logs is not None
                        and bank_logs == self._bank_logs_before + self._deposit_logs):
                    self._bank_phase, self._pending = "close", None
                    self.last_progress = now
                elif (bank_open is True and deposited is False and self._pending is None
                        and obs.deposit and isinstance(slots, tuple)
                        and isinstance(bank_logs, int)):
                    if len(slots) != 28 or any(slot not in ("logs", "empty") for slot in slots):
                        self._fail("Inventory contains unapproved or unrecognised items", frame, now, fatal=True)
                        return self.state
                    if "logs" not in slots:
                        self._fail("No verified logs to deposit", frame, now, fatal=True)
                        return self.state
                    if self._guarded_click("deposit", obs.deposit, frame, now, hover, obs.hover, (slots, bank_logs)):
                        self._bank_logs_before = bank_logs
                        self._deposit_logs = slots.count("logs")
                        for name in ("deposited", "inventory_slots", "bank_open", "bank_log_count"):
                            self._counts.pop(name, None)
            else:
                if bank_open is False and self._pending == "close":
                    self.bank_trips += 1
                    self.errors = 0
                    log.info("Completed bank trips: %d", self.bank_trips)
                    self._transition(State.WALK_TO_TREES, now)
                elif bank_open is True and self._pending is None and obs.close_bank:
                    self._click("close", obs.close_bank, frame, now)
                    self._counts.pop("bank_open", None)

        if self.state not in (State.RECOVER, State.STOPPED):
            waiting_for_motion = (
                self._pending in ("waypoint", "tree") and self._saw_motion
                or self._pending == "tree" and self._pending_tree_idle_since is not None
                or self._pending == "tree" and obs.activity in (Activity.MOVING, Activity.CHOPPING)
            )
            if self._hover_label is not None and now - self._hover_since >= self.settings.action_timeout:
                self._expire_hover(self._hover_label, obs.hover, frame, now)
            elif (self._pending is not None and not waiting_for_motion
                    and now - self._pending_since >= self.settings.action_timeout):
                if self._pending == "waypoint" and self._waypoint_retries < 1:
                    self._waypoint_retries += 1
                    log.warning(
                        "No movement after waypoint click for %s; retrying once",
                        self._pending_waypoint,
                    )
                    self._pending, self._pending_waypoint, self._saw_motion = None, None, False
                    self._pending_waypoint_distance = None
                    for name in ("waypoint_reached", "waypoint_target", "waypoint_position"):
                        self._counts.pop(name, None)
                else:
                    self._fail(
                        f"Timed out waiting for {self._pending}", frame, now,
                        fatal=self.state in (State.WALK_TO_BANK, State.WALK_TO_TREES),
                    )
            elif now - self.last_progress >= self.settings.state_timeout:
                self._fail(
                    f"No confirmed progress in {self.state.name}", frame, now,
                    fatal=self.state in (State.WALK_TO_BANK, State.WALK_TO_TREES),
                )
        return self.state
