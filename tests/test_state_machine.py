from dataclasses import replace
import threading
import unittest
from unittest.mock import MagicMock, patch

from input_ctrl import InputController
from models import Activity, Frame, Observation, Rect
from state_machine import Settings, State, StateMachine


class Image:
    rgb = b""
    size = (1, 1)


class FakeClicker:
    def __init__(self):
        self.clicks = []
        self.hovers = []
        self.holds = []

    def click(self, target, captured_bounds, *, hold=False):
        self.clicks.append((target, captured_bounds))
        self.holds.append(hold)

    def hover(self, target, captured_bounds):
        point = Rect(target.left + (target.width - 1) // 2, target.top + (target.height - 1) // 2, 1, 1)
        self.hovers.append((point, captured_bounds))
        return point

    def click_hovered(self, point, captured_bounds):
        self.clicks.append((point, captured_bounds))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.clicker = FakeClicker()
        self.bounds = Rect(10, 20, 800, 600)
        self.sequence = 0
        self.target = Rect(10, 10, 10, 10)
        self.machine = StateMachine(
            self.clicker,
            Settings(action_timeout=3, state_timeout=10, recovery_delay=1, max_errors=2),
            clock=self.clock,
        )

    def tick(self, obs, count=1, delay=0.5):
        for _ in range(count):
            self.sequence += 1
            frame = Frame(self.bounds, Image(), self.sequence)
            self.machine.step(frame, obs)
            self.clock.now += delay

    def test_confirmed_cycle(self):
        self.tick(Observation(inventory_full=True), 2)
        self.assertEqual(self.machine.state, State.WALK_TO_BANK)
        self.tick(Observation(at_bank=True), 2)
        self.assertEqual(self.machine.state, State.BANKING)

        self.tick(Observation(bank_open=False, activity=Activity.IDLE, bank=self.target, hover="bank"), 4)
        self.assertEqual(len(self.clicker.clicks), 1)
        before = ("logs",) * 28
        empty = ("empty",) * 28
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target, inventory_slots=before,
            bank_log_count=10, hover="deposit",
        ), 5)
        self.assertEqual(len(self.clicker.clicks), 2)
        self.tick(Observation(
            bank_open=True, deposit_verified=True, close_bank=self.target, inventory_slots=empty,
            bank_log_count=38,
        ), 3)
        self.assertEqual(len(self.clicker.clicks), 3)
        self.tick(Observation(bank_open=False), 2)
        self.assertEqual(self.machine.state, State.WALK_TO_TREES)
        self.assertEqual(self.machine.bank_trips, 1)
        self.tick(Observation(at_trees=True, waypoint_id="last", waypoint_reached=True,
                              waypoint_is_final=True), 2)
        self.assertEqual(self.machine.state, State.CHOPPING)

    def test_return_continues_through_tree_region_to_final_waypoint(self):
        self.machine.state = State.WALK_TO_TREES
        edge = Observation(at_trees=True, activity=Activity.IDLE, waypoint_id="middle", waypoint_reached=True,
                           waypoint_is_final=False)
        self.tick(edge, 2)
        self.assertEqual(self.machine.state, State.WALK_TO_TREES)
        self.assertIn("middle", self.machine.finished_waypoints)

        final = Observation(at_trees=True, activity=Activity.IDLE, waypoint_id="last", waypoint_reached=True,
                            waypoint_is_final=True)
        self.tick(final, 1)
        self.assertEqual(self.machine.state, State.WALK_TO_TREES)
        self.tick(final, 1)
        self.assertEqual(self.machine.state, State.CHOPPING)

    def test_return_waits_for_confirmed_tree_region_at_final_waypoint(self):
        self.machine.state = State.WALK_TO_TREES
        final = Observation(at_trees=False, activity=Activity.IDLE, waypoint_id="last",
                            waypoint_reached=True, waypoint_is_final=True)
        self.tick(final, 3)
        self.assertEqual(self.machine.state, State.WALK_TO_TREES)
        self.assertNotIn("last", self.machine.finished_waypoints)
        self.tick(replace(final, at_trees=True), 2)
        self.assertEqual(self.machine.state, State.CHOPPING)

    def test_unknown_and_transient_values_never_trigger_actions(self):
        self.tick(Observation(inventory_full=True), 1)
        self.tick(Observation(), 1)
        self.tick(Observation(inventory_full=True), 1)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(self.clicker.clicks, [])

    def test_unprompted_chopping_activity_does_not_prevent_no_progress_timeout(self):
        self.machine = StateMachine(
            self.clicker,
            Settings(action_timeout=3, state_timeout=10, recovery_delay=1, max_errors=1),
            clock=self.clock,
        )
        for _ in range(8):
            self.tick(Observation(activity=Activity.CHOPPING), 2)
            self.tick(Observation(activity=Activity.IDLE), 2)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(self.clicker.clicks, [])

    def test_tree_waits_for_confirmed_action_instead_of_clicking_repeatedly(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree")
        self.tick(idle, 5)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(idle, 6)
        self.assertEqual(self.machine.state, State.RECOVER)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_tree_does_not_rehover_after_motion_before_chopping(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree")
        moving = replace(idle, activity=Activity.MOVING)
        self.tick(idle, 5)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(moving, 2)
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.hovers), 1)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_chopping_then_idle_does_not_retarget_before_log_is_confirmed(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree", log_count=0)
        self.tick(idle, 4)
        self.tick(replace(idle, activity=Activity.CHOPPING), 2)
        self.tick(idle, 3)
        self.assertEqual(len(self.clicker.hovers), 1)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(replace(idle, log_count=1), 2)
        self.assertEqual(len(self.clicker.hovers), 2)

    def test_started_tree_without_confirmed_log_eventually_stops(self):
        self.machine = StateMachine(
            self.clicker, Settings(action_timeout=3, state_timeout=10, max_errors=1),
            clock=self.clock,
        )
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree", log_count=0)
        self.tick(idle, 4)
        self.tick(replace(idle, activity=Activity.CHOPPING), 2)
        self.tick(idle, 22)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_idle_while_chopping_allows_retarget_after_idle_timeout(self):
        tree_a = self.target
        tree_b = Rect(50, 50, 10, 10)
        tree_c = Rect(90, 90, 10, 10)
        idle_a = Observation(inventory_full=False, bank_open=False, at_trees=True,
                             minimap_position=(108, 100), activity=Activity.IDLE,
                             tree=tree_a, hover="tree", log_count=0)
        self.tick(idle_a, 4)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(replace(idle_a, activity=Activity.CHOPPING), 2)
        # A changed candidate is not proof that the original tree disappeared.
        idle_b = replace(idle_a, tree=tree_b)
        self.tick(idle_b, 11)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 2)
        # Confirmed idle allows another selection beyond the state timeout.
        self.tick(replace(idle_b, activity=Activity.CHOPPING), 2)
        idle_c = replace(idle_a, tree=tree_c)
        self.tick(idle_c, 11)
        self.assertGreater(self.clock.now, self.machine.settings.state_timeout)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 3)

    def test_confirmed_log_gain_completes_pending_tree_click(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree", log_count=0)
        self.tick(idle, 5)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(replace(idle, log_count=1), 4)
        self.assertEqual(self.machine.confirmed_logs, 1)
        self.assertEqual(len(self.clicker.clicks), 2)
        self.assertEqual(self.machine.state, State.CHOPPING)

    def test_moving_longer_than_action_timeout_is_not_immediately_a_failure(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
                              waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0), 2)
        self.tick(Observation(activity=Activity.MOVING), 9)
        self.assertEqual(self.machine.state, State.WALK_TO_BANK)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.assertEqual(self.clicker.holds, [True])

    def test_tree_movement_past_action_timeout_does_not_stop_or_reclick(self):
        self.machine = StateMachine(
            self.clicker, Settings(action_timeout=3, state_timeout=10, max_errors=1),
            clock=self.clock,
        )
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.tick(replace(idle, activity=Activity.MOVING), 8)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_first_movement_frame_at_tree_timeout_can_be_confirmed(self):
        self.machine = StateMachine(
            self.clicker, Settings(action_timeout=3, state_timeout=10, max_errors=1),
            clock=self.clock,
        )
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.clock.now = self.machine._pending_since + self.machine.settings.action_timeout
        self.tick(replace(idle, activity=Activity.MOVING), 2)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_tree_idle_without_chopping_reselects_after_continuous_idle(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.tick(idle, 5)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.assertEqual(self.machine._pending, "tree")
        self.tick(idle, 5)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertIn((14, 14), self.machine.rejected_tree_points)
        self.assertEqual(len(self.clicker.clicks), 1)
        other = replace(idle, tree=Rect(50, 50, 1, 1))
        self.tick(other, 4)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_idle_without_candidates_waits_and_retries_unresponsive_tree(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.tick(idle, 10)
        self.assertIn((14, 14), self.machine.rejected_tree_points)
        self.tick(replace(idle, tree=None), 24)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertGreater(self.clock.now, self.machine.settings.state_timeout)
        self.assertNotIn((14, 14), self.machine.rejected_tree_points)
        self.tick(idle, 4)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_waiting_without_candidates_does_not_mask_unknown_position(self):
        self.machine = StateMachine(
            self.clicker, Settings(action_timeout=3, state_timeout=10, max_errors=1),
            clock=self.clock,
        )
        self.tick(Observation(inventory_full=False, bank_open=False, at_trees=True,
                              activity=Activity.IDLE, tree=None), 22)
        self.assertEqual(self.machine.state, State.STOPPED)

    def test_tree_idle_timer_is_interrupted_by_unknown_activity(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.tick(replace(idle, activity=Activity.CHOPPING), 2)
        other = replace(idle, tree=Rect(50, 50, 1, 1))
        self.tick(other, 5)
        self.tick(replace(other, activity=Activity.UNKNOWN), 1)
        self.tick(other, 4)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_idle_after_chopping_does_not_require_a_changed_screen_target(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        self.tick(replace(idle, activity=Activity.CHOPPING), 2)
        self.tick(idle, 11)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_idle_outside_tree_zone_does_not_trigger_reselection(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           minimap_position=(108, 100), activity=Activity.IDLE,
                           tree=self.target, hover="tree")
        self.tick(idle, 4)
        outside = replace(idle, at_trees=False, minimap_position=(152, 64), tree=None)
        self.tick(replace(outside, activity=Activity.MOVING), 2)
        self.tick(outside, 8)
        self.assertNotEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_unverified_deposit_stops_instead_of_repeating_it(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        before = ("logs",) * 28
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target, inventory_slots=before,
            bank_log_count=0, hover="deposit",
        ), 5)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target, inventory_slots=before,
            bank_log_count=0, hover="deposit",
        ), 7)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_reused_frame_cannot_confirm_or_continue(self):
        frame = Frame(self.bounds, Image(), 1)
        self.machine.step(frame, Observation(inventory_full=True))
        with self.assertRaises(RuntimeError):
            self.machine.step(frame, Observation(inventory_full=True))
        self.assertEqual(self.machine.state, State.CHOPPING)

    def test_intermediate_route_progress_requires_verified_arrival(self):
        self.tick(Observation(inventory_full=True), 2)
        idle = Observation(activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
                           waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0)
        self.tick(idle, 2)
        self.tick(Observation(activity=Activity.MOVING), 2)
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(Observation(waypoint_id="bank-1", waypoint_reached=True), 2)
        self.tick(Observation(
            activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-2",
            waypoint_reached=False, minimap_position=(100, 100), waypoint_distance=30.0,
        ), 2)
        self.assertEqual(len(self.clicker.clicks), 2)
        self.tick(Observation(activity=Activity.MOVING), 8)
        self.assertEqual(self.machine.state, State.WALK_TO_BANK)

    def test_already_reached_route_waypoint_advances_without_click(self):
        self.tick(Observation(inventory_full=True), 2)
        reached = Observation(
            activity=Activity.IDLE, waypoint_id="bank-1", waypoint_reached=True,
        )
        self.tick(reached, 2)
        self.assertIn("bank-1", self.machine.finished_waypoints)
        self.assertEqual(self.clicker.clicks, [])

    def test_route_can_continue_after_a_confirmed_partial_step(self):
        self.tick(Observation(inventory_full=True), 2)
        start = Observation(
            activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
            waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0,
        )
        self.tick(start, 2)
        self.tick(replace(start, activity=Activity.MOVING, minimap_position=(90, 90),
                          waypoint_distance=68.0), 2)
        self.tick(replace(start, minimap_position=(100, 100), waypoint_distance=55.0), 3)
        self.assertNotIn("bank-1", self.machine.finished_waypoints)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_partial_step_does_not_retry_without_confirmed_closer_position(self):
        for distance in (None, 82.0, 90.0):
            with self.subTest(distance=distance):
                self.setUp()
                self.tick(Observation(inventory_full=True), 2)
                start = Observation(
                    activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
                    waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0,
                )
                self.tick(start, 2)
                self.tick(replace(start, activity=Activity.MOVING), 2)
                self.tick(replace(start, minimap_position=(85, 85), waypoint_distance=distance), 3)
                self.assertEqual(len(self.clicker.clicks), 1)

    def test_completed_waypoint_is_not_clicked_again_and_unverified_route_stops(self):
        self.tick(Observation(inventory_full=True), 2)
        idle = Observation(activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
                           waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0)
        self.tick(idle, 2)
        self.tick(Observation(waypoint_id="bank-1", waypoint_reached=True), 2)
        self.tick(idle, 22)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.assertEqual(self.machine.state, State.STOPPED)

    def test_waypoint_click_requires_stable_target_and_location(self):
        self.tick(Observation(inventory_full=True), 2)
        idle = Observation(activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
                           waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0)
        self.tick(idle)
        self.tick(replace(idle, waypoint=Rect(20, 20, 5, 5)))
        self.tick(replace(idle, minimap_position=(81, 80)))
        self.assertEqual(self.clicker.clicks, [])
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_unresponsive_waypoint_click_retries_once_then_stops(self):
        self.tick(Observation(inventory_full=True), 2)
        idle = Observation(
            activity=Activity.IDLE, waypoint=self.target, waypoint_id="bank-1",
            waypoint_reached=False, minimap_position=(80, 80), waypoint_distance=82.0,
        )
        # First click at tick 2, action_timeout=3s expires after 6 more ticks (3.0s) -> retry cleared
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.clicks), 1)
        self.tick(idle, 6)
        self.assertEqual(self.machine.state, State.WALK_TO_BANK)
        self.assertEqual(len(self.clicker.clicks), 1)
        # Re-confirms stable target/position for 2 ticks -> second click
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.clicks), 2)
        # Second click also sees no movement -> fatal stop, no third click
        self.tick(idle, 6)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_unrecognised_inventory_never_deposits(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target,
            inventory_slots=("logs",) * 27 + ("food",),
            bank_log_count=0,
        ), 3)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(len(self.clicker.clicks), 0)

    def test_unknown_inventory_never_deposits(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        self.tick(Observation(bank_open=True, deposit_verified=False, deposit=self.target), 6)
        self.assertEqual(len(self.clicker.clicks), 0)

    def test_deposit_requires_new_empty_inventory_even_if_detector_claims_success(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        before = ("logs",) * 28
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target, inventory_slots=before,
            bank_log_count=0, hover="deposit",
        ), 5)
        self.tick(Observation(
            bank_open=True, deposit_verified=True, close_bank=self.target, inventory_slots=before,
            bank_log_count=28,
        ), 7)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_deposit_needs_a_confirmed_bank_log_count_before_clicking(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        for value in (None, -1, True, 10, None, 10):
            self.tick(Observation(
                bank_open=True, deposit_verified=False, deposit=self.target,
                inventory_slots=("logs",) * 28, bank_log_count=value,
            ))
        self.assertEqual(self.clicker.clicks, [])

    def test_partial_inventory_requires_its_exact_deposit_count(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target,
            inventory_slots=("logs",) * 27 + ("empty",), bank_log_count=10, hover="deposit",
        ), 5)
        self.tick(Observation(
            bank_open=True, deposit_verified=True, close_bank=self.target,
            inventory_slots=("empty",) * 28, bank_log_count=37,
        ), 3)
        self.assertEqual(len(self.clicker.clicks), 2)

    def test_deposit_needs_exact_bank_log_increase_after_clicking(self):
        for after in (None, 10, 37, 39):
            with self.subTest(after=after):
                self.setUp()
                self.tick(Observation(inventory_full=True), 2)
                self.tick(Observation(at_bank=True), 2)
                self.tick(Observation(
                    bank_open=True, deposit_verified=False, deposit=self.target,
                    inventory_slots=("logs",) * 28, bank_log_count=10, hover="deposit",
                ), 5)
                self.tick(Observation(
                    bank_open=True, deposit_verified=True, close_bank=self.target,
                    inventory_slots=("empty",) * 28, bank_log_count=after,
                ), 7)
                self.assertEqual(self.machine.state, State.STOPPED)
                self.assertEqual(len(self.clicker.clicks), 1)

    def test_hover_requires_new_matching_observations(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree")
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.hovers), 1)
        self.assertEqual(self.clicker.clicks, [])
        self.tick(Observation(inventory_full=False, bank_open=False, at_trees=True,
                              activity=Activity.IDLE, tree=self.target, hover="bank"), 2)
        self.assertEqual(self.clicker.clicks, [])
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_changed_target_cannot_use_an_old_hover(self):
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=self.target, hover="tree",
        ), 2)
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=Rect(30, 30, 10, 10), hover="tree",
        ))
        self.assertEqual(self.machine.state, State.RECOVER)
        self.assertEqual(self.clicker.clicks, [])

    def test_disappeared_tree_cancels_old_hover_and_rechecks_new_tree(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="tree")
        self.tick(idle, 3)
        next_tree = Rect(50, 50, 10, 10)
        changed = replace(idle, tree=next_tree, hover=None)
        self.tick(changed)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(len(self.clicker.hovers), 1)
        self.assertEqual(self.clicker.clicks, [])
        self.tick(changed)
        self.assertEqual(len(self.clicker.hovers), 2)
        self.assertEqual(self.clicker.clicks, [])
        self.tick(replace(changed, hover="tree"), 2)
        self.assertEqual(self.clicker.clicks, [self.clicker.hovers[-1]])

    def test_initial_tree_hover_requires_a_stable_target(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover=None)
        self.tick(idle)
        changed = replace(idle, tree=Rect(50, 50, 10, 10))
        self.tick(changed)
        self.assertEqual(self.clicker.hovers, [])
        self.tick(changed)
        self.assertEqual(len(self.clicker.hovers), 1)

    def test_small_target_shift_is_rehovered_before_clicking(self):
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=self.target, hover="tree",
        ), 2)
        shifted = Rect(13, 12, 10, 10)
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=shifted, hover="tree",
        ))
        self.assertEqual(len(self.clicker.hovers), 2)
        self.assertEqual(self.clicker.clicks, [])
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=shifted, hover="tree",
        ), 2)
        self.assertEqual(self.clicker.clicks, [self.clicker.hovers[-1]])

    def test_expired_hover_cannot_click_even_when_text_matches(self):
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=self.target, hover="tree",
        ), 3)
        self.clock.now += 3
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE, tree=self.target, hover="tree",
        ))
        self.assertEqual(self.machine.state, State.RECOVER)
        self.assertEqual(self.clicker.clicks, [])

    def test_unverified_tree_hover_is_rejected_before_trying_another(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover=None)
        self.tick(idle, 3)
        self.clock.now += 3
        self.tick(idle)
        self.assertEqual(self.machine.state, State.CHOPPING)
        self.assertEqual(self.machine.rejected_tree_points, frozenset({(14, 14)}))
        self.assertEqual(self.clicker.clicks, [])
        self.tick(idle, 2)
        self.assertEqual(len(self.clicker.hovers), 1)
        other = replace(idle, tree=Rect(50, 50, 10, 10))
        self.tick(other, 2)
        self.assertEqual(len(self.clicker.hovers), 2)
        self.tick(replace(other, hover="tree"), 2)
        self.assertEqual(self.clicker.clicks, [self.clicker.hovers[-1]])

    def test_confirmed_non_tree_hover_is_rejected_without_waiting(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover="not_tree")
        self.tick(idle, 3)
        self.assertEqual(self.machine.rejected_tree_points, frozenset())
        self.tick(idle)
        self.assertEqual(self.machine.rejected_tree_points, frozenset({(14, 14)}))
        self.assertEqual(self.clicker.clicks, [])

    def test_one_non_tree_hover_does_not_override_confirmed_tree(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover=None)
        self.tick(idle, 2)
        self.tick(replace(idle, hover="not_tree"))
        self.tick(replace(idle, hover="tree"))
        self.assertEqual(self.machine.rejected_tree_points, frozenset())
        self.tick(replace(idle, hover="tree"))
        self.assertEqual(len(self.clicker.clicks), 1)

    def test_activity_flicker_does_not_restart_unverified_tree_hover(self):
        idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                           activity=Activity.IDLE, tree=self.target, hover=None)
        self.tick(idle, 3)
        for _ in range(4):
            self.tick(replace(idle, activity=Activity.CHOPPING))
            self.tick(idle)
        self.assertIn((14, 14), self.machine.rejected_tree_points)
        self.assertEqual(len(self.clicker.hovers), 1)
        self.assertEqual(self.clicker.clicks, [])

    def test_repeated_unverified_tree_candidates_stop_for_recovery(self):
        self.machine = StateMachine(
            self.clicker, Settings(action_timeout=1, state_timeout=60, recovery_delay=1, max_errors=2),
            clock=self.clock,
        )
        for offset in range(5):
            idle = Observation(
                inventory_full=False, bank_open=False, at_trees=True, activity=Activity.IDLE,
                tree=Rect(10 + offset * 40, 10, 10, 10), hover=None,
            )
            self.tick(idle, 2)
            self.clock.now += 1
            self.tick(idle)
        self.assertEqual(self.machine.state, State.RECOVER)
        self.assertEqual(self.clicker.clicks, [])

    def test_tree_hover_requires_confirmed_area_and_closed_bank(self):
        for at_trees, bank_open in ((None, False), (False, False), (True, None), (True, True)):
            self.tick(Observation(
                inventory_full=False, bank_open=bank_open, at_trees=at_trees,
                activity=Activity.IDLE, tree=self.target, hover="tree",
            ), 2)
        self.assertEqual(self.clicker.hovers, [])
        self.assertEqual(self.clicker.clicks, [])
        self.tick(Observation(
            inventory_full=False, bank_open=False, at_trees=True,
            activity=Activity.IDLE, tree=self.target, hover="tree",
        ), 2)
        self.assertEqual(len(self.clicker.hovers), 1)

    def test_lost_tree_conditions_require_new_hover(self):
        for field, value in (
            ("at_trees", None), ("bank_open", None), ("inventory_full", None),
            ("activity", Activity.MOVING), ("tree", None),
        ):
            with self.subTest(field=field):
                self.setUp()
                idle = Observation(inventory_full=False, bank_open=False, at_trees=True,
                                   activity=Activity.IDLE, tree=self.target, hover="tree")
                self.tick(idle, 3)
                self.assertEqual(len(self.clicker.hovers), 1)
                self.tick(replace(idle, **{field: value}))
                self.assertEqual(self.clicker.clicks, [])
                self.tick(idle, 2)
                self.assertEqual(len(self.clicker.hovers), 2)
                self.assertEqual(self.clicker.clicks, [])
                self.tick(idle, 2)
                self.assertEqual(len(self.clicker.clicks), 1)

    def test_changed_inventory_after_hover_preparation_stops_deposit(self):
        self.tick(Observation(inventory_full=True), 2)
        self.tick(Observation(at_bank=True), 2)
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target,
            inventory_slots=("logs",) * 28, bank_log_count=10, hover="deposit",
        ), 3)
        self.tick(Observation(
            bank_open=True, deposit_verified=False, deposit=self.target,
            inventory_slots=("logs",) * 27 + ("empty",), bank_log_count=10, hover="deposit",
        ), 2)
        self.assertEqual(self.machine.state, State.STOPPED)
        self.assertEqual(self.clicker.clicks, [])

    def test_failures_stop_after_limit(self):
        self.tick(Observation(), 22)
        self.assertEqual(self.machine.state, State.RECOVER)
        self.tick(Observation(), 3)
        self.tick(Observation(), 22)
        self.assertEqual(self.machine.state, State.STOPPED)

    def test_constant_chopping_without_confirmed_logs_eventually_stops(self):
        chopping = Observation(inventory_full=False, activity=Activity.CHOPPING, log_count=1)
        for _ in range(30):
            self.tick(chopping)
            if self.machine.state is State.RECOVER:
                break
        self.assertEqual(self.machine.state, State.RECOVER)
        for _ in range(30):
            self.tick(chopping)
            if self.machine.state is State.STOPPED:
                break
        self.assertEqual(self.machine.state, State.STOPPED)

    def test_confirmed_log_increase_counts_and_resets_progress_timeout(self):
        self.tick(Observation(activity=Activity.CHOPPING, log_count=1), 18)
        self.tick(Observation(activity=Activity.CHOPPING, log_count=2), 3)
        self.assertEqual(self.machine.confirmed_logs, 1)
        self.assertEqual(self.machine.state, State.CHOPPING)


class InputTests(unittest.TestCase):
    class Window:
        def __init__(self):
            self.current = Rect(10, 20, 800, 600)
            self.foreground = True

        def bounds(self):
            return self.current

        def is_foreground(self):
            return self.foreground

    def test_dry_run_checks_bounds_focus_and_stop(self):
        window = self.Window()
        stop = threading.Event()
        ctrl = InputController(window, stop)
        ctrl.click(Rect(1, 1, 5, 5), window.current)
        point = ctrl.hover(Rect(1, 1, 5, 5), window.current)
        ctrl.click_hovered(point, window.current)
        ctrl.press("left", window.current)
        with self.assertRaises(ValueError):
            ctrl.press("enter", window.current)
        with self.assertRaises(ValueError):
            ctrl.click(Rect(799, 0, 3, 5), window.current)
        with self.assertRaises(ValueError):
            ctrl.hover(Rect(799, 0, 3, 5), window.current)
        with self.assertRaises(ValueError):
            ctrl.click_hovered(Rect(1, 1, 5, 5), window.current)
        window.foreground = False
        with self.assertRaises(RuntimeError):
            ctrl.click(Rect(1, 1, 5, 5), window.current)
        window.foreground = True
        stop.set()
        with self.assertRaises(RuntimeError):
            ctrl.click(Rect(1, 1, 5, 5), window.current)
        with self.assertRaises(RuntimeError):
            ctrl.press("esc", window.current)
        with self.assertRaises(RuntimeError):
            ctrl.click_hovered(point, window.current)

    def test_live_hover_click_refuses_to_click_if_cursor_moved(self):
        window = self.Window()
        ctrl = InputController(window, threading.Event(), live=True)
        gui = MagicMock()
        with patch.dict("sys.modules", {"pyautogui": gui}):
            point = ctrl.hover(Rect(10, 10, 5, 5), window.current)
            gui.position.return_value = (0, 0)
            with self.assertRaises(RuntimeError):
                ctrl.click_hovered(point, window.current)
            gui.click.assert_not_called()
            gui.position.return_value = (window.current.left + point.left, window.current.top + point.top)
            ctrl.click_hovered(point, window.current)
            gui.click.assert_called_once()

    def test_live_held_click_releases_button_when_emergency_stop_is_requested(self):
        window = self.Window()
        stop = MagicMock()
        stop.is_set.return_value = False
        stop.wait.side_effect = [False, True]
        ctrl = InputController(window, stop, live=True)
        gui = MagicMock()
        gui.position.return_value = (11, 21)
        with patch.dict("sys.modules", {"pyautogui": gui}):
            with self.assertRaisesRegex(RuntimeError, "Emergency stop"):
                ctrl.click(Rect(1, 1, 1, 1), window.current, hold=True)
        gui.mouseDown.assert_called_once_with(button="left", _pause=False)
        gui.mouseUp.assert_called_once_with(button="left", _pause=False)
        gui.click.assert_not_called()

    def test_live_held_click_checks_pointer_and_releases(self):
        window = self.Window()
        stop = MagicMock()
        stop.is_set.return_value = False
        stop.wait.return_value = False
        ctrl = InputController(window, stop, live=True)
        gui = MagicMock()
        gui.position.return_value = (0, 0)
        with patch.dict("sys.modules", {"pyautogui": gui}):
            with self.assertRaisesRegex(RuntimeError, "Mouse moved"):
                ctrl.click(Rect(1, 1, 1, 1), window.current, hold=True)
            gui.mouseDown.assert_not_called()
            gui.position.return_value = (11, 21)
            ctrl.click(Rect(1, 1, 1, 1), window.current, hold=True)
        gui.mouseDown.assert_called_once_with(button="left", _pause=False)
        gui.mouseUp.assert_called_once_with(button="left", _pause=False)
        gui.failSafeCheck.assert_called_once()


if __name__ == "__main__":
    unittest.main()
