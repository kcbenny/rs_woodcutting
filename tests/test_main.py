import unittest
from unittest.mock import MagicMock, patch

import main
from boundary_guard import BoundaryUncertain
from minimap_vision import TREES_ROUTE
from models import Activity, Observation, Rect
from state_machine import State, StateMachine


class MainCountdownTests(unittest.TestCase):
    @patch("main.StateMachine")
    @patch("main.InputController")
    @patch("main.WindowCapture")
    @patch("main.EmergencyStop")
    @patch("main.Vision")
    def test_countdown_finishes_before_foreground_check(
        self, _vision, emergency_stop, window_capture, _input_controller, _state_machine,
    ):
        stop = emergency_stop.return_value
        stop.event.wait.return_value = False
        stop.event.is_set.side_effect = [False, True]

        def check_foreground():
            self.assertEqual(stop.event.wait.call_count, 5)
            return True

        window_capture.return_value.is_foreground.side_effect = check_foreground
        with patch("sys.argv", ["main.py", "--window-title", "game"]):
            self.assertEqual(main.main(), 0)
        window_capture.return_value.is_foreground.assert_called_once()
        window_capture.return_value.grab.assert_called_once()
        stop.close.assert_called_once()

    @patch("main.BoundaryGuard")
    @patch("main.StateMachine")
    @patch("main.InputController")
    @patch("main.WindowCapture")
    @patch("main.EmergencyStop")
    @patch("main.Vision")
    def test_live_refuses_unapproved_inventory_before_any_action(
        self, vision, emergency_stop, window_capture, _input_controller, state_machine, _guard,
    ):
        stop = emergency_stop.return_value
        stop.event.wait.return_value = False
        stop.event.is_set.return_value = False
        window_capture.return_value.is_foreground.return_value = True
        vision.return_value._prev_angle = 0.0
        vision.return_value.detect.return_value = Observation(
            at_trees=True, bank_open=False, minimap_position=(108, 100),
            inventory_slots=("axe",) + ("empty",) * 27, log_count=0,
        )
        with patch("sys.argv", ["main.py", "--window-title", "game", "--live"]):
            self.assertEqual(main.main(), 1)
        state_machine.return_value.step.assert_not_called()
        window_capture.return_value.save_debug.assert_called_once()

    def test_pending_tree_cannot_retarget_when_log_arrives(self):
        frame = MagicMock()
        vision = MagicMock()
        machine = MagicMock()
        machine.state = State.CHOPPING
        machine._pending = "tree"
        guard = MagicMock()
        obs = Observation(tree=Rect(900, 500, 1, 1), at_trees=True, log_count=1)
        result = main._live_tree_observation(frame, obs, vision, machine, guard)
        self.assertEqual(result, obs)
        self.assertEqual(result.log_count, 1)
        guard.select.assert_not_called()

    def test_live_start_reports_unknown_minimap(self):
        obs = Observation(
            at_trees=None, bank_open=False, minimap_position=None,
            inventory_slots=("empty",) * 28, log_count=0,
        )
        self.assertEqual(main._live_start_issue(obs, None), "Minimap position could not be verified")

    def test_alternative_tree_cancels_old_hover(self):
        frame = MagicMock()
        frame.image.size = (1, 1)
        frame.image.rgb = b"\0\0\0"
        vision = MagicMock()
        vision._prev_angle = 0.0
        machine = MagicMock()
        machine.state = State.CHOPPING
        machine._pending = None
        guard = MagicMock()
        guard.select.return_value = Rect(10, 10, 1, 1)
        obs = Observation(
            tree=Rect(1, 1, 1, 1), at_trees=True, minimap_position=(108, 100),
        )
        result = main._live_tree_observation(frame, obs, vision, machine, guard)
        self.assertEqual(result.tree, guard.select.return_value)
        machine._cancel_hover.assert_called_once()
        machine._counts.pop.assert_called_once_with("tree_target", None)
        self.assertEqual(vision._prev_tree_point, (10, 10))

    @patch("main.StateMachine")
    @patch("main.InputController")
    @patch("main.WindowCapture")
    @patch("main.EmergencyStop")
    @patch("main.Vision")
    def test_emergency_stop_cancels_countdown(
        self, _vision, emergency_stop, window_capture, _input_controller, _state_machine,
    ):
        stop = emergency_stop.return_value
        stop.event.wait.return_value = True
        with patch("sys.argv", ["main.py", "--window-title", "game"]):
            self.assertEqual(main.main(), 0)
        stop.event.wait.assert_called_once_with(1)
        window_capture.return_value.is_foreground.assert_not_called()
        window_capture.return_value.grab.assert_not_called()
        stop.close.assert_called_once()

    def test_recenter_walks_back_to_final_tree_waypoint_only_when_away_from_it(self):
        vision = MagicMock()
        vision._prev_angle = 0.0
        vision.minimap_locator.route_step.return_value = ("to-trees-2", Rect(1828, 108, 5, 5), False, 45.6)
        machine = StateMachine(MagicMock())
        obs = Observation(
            at_trees=True, scene_candidate="trees", bank_open=False,
            inventory_full=False, minimap_position=(72, 72),
        )
        self.assertTrue(main._try_recenter_tree_area(obs, vision, machine))
        self.assertEqual(machine.state, State.WALK_TO_TREES)
        self.assertEqual(machine.finished_waypoints, frozenset(wp for wp, _ in TREES_ROUTE[:-1]))

        # Already within arrival radius of final waypoint: refuse to recenter.
        machine2 = StateMachine(MagicMock())
        vision.minimap_locator.route_step.return_value = ("to-trees-2", None, True, 4.0)
        self.assertFalse(main._try_recenter_tree_area(obs, vision, machine2))
        self.assertEqual(machine2.state, State.CHOPPING)

    def test_recenter_does_not_assume_route_is_safe_from_expanded_region(self):
        vision = MagicMock()
        vision._prev_angle = 0.0
        vision.minimap_locator.route_step.return_value = ("to-trees-2", Rect(1828, 108, 5, 5), False, 45.6)
        machine = StateMachine(MagicMock())
        obs = Observation(at_trees=True, scene_candidate=None, bank_open=False,
                          inventory_full=False, minimap_position=(152, 64))
        self.assertFalse(main._try_recenter_tree_area(obs, vision, machine))
        self.assertEqual(machine.state, State.CHOPPING)

    @patch("main.BoundaryGuard")
    @patch("main.InputController")
    @patch("main.WindowCapture")
    @patch("main.EmergencyStop")
    @patch("main.Vision")
    def test_live_recenters_once_on_boundary_uncertainty_then_stops_without_progress(
        self, vision_cls, emergency_stop, window_capture, _input_controller, guard_cls,
    ):
        stop = emergency_stop.return_value
        stop.event.wait.return_value = False
        stop.event.is_set.return_value = False
        window_capture.return_value.is_foreground.return_value = True
        frame = MagicMock()
        frame.sequence = 0
        frame.image.size = (1, 1)
        frame.image.rgb = b"\0\0\0"

        def next_frame():
            f = MagicMock()
            frame.sequence += 1
            f.sequence = frame.sequence
            f.bounds = Rect(0, 23, 1920, 1009)
            f.image.size = (1, 1)
            f.image.rgb = b"\0\0\0"
            return f

        window_capture.return_value.grab.side_effect = next_frame
        vision = vision_cls.return_value
        vision.ready = True
        vision._prev_angle = 0.0
        vision.minimap_locator.route_step.return_value = ("to-trees-2", Rect(1828, 108, 5, 5), False, 45.6)

        edge_obs = Observation(
            at_trees=True, scene_candidate="trees", bank_open=False,
            inventory_full=False, minimap_position=(72, 72),
            inventory_slots=("empty",) * 28, log_count=0, activity=Activity.IDLE,
            tree=Rect(922, 487, 1, 1),
        )
        arrived_obs = Observation(
            at_trees=True, bank_open=False, inventory_full=False, minimap_position=(108, 100),
            inventory_slots=("empty",) * 28, log_count=0, activity=Activity.IDLE,
            waypoint_id="to-trees-2", waypoint_reached=True, waypoint_is_final=True,
            tree=Rect(922, 487, 1, 1),
        )

        def fake_detect(_frame, *, goal=None, **_kwargs):
            return arrived_obs if goal == "trees" else edge_obs

        vision.detect.side_effect = fake_detect
        guard_cls.return_value.select.side_effect = BoundaryUncertain("edge")
        with patch("sys.argv", ["main.py", "--window-title", "game", "--live"]):
            self.assertEqual(main.main(), 1)
        # 5 uncertain frames trigger recenter -> 2 frames arrive back at CHOPPING -> 5 more stop without recentering again.
        self.assertEqual(guard_cls.return_value.select.call_count, 10)
        self.assertEqual(vision.minimap_locator.route_step.call_count, 1)
