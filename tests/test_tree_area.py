import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from boundary_guard import BoundaryGuard, BoundaryUncertain, _Mapping
from models import Frame, Rect
from tree_area import TreeArea
from vision import CLIENT_HEIGHT, CLIENT_WIDTH, PROFILE, VIDEO_TITLE_HEIGHT, Vision, _find_tree_canopy


class _Image:
    def __init__(self, pixels: np.ndarray) -> None:
        self.size = (pixels.shape[1], pixels.shape[0])
        self.rgb = pixels.tobytes()


class TreeAreaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def _make_synthetic_area(self, margin: float = 1.0) -> TreeArea:
        # Simple 1:10 screen-to-ground scale centered at (960, 504)
        h_inv = np.array([
            [0.1, 0.0, -96.0],
            [0.0, 0.1, -50.4],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        # World square [90, 110] x [90, 110]
        poly = np.array([[90, 90], [110, 90], [110, 110], [90, 110]], dtype=np.float32)
        path = Path(self.temp.name) / "tree_area.npz"
        np.savez_compressed(path, screen_to_ground=h_inv, polygon_world=poly, margin=np.float64(margin))
        return TreeArea(path)

    def test_screen_point_follows_player_movement_but_rejects_unverified_rotation(self) -> None:
        area = self._make_synthetic_area(margin=1.0)
        # Player at (100, 100), North-up: screen center (960, 504) maps to (100, 100) -> inside
        self.assertTrue(area.contains_screen_point(960, 504, (100, 100), 0.0))
        # Boundary point (109.5, 100) is within margin -> rejected conservatively
        self.assertFalse(area.contains_screen_point(1055, 504, (100, 100), 0.0))
        # Player moves east to (120, 100): (100, 100) is now 200px left of center -> (760, 504)
        self.assertFalse(area.contains_screen_point(960, 504, (120, 100), 0.0))
        self.assertTrue(area.contains_screen_point(760, 504, (120, 100), 0.0))
        # This calibration has no verified evidence for rotated camera views.
        self.assertFalse(area.contains_screen_point(960, 304, (120, 100), 90.0))
        self.assertFalse(area.contains_screen_point(760, 504, (120, 100), 90.0))

    def test_missing_minimap_or_invalid_projection_fails_closed(self) -> None:
        area = self._make_synthetic_area()
        self.assertFalse(area.contains_screen_point(960, 504, None, 0.0))
        self.assertFalse(area.contains_screen_point(960, 504, (100, 100), None))

        # Perspective matrix with horizon at v = 200 (w <= 0.1 rejected)
        h_inv = np.array([
            [0.1, 0.0, -96.0],
            [0.0, 0.1, -50.4],
            [0.0, 0.005, -1.0],
        ], dtype=np.float64)
        poly = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], dtype=np.float32)
        path = Path(self.temp.name) / "horizon.npz"
        np.savez_compressed(path, screen_to_ground=h_inv, polygon_world=poly, margin=np.float64(0.0))
        horizon_area = TreeArea(path)
        self.assertIsNone(horizon_area.screen_to_world(960.0, 200.0, (100, 100), 0.0))
        self.assertFalse(horizon_area.contains_screen_point(960, 200, (100, 100), 0.0))

    def test_invalid_calibration_files_are_rejected(self) -> None:
        path = Path(self.temp.name) / "bad.npz"
        poly = np.array([[0, 0], [10, 0], [10, 10]], dtype=np.float32)
        np.savez_compressed(path, screen_to_ground=np.zeros((3, 3)), polygon_world=poly, margin=np.float64(0.0))
        with self.assertRaises(ValueError):
            TreeArea(path)

        np.savez_compressed(path, screen_to_ground=np.eye(3), polygon_world=poly[:2], margin=np.float64(0.0))
        with self.assertRaises(ValueError):
            TreeArea(path)

        np.savez_compressed(path, screen_to_ground=np.eye(3), polygon_world=poly, margin=np.float64(-1.0))
        with self.assertRaises(ValueError):
            TreeArea(path)

    def test_calibrated_profile_separates_inside_and_outside_points_across_positions(self) -> None:
        area_path = PROFILE.parent / "tree_area.npz"
        if not area_path.is_file():
            self.skipTest("Calibrated tree_area.npz is not present")
        area = TreeArea(area_path)
        # Known inside canopies from verified debug frames across (56, 68) to (144, 116)
        for pos, pt in (
            ((92, 92), (660, 287)),
            ((72, 72), (615, 606)),
            ((112, 100), (712, 368)),
            ((56, 68), (1029, 499)),
            ((144, 116), (622, 274)),
        ):
            with self.subTest(inside=pos, pt=pt):
                self.assertTrue(area.contains_screen_point(pt[0], pt[1], pos, 0.0))
        # Known outside bushes/trees from the same debug frames
        for pos, pt in (
            ((72, 72), (514, 568)),
            ((112, 100), (1097, 751)),
            ((56, 68), (657, 603)),
            ((144, 116), (1034, 594)),
        ):
            with self.subTest(outside=pos, pt=pt):
                self.assertFalse(area.contains_screen_point(pt[0], pt[1], pos, 0.0))

    def test_vision_filters_canopies_and_preferred_target_outside_tree_area(self) -> None:
        rng = np.random.default_rng(42)
        templates = {
            "empty": rng.integers(0, 256, (28, 32, 32, 3), dtype=np.uint8),
            "logs": rng.integers(0, 256, (28, 32, 32, 3), dtype=np.uint8),
            "tab": rng.integers(0, 256, (29, 30, 3), dtype=np.uint8),
            "bank_header": rng.integers(0, 256, (25, 140, 3), dtype=np.uint8),
            "hover_tree": np.zeros((14, 104, 3), dtype=np.uint8),
            "hover_bank": np.zeros((14, 114, 3), dtype=np.uint8),
            "hover_deposit": np.zeros((14, 122, 3), dtype=np.uint8),
        }
        profile = Path(self.temp.name) / "templates.npz"
        np.savez_compressed(profile, **templates)
        np.savez_compressed(Path(self.temp.name) / "build_hover.npz", build=np.zeros((14, 104, 3), dtype=np.uint8))
        area = self._make_synthetic_area(margin=1.0)
        vision = Vision(profile)
        vision.tree_area = area
        vision.route_matcher = MagicMock()
        # Closer canopy at (960, 504) is outside when player is at (120, 100);
        # farther canopy at (760, 504) is inside.
        vision.route_matcher.locate_with_candidates.return_value = ("trees", {"tree": (960, 504)})
        vision.minimap_locator = MagicMock()
        vision.minimap_locator.locate_detail.return_value = ("trees", (120, 100), 0.0)

        hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for center in ((960, 504), (760, 504)):
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            cv2.circle(mask, center, 35, 255, -1)
            selected = mask != 0
            hsv[selected, 0] = 35
            hsv[selected, 1] = 180
            hsv[selected, 2] = rng.integers(50, 110, selected.sum(), dtype=np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        bounds = Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT)

        obs = vision.detect(Frame(bounds, _Image(image), 1))
        self.assertIsNotNone(obs.tree)
        self.assertLess(abs(obs.tree.left - 760), 5)
        self.assertLess(abs(obs.tree.top - 504), 5)

        # If minimap angle is unknown, refuse to pick any tree
        vision.minimap_locator.locate_detail.return_value = ("trees", (120, 100), None)
        obs_unknown = vision.detect(Frame(bounds, _Image(image), 2))
        self.assertIsNone(obs_unknown.tree)

        # Missing area calibration must never enable unrestricted tree selection.
        vision.minimap_locator.locate_detail.return_value = ("trees", (120, 100), 0.0)
        vision.tree_area = None
        obs_missing = vision.detect(Frame(bounds, _Image(image), 3))
        self.assertIsNone(obs_missing.tree)

        # Direct helper check: preferred point outside polygon is ignored
        direct = _find_tree_canopy(
            image, (960, 504), contains=lambda x, y: area.contains_screen_point(x, y, (120, 100), 0.0),
        )
        self.assertIsNotNone(direct)
        self.assertLess(abs(direct.left - 760), 5)


class BoundaryGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = BoundaryGuard.__new__(BoundaryGuard)
        self.guard.area = MagicMock()
        self.guard.sift = MagicMock()
        self.guard.sift.detectAndCompute.return_value = ([], np.ones((1, 128), dtype=np.float32))
        self.guard.keypoints = []
        self.guard.descriptors = np.ones((1, 128), dtype=np.float32)
        self.guard.anchors = {}
        self.guard.reference_anchors = []
        self.guard._last_verified = None
        self.guard._fit = MagicMock(return_value=(np.eye(3), 100))
        self.guard._mapping = MagicMock(return_value=_Mapping(np.eye(3), 100, 2.0))
        self.guard._inside = MagicMock(return_value=True)
        self.image = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        self.tree = Rect(900, 500, 1, 1)

    def test_selects_another_candidate_only_after_rejecting_boundary_point(self) -> None:
        alternative = Rect(1050, 500, 1, 1)
        self.guard._inside.side_effect = [False, True]
        with patch("boundary_guard._find_tree_canopy", return_value=alternative) as find:
            result = self.guard.select(self.image, (108, 100), self.tree, frozenset())
        self.assertEqual(result, alternative)
        self.assertIn((900, 500), find.call_args.kwargs["rejected_points"])

    def test_local_fallback_requires_three_matching_anchors(self) -> None:
        anchor = ([], np.ones((1, 128), dtype=np.float32), np.eye(3))
        self.guard.anchors = {(100, 100): anchor, (104, 100): anchor}
        self.guard._fit.side_effect = [BoundaryUncertain("direct"), (np.eye(3), 100), (np.eye(3), 100)]
        with self.assertRaisesRegex(BoundaryUncertain, r"Direct match failed \(direct\).*only 2"):
            self.guard.select(self.image, (120, 100), self.tree, frozenset())
        self.guard.anchors = {(100, 100): anchor, (104, 100): anchor, (108, 100): anchor}
        self.guard._fit.side_effect = [
            BoundaryUncertain("direct"), (np.eye(3), 100), (np.eye(3), 100), (np.eye(3), 100),
        ]
        self.assertEqual(self.guard.select(self.image, (120, 100), self.tree, frozenset()), self.tree)

    def test_search_does_not_stop_after_five_rejected_boundary_candidates(self) -> None:
        candidates = [Rect(900 + i * 10, 500, 1, 1) for i in range(7)]
        self.guard._inside.side_effect = lambda _matrix, tree: tree == candidates[-1]
        self.guard.area.contains_screen_point.return_value = True
        with patch("boundary_guard._find_tree_canopy") as find:
            def choose(_image, rejected_points, *, contains):
                return next((t for t in candidates
                             if (t.left, t.top) not in rejected_points
                             and contains(t.left, t.top)), None)
            find.side_effect = choose
            result = self.guard.select(self.image, (108, 100), candidates[0], frozenset())
        self.assertEqual(result, candidates[-1])

    def test_reference_right_edge_candidate_passes_actual_guards(self) -> None:
        path = PROFILE.parent.parent / "tree_area_2.png"
        image = cv2.imread(str(path))
        self.assertIsNotNone(image)
        image = cv2.cvtColor(image[23:23 + CLIENT_HEIGHT, :CLIENT_WIDTH], cv2.COLOR_BGR2RGB)
        area = TreeArea(PROFILE.parent / "tree_area.npz")
        guard = BoundaryGuard(path, area)
        point = (1553, 436)
        position = (92, 92)
        tree = _find_tree_canopy(
            image, point, contains=lambda x, y: area.contains_screen_point(x, y, position, 0.0),
        )
        self.assertEqual(tree, Rect(*point, 1, 1))
        self.assertEqual(guard.select(image, position, tree, frozenset()), tree)

    def test_reference_profile_includes_new_red_line_at_logged_location(self) -> None:
        area = TreeArea(PROFILE.parent / "tree_area.npz")
        self.assertTrue(area.contains_world_point((152, 64)))
        self.assertFalse(area.contains_world_point((184, 140)))
        BoundaryGuard(PROFILE.parent.parent / "tree_area_2.png", area)

    def test_reference_profile_rejects_mismatched_polygon_with_same_vertex_count(self) -> None:
        area = TreeArea(PROFILE.parent / "tree_area.npz")
        area.polygon_world[0, 0] += 10
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            BoundaryGuard(PROFILE.parent.parent / "tree_area_2.png", area)

    def test_direct_match_skips_anchors_and_stationary_frame_reuses_verification(self) -> None:
        anchor = ([], np.ones((1, 128), dtype=np.float32), np.eye(3))
        self.guard.reference_anchors = [anchor, anchor, anchor]
        self.assertEqual(self.guard.select(self.image, (108, 100), self.tree, frozenset()), self.tree)
        # Direct match succeeded -> should only call _fit once (no anchor calls).
        self.assertEqual(self.guard._fit.call_count, 1)
        # Stationary second call with same position/tree/view -> reuses cache without SIFT.
        self.assertEqual(self.guard.select(self.image, (108, 100), self.tree, frozenset()), self.tree)
        self.assertEqual(self.guard.sift.detectAndCompute.call_count, 1)

    def test_blank_scene_is_rejected(self) -> None:
        self.guard.sift.detectAndCompute.return_value = ([], None)
        with self.assertRaises(BoundaryUncertain):
            self.guard.select(self.image, (108, 100), self.tree, frozenset())

    def test_invalid_reference_anchor_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "anchors.npz"
            np.savez_compressed(
                path, points_0=np.zeros((1, 2), dtype=np.float32),
                descriptors_0=np.zeros((1, 128), dtype=np.float32),
                position_0=np.array([108, 96], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                self.guard._load_reference_anchors(path)


if __name__ == "__main__":
    unittest.main()
