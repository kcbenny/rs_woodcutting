import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from minimap_vision import MINIMAP_CENTER_X, MINIMAP_CENTER_Y, MINIMAP_RADIUS
from models import Frame, Rect
from vision import CLIENT_HEIGHT, CLIENT_WIDTH, VIDEO_TITLE_HEIGHT, PROFILE, Vision, _find_tree_canopy


class Image:
    def __init__(self, pixels):
        self.size = (pixels.shape[1], pixels.shape[0])
        self.rgb = pixels.tobytes()


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        rng = np.random.default_rng(42)
        self.templates = {
            "empty": rng.integers(0, 256, (28, 32, 32, 3), dtype=np.uint8),
            "logs": rng.integers(0, 256, (28, 32, 32, 3), dtype=np.uint8),
            "tab": rng.integers(0, 256, (29, 30, 3), dtype=np.uint8),
            "bank_header": rng.integers(0, 256, (25, 140, 3), dtype=np.uint8),
            "hover_tree": np.zeros((14, 104, 3), dtype=np.uint8),
            "hover_bank": np.zeros((14, 114, 3), dtype=np.uint8),
            "hover_deposit": np.zeros((14, 122, 3), dtype=np.uint8),
        }
        profile = Path(self.temp.name) / "templates.npz"
        np.savez_compressed(profile, **self.templates)
        np.savez_compressed(Path(self.temp.name) / "build_hover.npz",
                            build=np.zeros((14, 104, 3), dtype=np.uint8))
        self.vision = Vision(profile)
        self.vision.tree_area = MagicMock()
        self.vision.tree_area.contains_screen_point.return_value = True
        self.vision.tree_area.contains_world_point.return_value = False
        self.image = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        self.paste(1551, 999, self.templates["tab"])

    def paste(self, x, desktop_y, image):
        y = desktop_y - VIDEO_TITLE_HEIGHT
        h, w = image.shape[:2]
        self.image[y:y + h, x:x + w] = image

    def inventory(self, labels):
        for i, label in enumerate(labels):
            x = 1713 + i % 4 * 42 - 16
            y = 752 + i // 4 * 36 - 16
            template = self.templates[label][i] if label in ("logs", "empty") else np.zeros((32, 32, 3))
            self.paste(x, y, template)

    def detect(self):
        return self.vision.detect(Frame(
            Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT), Image(self.image), 1,
        ))

    def test_inventory_and_bank_are_classified_only_with_visible_panel(self):
        self.inventory(["logs"] * 28)
        observation = self.detect()
        self.assertTrue(observation.inventory_full)
        self.assertEqual(observation.log_count, 28)
        self.assertFalse(observation.bank_open)
        self.paste(1551, 999, np.zeros((29, 30, 3), dtype=np.uint8))
        observation = self.detect()
        self.assertIsNone(observation.inventory_slots)
        self.assertIsNone(observation.bank_open)
        self.paste(760, 50, self.templates["bank_header"])
        self.assertTrue(self.detect().bank_open)
        self.assertTrue(self.detect().at_bank)
        self.assertEqual(self.detect().log_count, 28)

    def test_unknown_item_does_not_count_as_empty_or_confirm_full(self):
        self.inventory(["logs"] * 27 + ["unknown"])
        observation = self.detect()
        self.assertEqual(observation.inventory_slots[-1], "unknown")
        self.assertIsNone(observation.inventory_full)
        self.assertIsNone(observation.log_count)

    def test_incorrect_client_size_is_rejected(self):
        frame = Frame(Rect(0, 0, 20, 20), Image(np.zeros((20, 20, 3), dtype=np.uint8)), 1)
        with self.assertRaises(RuntimeError):
            self.vision.detect(frame)

    def test_missing_profile_returns_unknown(self):
        vision = Vision(Path(self.temp.name) / "missing.npz")
        frame = Frame(Rect(0, 0, 20, 20), Image(np.zeros((20, 20, 3), dtype=np.uint8)), 1)
        self.assertIsNone(vision.detect(frame).inventory_full)
        self.assertFalse(vision.ready)

    def test_live_readiness_requires_all_calibrations_and_bank_digits(self):
        vision = self.vision
        vision.route_matcher = MagicMock()
        vision.minimap_locator = MagicMock()
        vision.bank_log_candidate = MagicMock()
        vision.bank_log_candidate.glyphs = {str(i): None for i in range(10)}
        self.assertTrue(vision.ready)
        vision.bank_log_candidate.glyphs.pop("0")
        self.assertFalse(vision.ready)
        vision.bank_log_candidate.glyphs["0"] = None
        vision.tree_area = None
        self.assertFalse(vision.ready)

    def test_missing_minimap_does_not_use_main_view_as_scene(self):
        class RouteMatcher:
            def locate_with_candidates(self, image):
                return "trees", {}

        self.vision.route_matcher = RouteMatcher()
        self.assertIsNone(self.detect().scene_candidate)

    def test_tree_region_includes_projected_red_line_beyond_old_box(self):
        self.vision.minimap_locator = MagicMock()
        self.vision.minimap_locator.is_bank_position.return_value = False
        self.vision.minimap_locator.locate_detail.return_value = (None, (152, 64), 0.0)
        self.vision.tree_area.contains_world_point.return_value = True
        self.assertTrue(self.detect().at_trees)
        self.vision.minimap_locator.is_bank_position.return_value = True
        self.assertFalse(self.detect().at_trees)
        self.vision.minimap_locator.is_bank_position.return_value = False
        self.vision.minimap_locator.locate_detail.return_value = ("bank", (152, 64), 0.0)
        self.assertFalse(self.detect().at_trees)
        self.vision.minimap_locator.locate_detail.return_value = (None, (152, 64), None)
        self.assertFalse(self.detect().at_trees)

    def test_latest_stop_capture_is_inside_projected_tree_region(self):
        fixture = PROFILE.parent.parent / "debug" / "20261206-215013-287489.png"
        if not fixture.is_file():
            self.skipTest("Live stop screenshot is not present")
        image = cv2.imread(str(fixture))
        self.assertIsNotNone(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        vision = Vision(PROFILE)
        obs = vision.detect(Frame(Rect(0, 0, CLIENT_WIDTH, CLIENT_HEIGHT), Image(image), 1),
                            use_route_matcher=False)
        self.assertEqual(obs.minimap_position, (152, 64))
        self.assertTrue(obs.at_trees)
        self.assertIsNotNone(obs.tree)

    def test_route_identifies_the_final_tree_waypoint(self):
        self.vision.minimap_locator = MagicMock()
        self.vision.minimap_locator.locate_detail.return_value = ("trees", (108, 100), 0.0)
        self.vision.minimap_locator.route_step.return_value = ("to-trees-2", None, True, 0.0)
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)
        obs = self.vision.detect(Frame(bounds, Image(self.image), 1), goal="trees")
        self.assertTrue(obs.waypoint_is_final)
        self.vision.minimap_locator.route_step.return_value = ("to-trees-1", None, True, 0.0)
        obs = self.vision.detect(Frame(bounds, Image(self.image), 2), goal="trees")
        self.assertFalse(obs.waypoint_is_final)

    def test_real_tree_view_and_empty_inventory_with_changed_tab_color(self):
        fixture = Path(__file__).parent / "fixtures" / "tree_view_snapshot.npz"
        with np.load(fixture, allow_pickle=False) as data:
            image = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
            image[37:837, :1600] = data["scene"][:, :, None]
            image[
                MINIMAP_CENTER_Y - MINIMAP_RADIUS:MINIMAP_CENTER_Y + MINIMAP_RADIUS + 1,
                MINIMAP_CENTER_X - MINIMAP_RADIUS:MINIMAP_CENTER_X + MINIMAP_RADIUS + 1,
            ] = data["minimap"]
            image[999 - VIDEO_TITLE_HEIGHT:1028 - VIDEO_TITLE_HEIGHT, 1551:1581] = data["tab"]
            for i, slot in enumerate(data["slots"]):
                x = 1713 + i % 4 * 42 - 16
                y = 752 + i // 4 * 36 - 16 - VIDEO_TITLE_HEIGHT
                image[y:y + 32, x:x + 32] = slot
        vision = Vision(PROFILE)
        obs = vision.detect(Frame(Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT), Image(image), 1))
        self.assertEqual(obs.scene_candidate, "trees")
        self.assertIsNotNone(obs.minimap_position)
        self.assertTrue(obs.at_trees)
        self.assertFalse(obs.at_bank)
        self.assertEqual(obs.log_count, 0)
        self.assertFalse(obs.inventory_full)
        self.assertEqual(obs.inventory_slots, ("empty",) * 28)
        self.assertIsNone(obs.tree)

    def test_real_bank_title_is_recognised_but_partial_title_is_not(self):
        fixture = Path(__file__).parent / "fixtures" / "live_bank_header.npz"
        with np.load(fixture, allow_pickle=False) as data:
            header = data["header"].copy()
        image = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        image[27:52, 760:900] = header
        vision = Vision(PROFILE)
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)
        self.assertTrue(vision.detect(Frame(bounds, Image(image), 1)).bank_open)
        image[27:52, 856:857] = header[0:1, 96:97]
        self.assertIsNot(vision.detect(Frame(bounds, Image(image), 2)).bank_open, True)
        image[27:52, 760:900] = vision.templates["bank_header"]
        image[27:52, 856:857] = vision.templates["bank_header"][0:1, 96:97]
        self.assertIsNot(vision.detect(Frame(bounds, Image(image), 3)).bank_open, True)

    def test_build_bush_hover_is_not_a_tree(self):
        vision = Vision(PROFILE)
        with np.load(PROFILE.parent / "build_hover.npz", allow_pickle=False) as data:
            text = data["build"]
        image = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        image[5:19, :104] = text
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)
        self.assertEqual(vision.detect(Frame(bounds, Image(image), 1)).hover, "not_tree")
        image[5:19, :10] = 0
        self.assertIsNone(vision.detect(Frame(bounds, Image(image), 2)).hover)
        image[5:19, :104] = vision.templates["hover_tree"]
        self.assertEqual(vision.detect(Frame(bounds, Image(image), 3)).hover, "tree")

    def test_red_tab_without_matching_inventory_icon_stays_unknown(self):
        self.paste(1551, 999, np.full((29, 30, 3), [160, 30, 30], dtype=np.uint8))
        self.inventory(["empty"] * 28)
        self.assertIsNone(self.detect().inventory_slots)

    def test_stationary_target_jitter_is_locked_but_movement_or_large_shift_updates(self):
        class StubRouteMatcher:
            def __init__(self):
                self.point = (975, 574)

            def locate_with_candidates(self, image):
                return "trees", {"tree": self.point}

        class StubMinimap:
            def __init__(self):
                self.detail = ("trees", (108, 96), 0.0)

            def locate_detail(self, image):
                return self.detail

        route = StubRouteMatcher()
        minimap = StubMinimap()
        self.vision.route_matcher = route
        self.vision.minimap_locator = minimap
        canopy = patch(
            "vision._find_tree_canopy",
            side_effect=lambda image, point, rejected, *, contains: Rect(*point, 1, 1),
        )
        canopy.start()
        self.addCleanup(canopy.stop)
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)

        # Frame 1: initial target
        obs1 = self.vision.detect(Frame(bounds, Image(self.image), 1))
        self.assertEqual(obs1.tree_candidate, (975, 574))
        self.assertEqual(obs1.tree, Rect(975, 574, 1, 1))

        # Frame 2: stationary + ORB jitter (<= 40 px) -> stays locked
        route.point = (960, 567)
        obs2 = self.vision.detect(Frame(bounds, Image(self.image), 2))
        self.assertEqual(obs2.tree_candidate, (975, 574))
        self.assertEqual(obs2.tree, Rect(975, 574, 1, 1))

        # Frame 3: player moves on minimap -> updates immediately
        minimap.detail = ("trees", (110, 96), 0.0)
        route.point = (971, 569)
        obs3 = self.vision.detect(Frame(bounds, Image(self.image), 3))
        self.assertEqual(obs3.tree_candidate, (971, 569))

        # Frame 4: camera rotates -> updates immediately
        minimap.detail = ("trees", (110, 96), 5.0)
        route.point = (973, 570)
        obs4 = self.vision.detect(Frame(bounds, Image(self.image), 4))
        self.assertEqual(obs4.tree_candidate, (973, 570))

        # Frame 5: viewport changes (e.g. zoom/pitch) while minimap unchanged -> updates immediately
        changed = self.image.copy()
        changed[37:837, :1600] = 60
        route.point = (978, 572)
        obs5 = self.vision.detect(Frame(bounds, Image(changed), 5))
        self.assertEqual(obs5.tree_candidate, (978, 572))

        # Frame 6: stationary + large shift (> 40 px) -> not suppressed
        route.point = (1030, 572)
        obs6 = self.vision.detect(Frame(bounds, Image(changed), 6))
        self.assertEqual(obs6.tree_candidate, (1030, 572))

    def test_removed_tree_candidate_falls_back_to_another_canopy(self):
        rng = np.random.default_rng(42)
        hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for center in ((900, 520), (1060, 480)):
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            cv2.circle(mask, center, 35, 255, -1)
            selected = mask != 0
            hsv[selected, 0] = 35
            hsv[selected, 1] = 180
            hsv[selected, 2] = rng.integers(50, 110, selected.sum(), dtype=np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self.assertEqual(_find_tree_canopy(image, (900, 520)), Rect(900, 520, 1, 1))

        cv2.circle(hsv, (900, 520), 40, (0, 0, 0), -1)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        fallback = _find_tree_canopy(image, (900, 520))
        self.assertIsNotNone(fallback)
        self.assertLess(abs(fallback.left + fallback.width // 2 - 1060), 5)
        self.assertLess(abs(fallback.top + fallback.height // 2 - 480), 5)

        self.assertIsNone(_find_tree_canopy(np.zeros_like(image), (900, 520)))

    def test_clipped_canopy_is_not_selected_over_an_intact_candidate(self):
        rng = np.random.default_rng(42)
        hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for center in ((990, 810), (600, 520)):
            region = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH), dtype=np.uint8)
            cv2.circle(region, center, 40, 1, -1)
            selected = region.astype(bool)
            hsv[selected, 0] = 37
            hsv[selected, 1] = 180
            hsv[selected, 2] = rng.integers(50, 110, selected.sum(), dtype=np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        tree = _find_tree_canopy(image, (990, 810))
        self.assertIsNotNone(tree)
        self.assertLess(abs(tree.left - 600), 5)
        self.assertLess(abs(tree.top - 520), 5)

    def test_reference_canopy_crossing_old_right_edge_is_searchable(self):
        reference = cv2.imread(str(PROFILE.parent.parent / "tree_area_2.png"))
        self.assertIsNotNone(reference)
        image = cv2.cvtColor(reference[23:23 + CLIENT_HEIGHT, :CLIENT_WIDTH], cv2.COLOR_BGR2RGB)
        target = (1553, 436)
        self.assertEqual(_find_tree_canopy(image, target, contains=lambda x, y: (x, y) == target),
                         Rect(*target, 1, 1))

    def test_rejected_canopy_candidate_is_not_selected_again(self):
        rng = np.random.default_rng(42)
        hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for center in ((900, 520), (1060, 480)):
            region = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH), dtype=np.uint8)
            cv2.circle(region, center, 40, 1, -1)
            selected = region.astype(bool)
            hsv[selected, 0] = 37
            hsv[selected, 1] = 180
            hsv[selected, 2] = rng.integers(50, 110, selected.sum(), dtype=np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        tree = _find_tree_canopy(image, (900, 520), frozenset({(900, 520)}))
        self.assertIsNotNone(tree)
        self.assertLess(abs(tree.left - 1060), 5)
        self.assertLess(abs(tree.top - 480), 5)

    def test_detect_replaces_projected_target_when_canopy_disappears(self):
        rng = np.random.default_rng(42)
        hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for center in ((900, 520), (1060, 480)):
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            cv2.circle(mask, center, 35, 255, -1)
            selected = mask != 0
            hsv[selected, 0] = 35
            hsv[selected, 1] = 180
            hsv[selected, 2] = rng.integers(50, 110, selected.sum(), dtype=np.uint8)
        self.vision.route_matcher = MagicMock()
        self.vision.route_matcher.locate_with_candidates.return_value = ("trees", {"tree": (900, 520)})
        self.vision.minimap_locator = MagicMock()
        self.vision.minimap_locator.locate_detail.return_value = ("trees", (108, 96), 0.0)
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)

        def detect(sequence):
            image = self.image.copy()
            trees = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            selected = np.any(trees != 0, axis=2)
            image[selected] = trees[selected]
            return self.vision.detect(Frame(bounds, Image(image), sequence))

        self.assertEqual(detect(1).tree, Rect(900, 520, 1, 1))
        cv2.circle(hsv, (900, 520), 40, (0, 0, 0), -1)
        obs = detect(2)
        self.assertEqual(obs.tree_candidate, (900, 520))
        self.assertIsNotNone(obs.tree)
        self.assertLess(abs(obs.tree.left + obs.tree.width // 2 - 1060), 5)
        self.assertLess(abs(obs.tree.top + obs.tree.height // 2 - 480), 5)

    def test_detect_keeps_visible_fallback_when_projection_enters_same_canopy(self):
        rng = np.random.default_rng(42)
        values = rng.integers(50, 110, (CLIENT_HEIGHT, CLIENT_WIDTH), dtype=np.uint8)
        self.vision.route_matcher = MagicMock()
        self.vision.route_matcher.locate_with_candidates.return_value = ("trees", {"tree": (981, 448)})
        self.vision.minimap_locator = MagicMock()
        self.vision.minimap_locator.locate_detail.return_value = ("trees", (108, 96), 0.0)
        bounds = Rect(0, 23, CLIENT_WIDTH, CLIENT_HEIGHT)

        def detect(sequence, radius):
            mask = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH), dtype=np.uint8)
            cv2.circle(mask, (947, 448), radius, 255, -1)
            selected = mask != 0
            hsv = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
            hsv[selected, 0] = 35
            hsv[selected, 1] = 180
            hsv[selected, 2] = values[selected]
            trees = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            image = self.image.copy()
            image[selected] = trees[selected]
            return self.vision.detect(Frame(bounds, Image(image), sequence))

        first = detect(1, 29)
        self.assertIsNotNone(first.tree)
        self.assertLess(abs(first.tree.left - 947), 5)
        self.assertEqual(detect(2, 36).tree, first.tree)
        self.assertEqual(detect(3, 29).tree, first.tree)


if __name__ == "__main__":
    unittest.main()
