import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from minimap_vision import (
    MINIMAP_CENTER_X,
    MINIMAP_CENTER_Y,
    MINIMAP_RADIUS,
    MinimapLocator,
)


class MinimapVisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        rng = np.random.default_rng(123)
        # Smooth colored terrain-like texture so rotations interpolate cleanly.
        raw = rng.integers(30, 180, (260, 300, 3), dtype=np.uint8)
        self.atlas = cv2.GaussianBlur(raw, (5, 5), 0)
        self.valid = np.ones((260, 300), dtype=np.uint8)
        self.path = Path(self.temp.name) / "minimap_atlas.npz"
        np.savez_compressed(
            self.path,
            atlas=self.atlas,
            valid=self.valid,
            trees_box=np.array([70, 70, 120, 120], dtype=np.int32),
            bank_box=np.array([180, 150, 220, 190], dtype=np.int32),
        )
        self.locator = MinimapLocator(self.path)

    def make_client(self, cx: int, cy: int, angle_deg: float = 0.0) -> np.ndarray:
        r = MINIMAP_RADIUS
        crop = self.atlas[cy - r:cy + r + 1, cx - r:cx + r + 1].copy()
        if angle_deg != 0.0:
            center = (crop.shape[1] / 2.0, crop.shape[0] / 2.0)
            matrix = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
            crop = cv2.warpAffine(crop, matrix, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR)
        client = np.zeros((1009, 1920, 3), dtype=np.uint8)
        client[
            MINIMAP_CENTER_Y - r:MINIMAP_CENTER_Y + r + 1,
            MINIMAP_CENTER_X - r:MINIMAP_CENTER_X + r + 1,
        ] = crop
        return client

    def test_locates_trees_bank_and_intermediate_path(self):
        self.assertEqual(self.locator.locate(self.make_client(95, 95)), ("trees", (95, 95)))
        self.assertEqual(self.locator.locate(self.make_client(200, 170)), ("bank", (200, 170)))
        self.assertEqual(self.locator.locate(self.make_client(150, 130)), (None, (150, 130)))

    def test_overlapping_zones_do_not_choose_a_scene(self):
        self.locator.bank_box = (80, 80, 130, 130)
        self.assertEqual(self.locator.locate(self.make_client(95, 95)), (None, (95, 95)))

    def test_route_step_computes_clamped_minimap_click_and_arrival(self):
        # Far from to-bank-1 (156, 112): should clamp step <= 56px and stay inside minimap.
        wp_id, rect, reached, distance = self.locator.route_step((80, 80), 0.0, "bank")
        self.assertEqual(wp_id, "to-bank-1")
        self.assertFalse(reached)
        self.assertAlmostEqual(distance, (76 ** 2 + 32 ** 2) ** 0.5)
        self.assertIsNotNone(rect)
        dx = (rect.left + 2) - MINIMAP_CENTER_X
        dy = (rect.top + 2) - MINIMAP_CENTER_Y
        self.assertLessEqual(dx * dx + dy * dy, 57 * 57)
        self.assertGreater(dx, 0)
        self.assertGreater(dy, 0)

        # Within arrival radius of to-bank-1: marks reached=True.
        wp_id, rect, reached, distance = self.locator.route_step((154, 110), 0.0, "bank")
        self.assertEqual((wp_id, rect, reached), ("to-bank-1", None, True))
        self.assertAlmostEqual(distance, 8 ** 0.5)

        # Skipping finished to-bank-1 advances to to-bank-2.
        wp_id, rect, reached, _ = self.locator.route_step((154, 110), 90.0, "bank", frozenset({"to-bank-1"}))
        self.assertEqual(wp_id, "to-bank-2")
        self.assertFalse(reached)
        self.assertIsNotNone(rect)

    def test_recovers_rotated_camera_and_ignores_dynamic_dots(self):
        client = self.make_client(100, 100, angle_deg=30.0)
        # Draw a few dynamic yellow NPC dots and a red flag inside the minimap.
        client[MINIMAP_CENTER_Y - 15:MINIMAP_CENTER_Y - 11, MINIMAP_CENTER_X + 10:MINIMAP_CENTER_X + 14] = (255, 255, 0)
        client[MINIMAP_CENTER_Y + 12:MINIMAP_CENTER_Y + 18, MINIMAP_CENTER_X - 18:MINIMAP_CENTER_X - 14] = (220, 20, 20)
        scene, pos = self.locator.locate(client)
        self.assertEqual(scene, "trees")
        self.assertIsNotNone(pos)
        self.assertLessEqual(abs(pos[0] - 100), 2)
        self.assertLessEqual(abs(pos[1] - 100), 2)

    def test_blank_unrelated_or_occluded_minimap_returns_unknown(self):
        blank = np.zeros((1009, 1920, 3), dtype=np.uint8)
        self.assertEqual(self.locator.locate(blank), (None, None))
        rng = np.random.default_rng(999)
        unrelated = np.zeros((1009, 1920, 3), dtype=np.uint8)
        r = MINIMAP_RADIUS
        unrelated[
            MINIMAP_CENTER_Y - r:MINIMAP_CENTER_Y + r + 1,
            MINIMAP_CENTER_X - r:MINIMAP_CENTER_X + r + 1,
        ] = rng.integers(0, 256, (2 * r + 1, 2 * r + 1, 3), dtype=np.uint8)
        self.assertEqual(self.locator.locate(unrelated), (None, None))
        # Mostly yellow-occluded minimap is rejected.
        occluded = self.make_client(95, 95)
        occluded[
            MINIMAP_CENTER_Y - r:MINIMAP_CENTER_Y + r + 1,
            MINIMAP_CENTER_X - r:MINIMAP_CENTER_X + r + 1,
        ] = (255, 255, 0)
        self.assertEqual(self.locator.locate(occluded), (None, None))

    def test_fractionally_shifted_live_minimaps_recover_stable_position(self):
        profile = Path(__file__).resolve().parents[1] / "wood_profile" / "minimap_atlas.npz"
        fixture = Path(__file__).parent / "fixtures" / "minimap_fractional_alignment.npz"
        locator = MinimapLocator(profile)
        with np.load(fixture, allow_pickle=False) as data:
            minimaps = data["minimaps"].copy()
        for minimap in minimaps:
            image = np.zeros((1009, 1920, 3), dtype=np.uint8)
            image[
                MINIMAP_CENTER_Y - MINIMAP_RADIUS:MINIMAP_CENTER_Y + MINIMAP_RADIUS + 1,
                MINIMAP_CENTER_X - MINIMAP_RADIUS:MINIMAP_CENTER_X + MINIMAP_RADIUS + 1,
            ] = minimap
            with self.subTest():
                self.assertIsNone(locator._match_at_angle(minimap, 0.0))
                self.assertEqual(locator.locate_detail(image), ("trees", (116, 91), 0.0))

    def test_subpixel_matching_rejects_disagreement(self):
        minimap = np.zeros((137, 137, 3), dtype=np.uint8)
        candidates = [(0.8, 0.4, 95, 95)] * 4 + [(0.8, 0.4, 150, 150)] * 4
        with patch.object(self.locator, "_match_at_angle", side_effect=candidates):
            self.assertIsNone(self.locator._match_subpixel(minimap))

    def test_wrong_resolution_is_rejected(self):
        with self.assertRaises(ValueError):
            self.locator.locate(np.zeros((500, 500, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
