import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from route_vision import RouteSceneMatcher


class RouteSceneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        rng = np.random.default_rng(42)
        orb = cv2.ORB_create(nfeatures=2000)
        self.images = {}
        references = {}
        for name in ("trees_before", "bank", "trees_after"):
            image = rng.integers(0, 256, (800, 1600), dtype=np.uint8)
            self.images[name] = image
            points, descriptors = orb.detectAndCompute(image, None)
            references[f"{name}_points"] = np.float32([point.pt for point in points])
            references[f"{name}_descriptors"] = descriptors
        profile = Path(self.temp.name) / "route.npz"
        np.savez_compressed(profile, **references)
        self.matcher = RouteSceneMatcher(profile)

    def client(self, gray):
        image = np.zeros((1009, 1920, 3), dtype=np.uint8)
        image[37:837, :1600] = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return image

    def test_reference_scenes_propose_correct_area(self):
        self.assertEqual(self.matcher.locate(self.client(self.images["trees_before"])), "trees")
        self.assertEqual(self.matcher.locate(self.client(self.images["bank"])), "bank")
        self.assertEqual(self.matcher.locate(self.client(self.images["trees_after"])), "trees")

    def test_unrelated_or_featureless_scene_is_unknown(self):
        blank = np.zeros((1009, 1920, 3), dtype=np.uint8)
        self.assertIsNone(self.matcher.locate(blank))
        rng = np.random.default_rng(90)
        other = rng.integers(0, 256, (800, 1600), dtype=np.uint8)
        self.assertIsNone(self.matcher.locate(self.client(other)))

    def test_nearby_translation_keeps_tree_candidate(self):
        transform = np.float32([[1, 0, 45], [0, 1, 25]])
        shifted = cv2.warpAffine(self.images["trees_before"], transform, (1600, 800))
        scene, targets = self.matcher.locate_with_candidates(self.client(shifted))
        self.assertEqual(scene, "trees")
        self.assertEqual(targets["tree"], (1140, 663))

    def test_wrong_resolution_is_rejected(self):
        with self.assertRaises(ValueError):
            self.matcher.locate(np.zeros((500, 500, 3), dtype=np.uint8))

    def test_additional_tree_view_never_supplies_a_click_target(self):
        rng = np.random.default_rng(77)
        gray = rng.integers(0, 256, (800, 1600), dtype=np.uint8)
        sift = cv2.SIFT_create(nfeatures=3000)
        points, descriptors = sift.detectAndCompute(gray, None)
        self.assertIsNotNone(descriptors)
        reference = np.float32([point.pt for point in points])
        np.savez_compressed(
            Path(self.temp.name) / "tree_views.npz",
            trees_90_points=reference, trees_90_descriptors=descriptors,
            trees_290_points=reference, trees_290_descriptors=descriptors,
        )
        matcher = RouteSceneMatcher(Path(self.temp.name) / "route.npz")
        shifted = cv2.warpAffine(gray, np.float32([[1, 0, 35], [0, 1, 20]]), (1600, 800))
        self.assertEqual(matcher.locate_with_candidates(self.client(shifted)), ("trees", {}))
        self.assertEqual(matcher.locate_with_candidates(self.client(self.images["bank"]))[0], "bank")
        self.assertIsNone(matcher.locate(np.zeros((1009, 1920, 3), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
