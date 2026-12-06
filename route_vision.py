from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class RouteSceneMatcher:
    """Propose recorded areas and visual target candidates, not verified clicks."""

    def __init__(self, path: Path) -> None:
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.references: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with np.load(path, allow_pickle=False) as data:
            for name in ("trees_before", "bank", "trees_after"):
                points, descriptors = data[f"{name}_points"], data[f"{name}_descriptors"]
                if (points.ndim != 2 or points.shape[1] != 2 or descriptors.ndim != 2
                        or descriptors.shape[1] != 32 or len(points) != len(descriptors)
                        or points.dtype != np.float32 or descriptors.dtype != np.uint8
                        or len(points) < 30):
                    raise ValueError(f"Invalid route scene reference: {name}")
                self.references[name] = (points.copy(), descriptors.copy())
        self.tree_view_references: list[tuple[np.ndarray, np.ndarray]] = []
        self.sift = cv2.SIFT_create(nfeatures=3000)
        self.sift_matcher = cv2.BFMatcher(cv2.NORM_L2)
        tree_views = path.parent / "tree_views.npz"
        if tree_views.is_file():
            with np.load(tree_views, allow_pickle=False) as data:
                for name in ("trees_90", "trees_290"):
                    points, descriptors = data[f"{name}_points"], data[f"{name}_descriptors"]
                    if (points.ndim != 2 or points.shape[1] != 2 or descriptors.ndim != 2
                            or descriptors.shape[1] != 128 or len(points) != len(descriptors)
                            or points.dtype != np.float32 or descriptors.dtype != np.float32
                            or len(points) < 70 or not np.isfinite(points).all()
                            or not np.isfinite(descriptors).all()):
                        raise ValueError(f"Invalid tree view reference: {name}")
                    self.tree_view_references.append((points.copy(), descriptors.copy()))

    def _tree_view_candidate(self, region: np.ndarray) -> bool:
        if not self.tree_view_references:
            return False
        keypoints, descriptors = self.sift.detectAndCompute(region, None)
        if descriptors is None:
            return False
        for reference_points, reference_descriptors in self.tree_view_references:
            pairs = self.sift_matcher.knnMatch(reference_descriptors, descriptors, k=2)
            matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
            if len(matches) < 70:
                continue
            source = np.float32([reference_points[match.queryIdx] for match in matches])
            target = np.float32([keypoints[match.trainIdx].pt for match in matches])
            matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
            if matrix is None or mask is None or not np.isfinite(matrix).all():
                continue
            inliers = mask.ravel().astype(bool)
            if inliers.sum() < 70 or inliers.mean() < 0.30:
                continue
            source_inliers, target_inliers = source[inliers], target[inliers]
            coverage = min(
                cv2.contourArea(cv2.convexHull(source_inliers)),
                cv2.contourArea(cv2.convexHull(target_inliers)),
            ) / (1600 * 800)
            if coverage < 0.20:
                continue
            projected = cv2.perspectiveTransform(source_inliers.reshape(1, -1, 2), matrix)[0]
            if np.median(np.linalg.norm(projected - target_inliers, axis=1)) > 2.5:
                continue
            probes = np.float32([[[945, 460], [985, 460], [945, 500]]])
            transformed = cv2.perspectiveTransform(probes, matrix)[0]
            if not np.isfinite(transformed).all():
                continue
            scales = np.linalg.norm(transformed[1:] - transformed[0], axis=1) / 40
            if (np.all((scales >= 0.6) & (scales <= 1.7))
                    and np.linalg.norm(transformed[0] - probes[0, 0]) <= 200):
                return True
        return False

    def locate(self, client_rgb: np.ndarray) -> str | None:
        return self.locate_with_candidates(client_rgb)[0]

    def locate_with_candidates(
        self, client_rgb: np.ndarray,
    ) -> tuple[str | None, dict[str, tuple[int, int]]]:
        if client_rgb.shape != (1009, 1920, 3):
            raise ValueError("Route scene requires the calibrated client geometry")
        # Source references and runtime client both exclude UI and the chat panel.
        region = cv2.cvtColor(client_rgb[37:837, :1600], cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(region, None)
        if descriptors is None:
            return ("trees", {}) if self._tree_view_candidate(region) else (None, {})

        candidates: set[str] = set()
        targets: dict[str, tuple[int, int]] = {}
        for name, (reference_points, reference_descriptors) in self.references.items():
            pairs = self.matcher.knnMatch(reference_descriptors, descriptors, k=2)
            matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
            if len(matches) < 30:
                continue
            source = np.float32([reference_points[match.queryIdx] for match in matches])
            target = np.float32([keypoints[match.trainIdx].pt for match in matches])
            matrix, mask = cv2.estimateAffine2D(
                source, target,
                method=cv2.RANSAC,
                ransacReprojThreshold=4.0,
                maxIters=5000,
                confidence=0.995,
                refineIters=20,
            )
            if matrix is None or mask is None or not np.isfinite(matrix).all():
                continue
            inliers = mask.ravel().astype(bool)
            if inliers.sum() < 30 or inliers.mean() < 0.4:
                continue
            source_inliers, target_inliers = source[inliers], target[inliers]
            coverage = min(
                cv2.contourArea(cv2.convexHull(source_inliers)),
                cv2.contourArea(cv2.convexHull(target_inliers)),
            ) / (1600 * 800)
            if coverage < 0.02:
                continue
            projected = cv2.transform(source_inliers.reshape(1, -1, 2), matrix)[0]
            if np.median(np.linalg.norm(projected - target_inliers, axis=1)) > 2.5:
                continue
            probes = np.float32([[[945, 460], [985, 460], [945, 500]]])
            transformed = cv2.transform(probes, matrix)[0]
            if not np.isfinite(transformed).all():
                continue
            scales = np.linalg.norm(transformed[1:] - transformed[0], axis=1) / 40
            if not np.all((scales >= 0.5) & (scales <= 2.0)):
                continue
            distance = np.linalg.norm(transformed[0] - probes[0, 0])
            if name == "bank" and distance <= 50:
                candidates.add("bank")
                label, point = "bank", (979, 466)
            elif name != "bank" and distance <= 200:
                candidates.add("trees")
                if name == "trees_after":
                    continue
                label, point = "tree", (1095, 601)
            else:
                continue
            projected_target = cv2.transform(np.float32([[point]]), matrix)[0, 0]
            if np.isfinite(projected_target).all():
                x, y = projected_target
                if 0 <= x < 1600 and 0 <= y < 800:
                    targets[label] = (round(float(x)), round(float(y)) + 37)
        if len(candidates) != 1:
            if not candidates and self._tree_view_candidate(region):
                return "trees", {}
            return None, {}
        return next(iter(candidates)), targets
