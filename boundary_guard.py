from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from models import Rect
from tree_area import TreeArea
from vision import CLIENT_HEIGHT, CLIENT_WIDTH, _find_tree_canopy

log = logging.getLogger(__name__)


class BoundaryUncertain(RuntimeError):
    pass


@dataclass
class _Mapping:
    matrix: np.ndarray
    inliers: int
    disagreement: float


def _read_reference(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image = cv2.imread(str(path))
    if image is None or image.shape[0] < CLIENT_HEIGHT + 23 or image.shape[1] < CLIENT_WIDTH:
        raise RuntimeError(f"Missing or invalid annotated tree-area image: {path}")
    reference = image[23:CLIENT_HEIGHT + 23, :CLIENT_WIDTH]
    blue, green, red = cv2.split(reference)
    red_line = ((red > 180) & (green < 80) & (blue < 80)).astype(np.uint8) * 255
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red_line, 8)
    if len(stats) < 2:
        raise RuntimeError("No annotated tree-area boundary")
    line = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    contours, _ = cv2.findContours(line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("No annotated tree-area contour")
    outline = max(contours, key=cv2.contourArea)
    if not 0.05 * CLIENT_WIDTH * CLIENT_HEIGHT < cv2.contourArea(outline) < 0.8 * CLIENT_WIDTH * CLIENT_HEIGHT:
        raise RuntimeError("Annotated tree-area contour is not the expected closed region")
    vertices = cv2.approxPolyDP(outline, 1.5, True).reshape(-1, 2).astype(np.float32)
    return reference, line, outline, vertices


class BoundaryGuard:
    """Conservatively compare the tree-area model against registered scene features."""

    def __init__(self, path: Path, area: TreeArea) -> None:
        reference, line, self.outline, self.vertices = _read_reference(path)
        if area.reference_position is None or len(self.vertices) != len(area.polygon_world):
            raise RuntimeError("Tree-area calibration does not match the annotated boundary")
        world = area.polygon_world - np.asarray(area.reference_position, dtype=np.float32)
        projected = cv2.perspectiveTransform(world.reshape(1, -1, 2), area.ground_to_screen)[0]
        if not np.isfinite(projected).all() or not np.allclose(projected, self.vertices, atol=0.1, rtol=0):
            raise RuntimeError("Tree-area calibration does not match the annotated boundary")
        self.area = area
        self.sift = cv2.SIFT_create(nfeatures=3500)
        mask = 255 - cv2.dilate(line[37:837, :1600], np.ones((9, 9), np.uint8))
        gray = cv2.cvtColor(reference[37:837, :1600], cv2.COLOR_BGR2GRAY)
        self.keypoints, self.descriptors = self.sift.detectAndCompute(gray, mask)
        if self.descriptors is None:
            raise RuntimeError("No reference scene features")
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.anchors: dict[tuple[int, int], tuple[list, np.ndarray, np.ndarray]] = {}
        self.reference_anchors = self._load_reference_anchors(path.parent / "wood_profile" / "tree_area_anchors.npz")
        self._last_verified: tuple[tuple[int, int], Rect, np.ndarray] | None = None

    def _load_reference_anchors(self, path: Path) -> list[tuple[list, np.ndarray, np.ndarray]]:
        if not path.is_file():
            log.warning("Tree-area reference anchors are missing: %s", path)
            return []
        anchors = []
        positions = set()
        with np.load(path, allow_pickle=False) as data:
            for i in range(3):
                points = data[f"points_{i}"]
                descriptors = data[f"descriptors_{i}"]
                position = data[f"position_{i}"]
                if (points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 2
                        or not 80 <= len(points) <= 3500 or not np.isfinite(points).all()
                        or np.any(points[:, 0] < 0) or np.any(points[:, 0] >= 1600)
                        or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= 800)
                        or descriptors.dtype != np.float32 or descriptors.shape != (len(points), 128)
                        or not np.isfinite(descriptors).all()
                        or position.shape != (2,) or not np.issubdtype(position.dtype, np.integer)):
                    raise ValueError(f"Invalid tree-area reference anchor {i}: {path}")
                pos = (int(position[0]), int(position[1]))
                if pos in positions:
                    raise ValueError(f"Duplicate tree-area reference position: {pos}")
                positions.add(pos)
                keypoints = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in points]
                try:
                    matrix, inliers = self._fit(self.keypoints, self.descriptors, keypoints, descriptors)
                    self._mapping(matrix, inliers, pos)
                except BoundaryUncertain as error:
                    raise ValueError(f"Unverified tree-area reference anchor {i}: {path}") from error
                anchors.append((keypoints, descriptors.copy(), matrix))
        return anchors

    def _fit(self, reference_keypoints, reference_descriptors, keypoints, descriptors) -> tuple[np.ndarray, int]:
        pairs = self.matcher.knnMatch(reference_descriptors, descriptors, k=2)
        matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
        if len(matches) < 80:
            raise BoundaryUncertain(f"Too few scene matches: {len(matches)}")
        source = np.float32([reference_keypoints[m.queryIdx].pt for m in matches])
        target = np.float32([keypoints[m.trainIdx].pt for m in matches])
        matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            raise BoundaryUncertain("Scene mapping failed")
        inliers = mask.ravel().astype(bool)
        count = int(inliers.sum())
        if count < 80:
            raise BoundaryUncertain(f"Too few scene inliers: {count}")
        if cv2.contourArea(cv2.convexHull(source[inliers])) < 64000:
            raise BoundaryUncertain("Scene inliers are too concentrated")
        return matrix, count

    def _mapping(self, matrix: np.ndarray, inliers: int, position: tuple[int, int]) -> _Mapping:
        vertices = self.vertices.copy()
        vertices[:, 1] -= 37
        feature = cv2.perspectiveTransform(vertices.reshape(1, -1, 2), matrix)[0]
        feature[:, 1] += 37
        world = np.column_stack((
            self.area.polygon_world - np.asarray(position, dtype=np.float32),
            np.ones(len(self.area.polygon_world), dtype=np.float32),
        ))
        projected = (self.area.ground_to_screen @ world.T).T
        if not np.isfinite(projected).all() or np.any(projected[:, 2] <= 0):
            raise BoundaryUncertain("Invalid tree-area projection")
        model = projected[:, :2] / projected[:, 2:]
        disagreement = np.linalg.norm(feature - model, axis=1)
        if not np.isfinite(disagreement).all() or float(np.max(disagreement)) > 25:
            raise BoundaryUncertain("Tree-area projections disagree")
        return _Mapping(matrix, inliers, float(np.max(disagreement)))

    def _inside(self, matrix: np.ndarray, tree: Rect) -> bool:
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise BoundaryUncertain("Scene mapping is singular") from error
        point = cv2.perspectiveTransform(
            np.float32([[[tree.left, tree.top - 37]]]), inverse,
        )[0, 0]
        point[1] += 37
        if not np.isfinite(point).all():
            raise BoundaryUncertain("Tree candidate cannot be mapped to reference")
        distance = cv2.pointPolygonTest(self.outline, (float(point[0]), float(point[1])), True)
        return distance >= 15

    def select(
        self, image: np.ndarray, position: tuple[int, int], tree: Rect,
        rejected_points: frozenset[tuple[int, int]],
    ) -> Rect:
        if image.shape != (CLIENT_HEIGHT, CLIENT_WIDTH, 3):
            raise BoundaryUncertain("Invalid client image")
        view = image[37:837:8, :1600:8].astype(np.int16)
        if self._last_verified is not None:
            last_pos, last_tree, last_view = self._last_verified
            if (last_pos == position and last_tree == tree
                    and (tree.left, tree.top) not in rejected_points
                    and float(np.abs(view - last_view).mean()) < 2.5):
                return tree

        gray = cv2.cvtColor(image[37:837, :1600], cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is None:
            self._last_verified = None
            raise BoundaryUncertain("No scene features")

        direct: _Mapping | None = None
        local: list[_Mapping] = []
        direct_error = ""
        try:
            matrix, inliers = self._fit(self.keypoints, self.descriptors, keypoints, descriptors)
            direct = self._mapping(matrix, inliers, position)
        except BoundaryUncertain as error:
            direct_error = str(error)

        if direct is not None:
            self.anchors.pop(position, None)
            self.anchors[position] = (keypoints, descriptors, direct.matrix)
            while len(self.anchors) > 5:
                self.anchors.pop(next(iter(self.anchors)))
        else:
            for anchor_keypoints, anchor_descriptors, anchor_matrix in (
                *self.reference_anchors, *self.anchors.values(),
            ):
                try:
                    matrix, inliers = self._fit(anchor_keypoints, anchor_descriptors, keypoints, descriptors)
                    local.append(self._mapping(matrix @ anchor_matrix, inliers, position))
                    if len(local) >= 3:
                        break
                except BoundaryUncertain:
                    continue
            if len(local) < 3:
                self._last_verified = None
                raise BoundaryUncertain(
                    f"Direct match failed ({direct_error}) and only {len(local)} local matches passed"
                )

        def passes_boundary(candidate: Rect) -> bool:
            return bool(
                (direct is not None and self._inside(direct.matrix, candidate))
                or sum(self._inside(mapping.matrix, candidate) for mapping in local) >= 3
            )

        if not passes_boundary(tree):
            tree = _find_tree_canopy(
                image, rejected_points=rejected_points | {(tree.left, tree.top)},
                contains=lambda x, y: (
                    self.area.contains_screen_point(x, y, position, 0.0)
                    and passes_boundary(Rect(x, y, 1, 1))
                ),
            )
        if tree is not None:
            self._last_verified = (position, tree, view)
            return tree
        self._last_verified = None
        raise BoundaryUncertain("No tree candidate passed boundary checks")
