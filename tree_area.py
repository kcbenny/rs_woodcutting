from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

MIN_HOMOGENEOUS_W = 0.1


class TreeArea:
    """Project screen points onto the minimap ground plane and test against the calibrated tree polygon."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            screen_to_ground = data["screen_to_ground"].astype(np.float64, copy=True)
            polygon_world = data["polygon_world"].astype(np.float32, copy=True)
            margin = float(data["margin"]) if "margin" in data else 0.0
            reference = data["reference_position"].copy() if "reference_position" in data else None
        if (
            screen_to_ground.shape != (3, 3)
            or not np.isfinite(screen_to_ground).all()
            or abs(float(np.linalg.det(screen_to_ground))) < 1e-12
        ):
            raise ValueError("Invalid tree area ground-plane homography")
        if (
            polygon_world.ndim != 2
            or polygon_world.shape[1] != 2
            or len(polygon_world) < 3
            or not np.isfinite(polygon_world).all()
            or cv2.contourArea(polygon_world) <= 0.0
        ):
            raise ValueError("Invalid tree area world polygon")
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("Invalid tree area margin")
        if (reference is not None
                and (reference.shape != (2,) or not np.issubdtype(reference.dtype, np.integer))):
            raise ValueError("Invalid tree area reference position")
        self.screen_to_ground = screen_to_ground
        self.ground_to_screen = np.linalg.inv(screen_to_ground)
        self.polygon_world = polygon_world
        self.margin = margin
        self.reference_position = (
            (int(reference[0]), int(reference[1])) if reference is not None else None
        )

    def contains_world_point(self, position: tuple[int, int]) -> bool:
        return float(cv2.pointPolygonTest(self.polygon_world, position, True)) >= self.margin

    def screen_to_world(
        self,
        u: float,
        v: float,
        minimap_pos: tuple[int, int],
        minimap_angle: float,
    ) -> tuple[float, float] | None:
        if minimap_angle != 0.0:
            return None
        vec = self.screen_to_ground @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        w = float(vec[2])
        if not math.isfinite(w) or w <= MIN_HOMOGENEOUS_W:
            return None
        rx = float(vec[0]) / w
        ry = float(vec[1]) / w
        if not (math.isfinite(rx) and math.isfinite(ry)):
            return None
        rad = math.radians(minimap_angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        wx = float(minimap_pos[0]) + rx * cos_a + ry * sin_a
        wy = float(minimap_pos[1]) - rx * sin_a + ry * cos_a
        return wx, wy

    def contains_screen_point(
        self,
        u: int,
        v: int,
        minimap_pos: tuple[int, int] | None,
        minimap_angle: float | None,
    ) -> bool:
        if minimap_pos is None or minimap_angle is None:
            return False
        world = self.screen_to_world(float(u), float(v), minimap_pos, minimap_angle)
        if world is None:
            return False
        return float(cv2.pointPolygonTest(self.polygon_world, world, True)) >= self.margin
