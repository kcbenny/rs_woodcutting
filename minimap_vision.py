from __future__ import annotations

from pathlib import Path
import math

import cv2
import numpy as np

from models import Rect

# Calibrated minimap geometry in the 1920x1009 client area.
MINIMAP_CENTER_X = 1797
MINIMAP_CENTER_Y = 84
MINIMAP_RADIUS = 68
MATCH_RADIUS = 44
CENTER_EXCLUDE_RADIUS = 5
MIN_VALID_OVERLAP = 0.95
MIN_MASK_RATIO = 0.85
MIN_STD = 8.0
MIN_SCORE = 0.70
MIN_MARGIN = 0.12
SUPPRESS_RADIUS = 16
WAYPOINT_ARRIVAL_RADIUS = 12.0
MAX_MINIMAP_STEP = 56.0

# Ordered atlas waypoints derived from the recorded Varrock West Bank <-> GE Trees route.
BANK_ROUTE: tuple[tuple[str, tuple[int, int]], ...] = (
    ("to-bank-1", (156, 112)),
    ("to-bank-2", (184, 140)),
)
TREES_ROUTE: tuple[tuple[str, tuple[int, int]], ...] = (
    ("to-trees-1", (156, 112)),
    ("to-trees-2", (108, 100)),
)


def _circle_mask(radius: int, exclude_center: int = CENTER_EXCLUDE_RADIUS) -> np.ndarray:
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    dist2 = xx * xx + yy * yy
    return ((dist2 <= radius * radius) & (dist2 >= exclude_center * exclude_center)).astype(np.uint8) * 255


def _dynamic_dot_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    yellow_npc = (red > 210) & (green > 210) & (blue < 90)
    red_flag = (red > 170) & (green < 60) & (blue < 60)
    return yellow_npc | red_flag


def crop_minimap(client_rgb: np.ndarray, radius: int = MINIMAP_RADIUS) -> np.ndarray:
    return client_rgb[
        MINIMAP_CENTER_Y - radius:MINIMAP_CENTER_Y + radius + 1,
        MINIMAP_CENTER_X - radius:MINIMAP_CENTER_X + radius + 1,
    ]


def _rotate_crop(crop: np.ndarray, angle_deg: float) -> np.ndarray:
    if angle_deg == 0.0:
        return crop
    center = (crop.shape[1] / 2.0, crop.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(crop, matrix, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR)


def _in_box(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


class MinimapLocator:
    """Locate the player on a 2D minimap atlas stitched from the recording."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            atlas = data["atlas"].copy()
            valid = data["valid"].copy()
            trees_box = data["trees_box"].copy()
            bank_box = data["bank_box"].copy()
        if (atlas.ndim != 3 or atlas.shape[2] != 3 or atlas.dtype != np.uint8
                or valid.shape != atlas.shape[:2] or valid.dtype != np.uint8
                or atlas.shape[0] < 2 * MATCH_RADIUS + 1 or atlas.shape[1] < 2 * MATCH_RADIUS + 1):
            raise ValueError("Invalid minimap atlas image or mask")
        if trees_box.shape != (4,) or bank_box.shape != (4,):
            raise ValueError("Invalid minimap zone bounds")
        self.atlas = atlas
        self.valid = (valid > 0).astype(np.uint8)
        self.trees_box = tuple(int(v) for v in trees_box)
        self.bank_box = tuple(int(v) for v in bank_box)
        self.base_mask = _circle_mask(MATCH_RADIUS)
        # Precompute valid-pixel overlap map for every template placement in the atlas.
        base_f = (self.base_mask > 0).astype(np.float32)
        overlap = cv2.matchTemplate(self.valid.astype(np.float32), base_f, cv2.TM_CCORR)
        self.valid_placement = overlap >= float(base_f.sum()) * MIN_VALID_OVERLAP

    def _match_at_angle(
        self, full_crop: np.ndarray, angle_deg: float,
    ) -> tuple[float, float, int, int] | None:
        rotated = _rotate_crop(full_crop, angle_deg)
        offset = MINIMAP_RADIUS - MATCH_RADIUS
        inner = rotated[offset:offset + 2 * MATCH_RADIUS + 1, offset:offset + 2 * MATCH_RADIUS + 1]
        clean = (self.base_mask > 0) & (~_dynamic_dot_mask(inner))
        if np.count_nonzero(clean) < np.count_nonzero(self.base_mask > 0) * MIN_MASK_RATIO:
            return None
        if float(inner[clean].std()) < MIN_STD:
            return None
        mask = clean.astype(np.uint8) * 255
        response = cv2.matchTemplate(self.atlas, inner, cv2.TM_CCOEFF_NORMED, mask=mask)
        response = np.where(self.valid_placement & np.isfinite(response), response, -1.0)
        _, best_score, _, best_loc = cv2.minMaxLoc(response)
        if best_score < MIN_SCORE:
            return None
        bx, by = best_loc
        suppressed = response.copy()
        y0, y1 = max(0, by - SUPPRESS_RADIUS), min(suppressed.shape[0], by + SUPPRESS_RADIUS + 1)
        x0, x1 = max(0, bx - SUPPRESS_RADIUS), min(suppressed.shape[1], bx + SUPPRESS_RADIUS + 1)
        suppressed[y0:y1, x0:x1] = -1.0
        _, second_score, _, _ = cv2.minMaxLoc(suppressed)
        margin = float(best_score - max(second_score, 0.0))
        return float(best_score), margin, int(bx + MATCH_RADIUS), int(by + MATCH_RADIUS)

    def _match_subpixel(self, full_crop: np.ndarray) -> tuple[float, float, int, int] | None:
        matches: list[tuple[float, float, float, float]] = []
        for dx in (-0.25, 0.0, 0.25):
            for dy in (-0.25, 0.0, 0.25):
                if dx == 0.0 and dy == 0.0:
                    continue
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(full_crop, matrix, (full_crop.shape[1], full_crop.shape[0]))
                match = self._match_at_angle(shifted, 0.0)
                if match is not None and match[1] >= MIN_MARGIN:
                    matches.append((match[0], match[1], match[2] + dx, match[3] + dy))
        if len(matches) < 3:
            return None
        positions = np.array([(m[2], m[3]) for m in matches], dtype=np.float64)
        center = np.median(positions, axis=0)
        if np.any(np.abs(positions - center) > 1.0):
            return None
        return (
            min(m[0] for m in matches), min(m[1] for m in matches),
            int(round(float(center[0]))), int(round(float(center[1]))),
        )

    def locate_detail(
        self, client_rgb: np.ndarray,
    ) -> tuple[str | None, tuple[int, int] | None, float | None]:
        if client_rgb.shape != (1009, 1920, 3):
            raise ValueError("Minimap localization requires the calibrated client geometry")
        full_crop = crop_minimap(client_rgb, MINIMAP_RADIUS)

        # Fast path: North-up camera (0 degrees).
        best_angle = 0.0
        best = self._match_at_angle(full_crop, 0.0)
        if best is None or best[1] < MIN_MARGIN:
            best = self._match_subpixel(full_crop)
        if best is None or best[1] < MIN_MARGIN:
            for angle in range(15, 360, 15):
                candidate = self._match_at_angle(full_crop, float(angle))
                if candidate is not None and (best is None or candidate[0] > best[0]):
                    best = candidate
                    best_angle = float(angle)
            if best is not None and best_angle != 0.0:
                for delta in (-6, -3, 3, 6):
                    candidate = self._match_at_angle(full_crop, best_angle + delta)
                    if candidate is not None and candidate[0] > best[0]:
                        best = candidate
                        best_angle = (best_angle + delta) % 360.0

        if best is None or best[0] < MIN_SCORE or best[1] < MIN_MARGIN:
            return None, None, None

        _, _, x, y = best
        in_trees = _in_box(x, y, self.trees_box)
        in_bank = _in_box(x, y, self.bank_box)
        if in_trees and in_bank:
            return None, (x, y), best_angle
        if in_trees:
            return "trees", (x, y), best_angle
        if in_bank:
            return "bank", (x, y), best_angle
        return None, (x, y), best_angle

    def locate(self, client_rgb: np.ndarray) -> tuple[str | None, tuple[int, int] | None]:
        scene, pos, _ = self.locate_detail(client_rgb)
        return scene, pos

    def is_bank_position(self, pos: tuple[int, int]) -> bool:
        return _in_box(pos[0], pos[1], self.bank_box)

    def route_step(
        self,
        pos: tuple[int, int],
        angle_deg: float,
        goal: str,
        finished_waypoints: frozenset[str] | set[str] = frozenset(),
    ) -> tuple[str | None, Rect | None, bool | None, float | None]:
        route = BANK_ROUTE if goal == "bank" else TREES_ROUTE if goal == "trees" else ()
        if not route:
            return None, None, None, None
        px, py = pos
        for wp_id, (tx, ty) in route:
            if wp_id in finished_waypoints:
                continue
            dx, dy = float(tx - px), float(ty - py)
            dist = math.hypot(dx, dy)
            if dist <= WAYPOINT_ARRIVAL_RADIUS:
                return wp_id, None, True, dist
            scale = min(1.0, MAX_MINIMAP_STEP / dist)
            step_x, step_y = dx * scale, dy * scale
            # Rotate atlas (North-up) vector back into current minimap orientation.
            rad = math.radians(angle_deg)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            rx = step_x * cos_a - step_y * sin_a
            ry = step_x * sin_a + step_y * cos_a
            cx = int(round(MINIMAP_CENTER_X + rx))
            cy = int(round(MINIMAP_CENTER_Y + ry))
            return wp_id, Rect(cx - 2, cy - 2, 5, 5), False, dist
        return None, None, None, None
