from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from bank_vision import BankLogCandidate
from minimap_vision import BANK_ROUTE, TREES_ROUTE, MinimapLocator
from models import Activity, Frame, Observation, Rect
from route_vision import RouteSceneMatcher
from tree_area import TreeArea

log = logging.getLogger(__name__)
PROFILE = Path(__file__).resolve().parent / "wood_profile" / "video_templates.npz"
CLIENT_WIDTH, CLIENT_HEIGHT = 1920, 1009
VIDEO_TITLE_HEIGHT = 23
BANK_CLOSE_RECT = Rect(1053, 32, 14, 14)


def _find_tree_canopy(
    client_rgb: np.ndarray,
    preferred: tuple[int, int] | None = None,
    rejected_points: frozenset[tuple[int, int]] = frozenset(),
    *,
    contains: Callable[[int, int], bool] | None = None,
) -> Rect | None:
    """Keep a projected target only while a canopy candidate covers it."""
    x0, y0, x1, y1 = 0, 120, 1660, 820
    roi = client_rgb[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    color_mask = (
        (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 44)
        & (hsv[:, :, 1] >= 95)
        & (hsv[:, :, 2] >= 28) & (hsv[:, :, 2] <= 120)
    )
    if not np.any(color_mask):
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (7, 7))
    mean_sq = cv2.blur(gray * gray, (7, 7))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    mask = (color_mask & (std >= 9.0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    px, py = 960.0, 504.0
    best: tuple[float, int, int] | None = None
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 800 <= area <= 22000 and 25 <= w <= 220 and 25 <= h <= 220:
            component_left = int(stats[i, cv2.CC_STAT_LEFT])
            component_top = int(stats[i, cv2.CC_STAT_TOP])
            if (component_left == 0 or component_top == 0
                    or component_left + w == roi.shape[1] or component_top + h == roi.shape[0]):
                continue
            left = component_left + x0
            top = component_top + y0
            if any(left <= x < left + w and top <= y < top + h for x, y in rejected_points):
                continue
            cx = int(round(float(centroids[i][0]))) + x0
            cy = int(round(float(centroids[i][1]))) + y0
            if cx >= 1600 or (cx >= 1560 and cy < 200):
                continue
            if (preferred is not None and left <= preferred[0] < left + w
                    and top <= preferred[1] < top + h):
                if (preferred[0] < 1600
                        and not (preferred[0] >= 1560 and preferred[1] < 200)
                        and (contains is None or contains(*preferred))):
                    return Rect(*preferred, 1, 1)
            if contains is not None and not contains(cx, cy):
                continue
            dist = float(np.hypot(cx - px, cy - py))
            if best is None or dist < best[0]:
                best = (dist, cx, cy)
    if best is None:
        return None
    _, cx, cy = best
    return Rect(cx, cy, 1, 1)


def _client_crop(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    top = y - VIDEO_TITLE_HEIGHT
    return image[top:top + height, x:x + width]


def _difference(actual: np.ndarray, reference: np.ndarray) -> float:
    if actual.shape != reference.shape:
        raise ValueError("Calibration image shape does not match the client")
    return float(np.abs(actual.astype(np.int16) - reference.astype(np.int16)).mean())


def _hover_matches(actual: np.ndarray, reference: np.ndarray) -> bool:
    actual_mask = np.max(actual, axis=2) >= 180
    expected_mask = np.max(reference, axis=2) >= 180
    union = np.count_nonzero(actual_mask | expected_mask)
    if union == 0:
        return False
    return np.count_nonzero(actual_mask ^ expected_mask) / union <= 0.08


def _build_hover_matches(actual: np.ndarray, reference: np.ndarray) -> bool:
    actual_mask = np.min(actual[:, :37], axis=2) >= 180
    expected_mask = np.min(reference[:, :37], axis=2) >= 180
    union = np.count_nonzero(actual_mask | expected_mask)
    return bool(union and np.count_nonzero(actual_mask ^ expected_mask) / union <= 0.08)


def _bank_header_matches(actual: np.ndarray, reference: np.ndarray) -> bool:
    difference = _difference(actual, reference)
    if difference == 0.0:
        return True
    if difference > 10.0:
        return False

    def text_mask(image: np.ndarray) -> np.ndarray:
        red, green, blue = (image[:, :, i].astype(np.int16) for i in range(3))
        return (red > 150) & (green > 65) & (green < 230) & (blue < 100) & (red > green + 20)

    actual_mask = text_mask(actual)
    expected_mask = text_mask(reference)
    actual_count = np.count_nonzero(actual_mask)
    expected_count = np.count_nonzero(expected_mask)
    if actual_count < 100 or expected_count < 100:
        return False
    kernel = np.ones((3, 3), np.uint8)
    actual_near = cv2.dilate(actual_mask.astype(np.uint8), kernel).astype(bool)
    expected_near = cv2.dilate(expected_mask.astype(np.uint8), kernel).astype(bool)
    if (
        np.count_nonzero(expected_mask & actual_near) / expected_count < 0.97
        or np.count_nonzero(actual_mask & expected_near) / actual_count < 0.97
    ):
        return False
    columns = np.flatnonzero(np.any(expected_mask, axis=0))
    for group in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
        expected = expected_mask[:, group]
        if np.count_nonzero(expected & actual_mask[:, group]) / np.count_nonzero(expected) < 0.75:
            return False
    return True


def _inventory_tab_selected(actual: np.ndarray, reference: np.ndarray) -> bool:
    if _difference(actual, reference) <= 8.0:
        return True
    red, green, blue = (actual[:, :, i].astype(np.int16) for i in range(3))
    selected = (red > 45) & (red * 10 > green * 13) & (red * 10 > blue * 13)
    if np.count_nonzero(selected) < 500:
        return False
    gray = cv2.cvtColor(actual, cv2.COLOR_RGB2GRAY)
    expected = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    if np.std(gray) < 1 or np.std(expected) < 1:
        return False
    return float(cv2.matchTemplate(gray, expected, cv2.TM_CCOEFF_NORMED)[0, 0]) >= 0.6


class Vision:
    def __init__(self, profile: Path = PROFILE) -> None:
        self.templates: dict[str, np.ndarray] | None = None
        self.build_hover: np.ndarray | None = None
        minimap_profile = profile.parent / "minimap_atlas.npz"
        self.minimap_locator = MinimapLocator(minimap_profile) if minimap_profile.is_file() else None
        route_profile = profile.parent / "route_scenes.npz"
        self.route_matcher = RouteSceneMatcher(route_profile) if route_profile.is_file() else None
        tree_area_profile = profile.parent / "tree_area.npz"
        self.tree_area = TreeArea(tree_area_profile) if tree_area_profile.is_file() else None
        if not tree_area_profile.is_file():
            log.warning("Tree area calibration is missing: %s", tree_area_profile)
        self._prev_sequence = 0
        self._prev_bounds: Rect | None = None
        self._prev_pos: tuple[int, int] | None = None
        self._prev_angle: float | None = None
        self._prev_center: np.ndarray | None = None
        self._prev_view: np.ndarray | None = None
        self._prev_targets: dict[str, tuple[int, int]] = {}
        self._prev_tree_point: tuple[int, int] | None = None
        self._bank_baseline: tuple[int, int] | None = None
        if not profile.is_file():
            log.warning("Video calibration profile is missing: %s", profile)
            return
        with np.load(profile, allow_pickle=False) as data:
            expected = {
                "empty": (28, 32, 32, 3),
                "logs": (28, 32, 32, 3),
                "tab": (29, 30, 3),
                "bank_header": (25, 140, 3),
                "hover_tree": (14, 104, 3),
                "hover_bank": (14, 114, 3),
                "hover_deposit": (14, 122, 3),
            }
            templates = {key: data[key].copy() for key in expected}
            for key, shape in expected.items():
                if templates[key].shape != shape or templates[key].dtype != np.uint8:
                    raise ValueError(f"Invalid visual calibration template: {key}")
            self.templates = templates
        build_profile = profile.parent / "build_hover.npz"
        if build_profile.is_file():
            with np.load(build_profile, allow_pickle=False) as data:
                build_hover = data["build"].copy()
            if build_hover.shape != (14, 104, 3) or build_hover.dtype != np.uint8:
                raise ValueError("Invalid Build hover calibration template")
            self.build_hover = build_hover
        else:
            log.warning("Build hover calibration is missing: %s", build_profile)
        evidence = profile.parent / "video_evidence.npz"
        self.bank_log_candidate = (
            BankLogCandidate(evidence, templates["logs"][0], templates["empty"][0])
            if evidence.is_file() else None
        )

    @property
    def ready(self) -> bool:
        return (
            self.templates is not None
            and self.build_hover is not None
            and self.minimap_locator is not None
            and self.route_matcher is not None
            and self.tree_area is not None
            and self.bank_log_candidate is not None
            and len(self.bank_log_candidate.glyphs) == 10
        )

    def detect(
        self,
        frame: Frame,
        *,
        goal: str | None = None,
        finished_waypoints: frozenset[str] | set[str] = frozenset(),
        rejected_tree_points: frozenset[tuple[int, int]] = frozenset(),
        use_route_matcher: bool = True,
    ) -> Observation:
        if self.templates is None:
            return Observation()
        width, height = frame.image.size
        if (width, height) != (CLIENT_WIDTH, CLIENT_HEIGHT):
            raise RuntimeError(
                f"Client size {width}x{height} differs from video calibration "
                f"{CLIENT_WIDTH}x{CLIENT_HEIGHT}"
            )
        if frame.sequence <= self._prev_sequence or frame.bounds != self._prev_bounds:
            self._prev_pos = None
            self._prev_angle = None
            self._prev_center = None
            self._prev_view = None
            self._prev_targets = {}
            self._prev_tree_point = None
            self._bank_baseline = None
        image = np.frombuffer(frame.image.rgb, dtype=np.uint8).reshape(height, width, 3)
        templates = self.templates

        header = _client_crop(image, 760, 50, 140, 25)
        bank_open = _bank_header_matches(header, templates["bank_header"])
        tab = _client_crop(image, 1551, 999, 30, 29)
        inventory_tab_open = _inventory_tab_selected(tab, templates["tab"])
        visible = bank_open or inventory_tab_open

        slots: tuple[str, ...] | None = None
        full: bool | None = None
        log_count: int | None = None
        if visible:
            result: list[str] = []
            for i in range(28):
                x, y = 1713 + (i % 4) * 42, 752 + (i // 4) * 36
                slot = _client_crop(image, x - 16, y - 16, 32, 32)
                empty_diff = _difference(slot, templates["empty"][i])
                log_diff = _difference(slot, templates["logs"][i])
                if empty_diff <= 5 and log_diff > 5:
                    result.append("empty")
                elif log_diff <= 5 and empty_diff > 5:
                    result.append("logs")
                else:
                    result.append("unknown")
            slots = tuple(result)
            if "unknown" not in slots:
                log_count = slots.count("logs")
                full = log_count == 28

        hover = None
        for label, width in (("tree", 104), ("bank", 114), ("deposit", 122)):
            text = _client_crop(image, 0, 28, width, 14)
            if _hover_matches(text, templates[f"hover_{label}"]):
                if hover is not None:
                    hover = None
                    break
                hover = label
        if hover is None and self.build_hover is not None:
            text = _client_crop(image, 0, 28, 104, 14)
            if _build_hover_matches(text, self.build_hover):
                hover = "not_tree"

        _, targets = (
            self.route_matcher.locate_with_candidates(image)
            if use_route_matcher and self.route_matcher else (None, {})
        )
        if self.minimap_locator is not None:
            scene, minimap_pos, minimap_angle = self.minimap_locator.locate_detail(image)
        else:
            scene, minimap_pos, minimap_angle = None, None, None

        at_bank = (
            True if (bank_open or scene == "bank")
            else False if minimap_pos is not None
            else None
        )
        at_trees = (
            False if bank_open or scene == "bank"
            else True if scene == "trees"
            else True if (self.tree_area is not None and minimap_pos is not None
                          and minimap_angle == 0.0
                          and self.minimap_locator is not None
                          and not self.minimap_locator.is_bank_position(minimap_pos)
                          and self.tree_area.contains_world_point(minimap_pos) is True)
            else False if minimap_pos is not None
            else None
        )
        if (at_trees is True and minimap_angle is not None and minimap_angle != 0.0
                and minimap_angle != self._prev_angle):
            log.warning("Tree area is not calibrated for camera angle %s", minimap_angle)

        waypoint_id: str | None = None
        waypoint_rect: Rect | None = None
        waypoint_reached: bool | None = None
        waypoint_distance: float | None = None
        waypoint_is_final: bool | None = None
        if (goal in ("bank", "trees") and self.minimap_locator is not None
                and minimap_pos is not None and minimap_angle is not None):
            waypoint_id, waypoint_rect, waypoint_reached, waypoint_distance = self.minimap_locator.route_step(
                minimap_pos, minimap_angle, goal, finished_waypoints,
            )
            if waypoint_id is not None:
                route = BANK_ROUTE if goal == "bank" else TREES_ROUTE
                waypoint_is_final = waypoint_id == route[-1][0]

        center_patch = image[464:544, 920:1000].astype(np.int16)
        activity = Activity.UNKNOWN
        if bank_open:
            activity = Activity.IDLE
        elif minimap_pos is not None and self._prev_pos is not None:
            dx = minimap_pos[0] - self._prev_pos[0]
            dy = minimap_pos[1] - self._prev_pos[1]
            if dx * dx + dy * dy >= 4:
                activity = Activity.MOVING
            elif self._prev_center is not None:
                changed = int(np.count_nonzero(np.max(np.abs(center_patch - self._prev_center), axis=2) > 20))
                if changed >= 120 and at_trees is True:
                    activity = Activity.CHOPPING
                elif changed < 100:
                    activity = Activity.IDLE
        view = image[37:837:8, :1600:8].astype(np.int16)
        view_stable = (
            self._prev_view is not None
            and float(np.abs(view - self._prev_view).mean()) < 2.5
        )
        stationary = (
            minimap_pos is not None and minimap_pos == self._prev_pos
            and minimap_angle is not None and minimap_angle == self._prev_angle
            and view_stable
        )
        self._prev_sequence = frame.sequence
        self._prev_bounds = frame.bounds
        self._prev_pos = minimap_pos
        self._prev_angle = minimap_angle
        self._prev_center = center_patch.copy()
        self._prev_view = view

        bank_log_candidate = (
            self.bank_log_candidate.read(image)
            if bank_open and self.bank_log_candidate is not None else None
        )
        bank_log_count = (
            self.bank_log_candidate.read_verified_log_count(image)
            if bank_open and self.bank_log_candidate is not None else None
        )
        deposit_verified: bool | None = None
        if not bank_open:
            self._bank_baseline = None
        elif slots is not None and "unknown" not in slots and bank_log_count is not None:
            if "logs" in slots:
                self._bank_baseline = (bank_log_count, slots.count("logs"))
                deposit_verified = False
            elif slots == ("empty",) * 28 and self._bank_baseline is not None:
                before_bank, before_inv = self._bank_baseline
                deposit_verified = bank_log_count == before_bank + before_inv

        if bank_open:
            targets = {}
        stabilized: dict[str, tuple[int, int]] = {}
        for label in ("tree", "bank"):
            point = targets.get(label)
            if point is None:
                continue
            prev = self._prev_targets.get(label)
            if stationary and prev is not None:
                dx = point[0] - prev[0]
                dy = point[1] - prev[1]
                if dx * dx + dy * dy <= 40 * 40:
                    point = prev
            stabilized[label] = point
        self._prev_targets = stabilized
        tree_point, bank_point = stabilized.get("tree"), stabilized.get("bank")
        preferred_tree = self._prev_tree_point if stationary and self._prev_tree_point is not None else tree_point
        if (at_trees is True and not bank_open and self.tree_area is not None
                and minimap_pos is not None and minimap_angle is not None):
            tree_area = self.tree_area
            tree_rect = _find_tree_canopy(
                image,
                preferred_tree,
                rejected_tree_points,
                contains=lambda x, y: tree_area.contains_screen_point(
                    x, y, minimap_pos, minimap_angle,
                ),
            )
        else:
            tree_rect = None
        self._prev_tree_point = (tree_rect.left, tree_rect.top) if tree_rect is not None else None

        return Observation(
            inventory_full=full,
            inventory_slots=slots,
            log_count=log_count,
            bank_log_count=bank_log_count,
            bank_log_candidate=bank_log_candidate,
            deposit_verified=deposit_verified,
            bank_open=True if bank_open else False if inventory_tab_open else None,
            at_bank=at_bank,
            at_trees=at_trees,
            hover=hover,
            scene_candidate=scene,
            minimap_position=minimap_pos,
            tree_candidate=tree_point,
            bank_candidate=bank_point,
            activity=activity,
            tree=tree_rect,
            waypoint=waypoint_rect,
            waypoint_id=waypoint_id,
            waypoint_reached=waypoint_reached,
            waypoint_distance=waypoint_distance,
            waypoint_is_final=waypoint_is_final,
            bank=Rect(*bank_point, 1, 1) if bank_point is not None else None,
            deposit=Rect(1022, 799, 1, 1) if bank_open else None,
            close_bank=BANK_CLOSE_RECT if bank_open else None,
        )
