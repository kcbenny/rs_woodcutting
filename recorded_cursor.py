from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class RecordedCursor:
    """Locate a cursor drawn into a recording, not the current desktop cursor."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.template = data["cursor_template"].copy()
            self.mask = data["cursor_mask"].copy()
        if (self.template.shape != (18, 13) or self.mask.shape != (18, 13)
                or self.template.dtype != np.uint8 or self.mask.dtype != np.uint8
                or not np.isin(self.mask, (0, 255)).all() or np.count_nonzero(self.mask) < 50):
            raise ValueError("Invalid recorded cursor template")

    def locate(self, client_rgb: np.ndarray) -> tuple[int, int] | None:
        if client_rgb.shape != (1009, 1920, 3):
            raise ValueError("Cursor detection requires the calibrated client geometry")
        gray = cv2.cvtColor(client_rgb, cv2.COLOR_RGB2GRAY)
        score = cv2.matchTemplate(gray, self.template, cv2.TM_SQDIFF, mask=self.mask)
        score = np.sqrt(np.maximum(score, 0) / np.count_nonzero(self.mask))
        best, _, (x, y), _ = cv2.minMaxLoc(score)
        score[max(0, y - 18):y + 19, max(0, x - 13):x + 14] = np.inf
        second, _, _, _ = cv2.minMaxLoc(score)
        if not np.isfinite(best) or best > 35 or second - best < 20:
            return None
        return x, y
