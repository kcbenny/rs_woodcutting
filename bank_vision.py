from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _quantity_mask(image: np.ndarray) -> np.ndarray:
    return (image[:, :, 0] > 160) & (image[:, :, 1] > 160)


def _read_digits(mask: np.ndarray, glyphs: dict[str, np.ndarray], *, require_left_edge: bool = True) -> int | None:
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        return None
    if require_left_edge and columns[0] != 0:
        return None
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(groups) > 6 or groups[-1][-1] == mask.shape[1] - 1:
        return None
    digits: list[str] = []
    for group in groups:
        actual = mask[:, group[0]:group[-1] + 1]
        scores = sorted(
            (int(np.count_nonzero(actual != expected)), digit)
            for digit, expected in glyphs.items() if expected.shape == actual.shape
        )
        if not scores or scores[0][0] > 1 or (len(scores) > 1 and scores[1][0] - scores[0][0] < 3):
            return None
        digits.append(scores[0][1])
    return int("".join(digits))


def _read_quantity(image: np.ndarray, glyphs: dict[str, np.ndarray]) -> int | None:
    if image.shape != (8, 40, 3):
        raise ValueError("Invalid bank quantity image")
    return _read_digits(_quantity_mask(image), glyphs, require_left_edge=True)


class BankLogCandidate:
    """Find a visible log stack and read its displayed quantity, not the bank total."""

    def __init__(self, path: Path, logs: np.ndarray, empty: np.ndarray) -> None:
        self.logs = logs.astype(np.int16)
        self.mask = np.max(np.abs(self.logs - empty.astype(np.int16)), axis=2) > 20
        self.mask[:12, :] = False
        if self.logs.shape != (32, 32, 3) or self.mask.sum() < 50:
            raise ValueError("Invalid inventory log template for bank matching")
        with np.load(path, allow_pickle=False) as data:
            self.glyphs: dict[str, np.ndarray] = {}
            for digit in "12345678":
                self._add_glyph(digit, data[f"digit_{digit}"])
            for digit in "09":
                key = f"digit_{digit}"
                if key in data:
                    self._add_glyph(digit, data[key])
        extra = path.parent / "bank_digits.npz"
        if extra.is_file():
            with np.load(extra, allow_pickle=False) as data:
                for digit in "09":
                    self._add_glyph(digit, data[f"digit_{digit}"])
        if len(self.glyphs) != 10:
            log.warning("Bank digit samples are incomplete; quantity recognition disabled: %s", path)

    def _add_glyph(self, digit: str, glyph: np.ndarray) -> None:
        if glyph.dtype != np.uint8 or glyph.ndim != 2 or glyph.shape[0] != 8:
            raise ValueError(f"Invalid bank quantity glyph: {digit}")
        if not 1 <= glyph.shape[1] <= 5 or not np.isin(glyph, (0, 1)).all():
            raise ValueError(f"Invalid bank quantity glyph: {digit}")
        self.glyphs[digit] = glyph.astype(bool)

    def _find_log_slots(self, image: np.ndarray) -> list[tuple[int, int]]:
        candidates: list[tuple[int, int]] = []
        for row in range(18):
            for col in range(8):
                x, y = 644 + col * 48, 99 + row * 36
                slot = image[y:y + 32, x:x + 32].astype(np.int16)
                diff = (self.logs - slot)[self.mask].astype(np.float32)
                if float(np.sqrt(np.mean(diff * diff))) <= 12:
                    candidates.append((x, y))
        return candidates

    def read(self, image: np.ndarray) -> int | None:
        if image.shape != (1009, 1920, 3):
            raise ValueError("Bank detection requires the calibrated client geometry")
        if len(self.glyphs) != 10:
            return None
        candidates = self._find_log_slots(image)
        if len(candidates) != 1:
            return None
        x, y = candidates[0]
        return _read_quantity(image[y:y + 8, x + 1:x + 41], self.glyphs)

    def read_total_items(self, image: np.ndarray) -> int | None:
        if image.shape != (1009, 1920, 3):
            raise ValueError("Bank detection requires the calibrated client geometry")
        if len(self.glyphs) != 10:
            return None
        # Orange bank item counter in the top-left of the bank header.
        counter = image[29:37, 595:620]
        mask = counter[:, :, 1] > 140
        return _read_digits(mask, self.glyphs, require_left_edge=False)

    def read_verified_log_count(self, image: np.ndarray) -> int | None:
        """Read a visible log stack only when the bank fits on the first page at top scroll."""
        total_items = self.read_total_items(image)
        if total_items is None or total_items > 144:
            return None
        # Require the scrollbar thumb to be at the top so no items are scrolled out of view.
        if float(image[125:155, 1054:1066].mean()) < 70.0:
            return None
        candidates = self._find_log_slots(image)
        if len(candidates) != 1:
            return None
        x, y = candidates[0]
        return _read_quantity(image[y:y + 8, x + 1:x + 41], self.glyphs)
