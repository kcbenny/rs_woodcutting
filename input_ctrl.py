from __future__ import annotations

import logging
import random
import threading
from typing import Protocol

from models import Rect

log = logging.getLogger(__name__)


class Window(Protocol):
    def bounds(self) -> Rect: ...
    def is_foreground(self) -> bool: ...


class InputController:
    def __init__(self, window: Window, stop: threading.Event, live: bool = False) -> None:
        self.window, self.stop, self.live = window, stop, live

    def _check_window(self, captured_bounds: Rect) -> None:
        if self.stop.is_set():
            raise RuntimeError("Emergency stop requested")
        if self.window.bounds() != captured_bounds or not self.window.is_foreground():
            raise RuntimeError("Window moved, resized, lost focus, or was minimized")

    def hover(self, target: Rect, captured_bounds: Rect) -> Rect:
        self._check_window(captured_bounds)
        if (target.width <= 0 or target.height <= 0 or target.left < 0 or target.top < 0
                or target.left + target.width > captured_bounds.width
                or target.top + target.height > captured_bounds.height):
            raise ValueError("Invalid hover target")
        point = Rect(target.left + (target.width - 1) // 2, target.top + (target.height - 1) // 2, 1, 1)
        if not self.live:
            log.info("DRY RUN: would hover (%d, %d)", point.left, point.top)
            return point
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.moveTo(captured_bounds.left + point.left, captured_bounds.top + point.top, duration=0.15)
        self._check_window(captured_bounds)
        return point

    def click_hovered(self, point: Rect, captured_bounds: Rect) -> None:
        self._check_window(captured_bounds)
        if (point.width != 1 or point.height != 1 or point.left < 0 or point.top < 0
                or point.left >= captured_bounds.width or point.top >= captured_bounds.height):
            raise ValueError("Invalid verified hover point")
        if not self.live:
            log.info("DRY RUN: would click verified hover (%d, %d)", point.left, point.top)
            return
        import pyautogui

        pyautogui.FAILSAFE = True
        if pyautogui.position() != (captured_bounds.left + point.left, captured_bounds.top + point.top):
            raise RuntimeError("Mouse moved after hover verification")
        self._check_window(captured_bounds)
        log.info("LIVE: click verified hover (%d, %d)", captured_bounds.left + point.left, captured_bounds.top + point.top)
        pyautogui.click()

    def click(self, target: Rect, captured_bounds: Rect, *, hold: bool = False) -> None:
        self._check_window(captured_bounds)
        if target.width <= 0 or target.height <= 0:
            raise ValueError("Empty target rectangle")
        if (target.left < 0 or target.top < 0
                or target.left + target.width > captured_bounds.width
                or target.top + target.height > captured_bounds.height):
            raise ValueError("Target is outside the captured client area")
        x = target.left + (target.width - 1) // 2
        y = target.top + (target.height - 1) // 2
        x = max(target.left, min(target.left + target.width - 1, x + random.randint(-2, 2)))
        y = max(target.top, min(target.top + target.height - 1, y + random.randint(-2, 2)))
        x += captured_bounds.left
        y += captured_bounds.top
        if not self.live:
            log.info("DRY RUN: would click (%d, %d)", x, y)
            return

        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.moveTo(x, y, duration=random.uniform(0.1, 0.3))
        if self.stop.wait(random.uniform(0.1, 0.3)):
            raise RuntimeError("Emergency stop requested")
        self._check_window(captured_bounds)
        if not hold:
            log.info("LIVE: click (%d, %d)", x, y)
            pyautogui.click()
            return
        if pyautogui.position() != (x, y):
            raise RuntimeError("Mouse moved before waypoint click")
        log.info("LIVE: click waypoint (%d, %d) hold=True", x, y)
        try:
            pyautogui.mouseDown(button="left", _pause=False)
            if self.stop.wait(0.25):
                raise RuntimeError("Emergency stop requested")
        finally:
            # Always release a held button, even if the pointer reaches a fail-safe corner.
            failsafe = pyautogui.FAILSAFE
            try:
                pyautogui.FAILSAFE = False
                pyautogui.mouseUp(button="left", _pause=False)
            finally:
                pyautogui.FAILSAFE = failsafe
        pyautogui.failSafeCheck()
        self._check_window(captured_bounds)

    def press(self, key: str, captured_bounds: Rect) -> None:
        if key not in {"left", "right", "up", "down", "esc"}:
            raise ValueError(f"Unsupported key: {key}")
        self._check_window(captured_bounds)
        if not self.live:
            log.info("DRY RUN: would press %s", key)
            return

        import pyautogui

        pyautogui.FAILSAFE = True
        if self.stop.wait(random.uniform(0.1, 0.3)):
            raise RuntimeError("Emergency stop requested")
        self._check_window(captured_bounds)
        pyautogui.press(key)
