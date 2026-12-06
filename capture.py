from __future__ import annotations

import ctypes
import logging
import os
from ctypes import wintypes
from pathlib import Path

from models import Frame, Rect

log = logging.getLogger(__name__)


class WindowCapture:
    """Capture a unique Windows client area in physical pixels."""

    def __init__(self, title: str) -> None:
        if os.name != "nt":
            raise RuntimeError("Window capture currently supports Windows only")
        if not title.strip():
            raise ValueError("A non-empty window title is required")

        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        self.user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if not self.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            raise ctypes.WinError(ctypes.get_last_error())

        self.user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self.user32.GetWindowTextLengthW.restype = ctypes.c_int
        self.user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetWindowTextW.restype = ctypes.c_int
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.IsIconic.restype = wintypes.BOOL
        self.user32.IsWindow.argtypes = [wintypes.HWND]
        self.user32.IsWindow.restype = wintypes.BOOL
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClientRect.restype = wintypes.BOOL
        self.user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user32.ClientToScreen.restype = wintypes.BOOL
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user32.GetClassNameW.restype = ctypes.c_int
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        self.user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        self.user32.EnumWindows.restype = wintypes.BOOL
        matches: list[int] = []

        @callback_type
        def find_window(hwnd: int, _lparam: int) -> bool:
            length = self.user32.GetWindowTextLengthW(hwnd)
            if length and self.user32.IsWindowVisible(hwnd):
                text = ctypes.create_unicode_buffer(length + 1)
                self.user32.GetWindowTextW(hwnd, text, len(text))
                if title.casefold() in text.value.casefold():
                    matches.append(hwnd)
            return True

        if not self.user32.EnumWindows(find_window, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        if len(matches) != 1:
            raise RuntimeError(f"Expected one window matching {title!r}, found {len(matches)}")
        self.hwnd = matches[0]

        import mss

        self._screen = mss.mss()
        self._sequence = 0

    def bounds(self) -> Rect:
        if not self.user32.IsWindow(self.hwnd) or self.user32.IsIconic(self.hwnd):
            raise RuntimeError("Game window was closed or minimized")
        rect = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin)):
            raise ctypes.WinError(ctypes.get_last_error())
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width <= 0 or height <= 0:
            raise RuntimeError("Game window has an empty client area")
        return Rect(origin.x, origin.y, width, height)

    def is_foreground(self) -> bool:
        foreground = self.user32.GetForegroundWindow()
        if foreground == self.hwnd:
            return True

        if foreground:
            window_class = ctypes.create_unicode_buffer(256)
            class_name = (
                window_class.value
                if self.user32.GetClassNameW(foreground, window_class, len(window_class))
                else "<unavailable>"
            )
            process_id = wintypes.DWORD()
            thread_id = self.user32.GetWindowThreadProcessId(foreground, ctypes.byref(process_id))
            log.warning(
                "Foreground mismatch: game_hwnd=%s foreground_hwnd=%s foreground_class=%s foreground_pid=%s",
                self.hwnd, foreground, class_name, process_id.value if thread_id else "<unavailable>",
            )
        else:
            log.warning("Foreground mismatch: game_hwnd=%s foreground_hwnd=none", self.hwnd)
        return False

    def grab(self) -> Frame:
        bounds = self.bounds()
        image = self._screen.grab(
            {"left": bounds.left, "top": bounds.top, "width": bounds.width, "height": bounds.height}
        )
        self._sequence += 1
        return Frame(bounds, image, self._sequence)

    def save_debug(self, frame: Frame, path: Path) -> None:
        import mss.tools

        path.parent.mkdir(parents=True, exist_ok=True)
        mss.tools.to_png(frame.image.rgb, frame.image.size, output=str(path))

    def close(self) -> None:
        self._screen.close()
