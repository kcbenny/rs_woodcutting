from __future__ import annotations

import ctypes
import os
import threading


class EmergencyStop:
    def __init__(self) -> None:
        self.event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if os.name != "nt":
            raise RuntimeError("The F12 emergency stop currently supports Windows only")
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short

        def poll() -> None:
            while not self.event.is_set():
                if user32.GetAsyncKeyState(0x7B) & 0x8000:  # F12
                    self.event.set()
                    break
                self.event.wait(0.05)

        self._thread = threading.Thread(target=poll, name="emergency-stop", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.event.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
