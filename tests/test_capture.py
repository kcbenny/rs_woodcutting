import ctypes
import unittest
from ctypes import wintypes
from unittest.mock import MagicMock

from capture import WindowCapture


class ForegroundTests(unittest.TestCase):
    def setUp(self):
        self.capture = WindowCapture.__new__(WindowCapture)
        self.capture.hwnd = 100
        self.capture.user32 = MagicMock()

    def test_matching_foreground(self):
        self.capture.user32.GetForegroundWindow.return_value = 100
        self.assertTrue(self.capture.is_foreground())
        self.capture.user32.GetClassNameW.assert_not_called()

    def test_mismatch_logs_foreground_at_check(self):
        self.capture.user32.GetForegroundWindow.return_value = 200

        def class_name(hwnd, buffer, length):
            buffer.value = "OtherWindow"
            return len(buffer.value)

        def process_id(hwnd, result):
            ctypes.cast(result, ctypes.POINTER(wintypes.DWORD)).contents.value = 1234
            return 42

        self.capture.user32.GetClassNameW.side_effect = class_name
        self.capture.user32.GetWindowThreadProcessId.side_effect = process_id
        with self.assertLogs("capture", level="WARNING") as logs:
            self.assertFalse(self.capture.is_foreground())
        self.assertIn("game_hwnd=100 foreground_hwnd=200", logs.output[0])
        self.assertIn("foreground_class=OtherWindow foreground_pid=1234", logs.output[0])
        self.capture.user32.GetForegroundWindow.assert_called_once()

    def test_missing_foreground_is_reported(self):
        self.capture.user32.GetForegroundWindow.return_value = None
        with self.assertLogs("capture", level="WARNING") as logs:
            self.assertFalse(self.capture.is_foreground())
        self.assertIn("foreground_hwnd=none", logs.output[0])
        self.capture.user32.GetClassNameW.assert_not_called()


if __name__ == "__main__":
    unittest.main()
