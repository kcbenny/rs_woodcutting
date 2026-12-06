import tempfile
import unittest
from pathlib import Path

import numpy as np

from bank_vision import BankLogCandidate, _read_quantity
from recorded_cursor import RecordedCursor
from models import Frame, Rect
from state_machine import Settings, State, StateMachine
from video_calibrate import (
    CLIENT_HEIGHT, CLIENT_WIDTH, DIGIT_PROFILE, EVIDENCE_PROFILE, VIDEO_SHA256, VIDEO_TITLE_HEIGHT,
    VideoImage, _fingerprint, _open, _read,
)
from vision import PROFILE, Vision


class RecordedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "evidence.npz"
        rng = np.random.default_rng(42)
        self.glyphs = {
            str(digit): rng.integers(0, 2, (8, 5), dtype=np.uint8)
            for digit in range(10)
        }
        for glyph in self.glyphs.values():
            glyph[0, 0] = 1
            glyph[0, -1] = 1
        self.cursor = rng.integers(0, 2, (18, 13), dtype=np.uint8) * 255
        np.savez_compressed(
            self.path,
            cursor_template=self.cursor,
            cursor_mask=np.full((18, 13), 255, dtype=np.uint8),
            **{f"digit_{key}": value for key, value in self.glyphs.items()},
        )

    def quantity(self):
        image = np.zeros((8, 40, 3), dtype=np.uint8)
        for x, digit in ((0, "2"), (7, "8")):
            mask = self.glyphs[digit].astype(bool)
            image[:, x:x + 5][mask] = (255, 255, 0)
        return image

    def test_quantity_recognition_rejects_unknown_or_ambiguous_glyphs(self):
        image = self.quantity()
        glyphs = {key: value.astype(bool) for key, value in self.glyphs.items()}
        self.assertEqual(_read_quantity(image, glyphs), 28)
        image[:, 7:12] = 0
        image[:, 7:12] = (255, 255, 0)
        self.assertIsNone(_read_quantity(image, glyphs))
        glyphs["3"] = glyphs["2"].copy()
        self.assertIsNone(_read_quantity(self.quantity(), glyphs))

    def test_incomplete_digit_samples_do_not_guess_a_bank_quantity(self):
        np.savez_compressed(
            self.path,
            **{f"digit_{key}": self.glyphs[key] for key in "12345678"},
        )
        logs = np.full((32, 32, 3), 100, dtype=np.uint8)
        reader = BankLogCandidate(self.path, logs, np.zeros_like(logs))
        image = np.zeros((1009, 1920, 3), dtype=np.uint8)
        x, y = 644 + 5 * 48, 99 + 3 * 36
        image[y:y + 32, x:x + 32] = logs
        image[y:y + 8, x + 1:x + 41] = self.quantity()
        self.assertIsNone(reader.read(image))

    def test_bank_stack_is_only_a_visible_candidate(self):
        rng = np.random.default_rng(12)
        logs = rng.integers(70, 180, (32, 32, 3), dtype=np.uint8)
        empty = np.zeros_like(logs)
        reader = BankLogCandidate(self.path, logs, empty)
        image = np.zeros((1009, 1920, 3), dtype=np.uint8)
        x, y = 644 + 5 * 48, 99 + 3 * 36
        image[y:y + 32, x:x + 32] = logs
        image[y:y + 8, x + 1:x + 41] = self.quantity()
        self.assertEqual(reader.read(image), 28)
        image[y:y + 8, x + 1:x + 41] = 0
        self.assertIsNone(reader.read(image))
        image[y:y + 8, x + 1:x + 41] = self.quantity()
        image[y:y + 32, x - 48:x - 16] = logs
        self.assertIsNone(reader.read(image))
        image[:] = 0
        self.assertIsNone(reader.read(image))

    def test_recorded_cursor_requires_a_unique_match(self):
        reader = RecordedCursor(self.path)
        image = np.zeros((1009, 1920, 3), dtype=np.uint8)
        image[120:138, 250:263] = self.cursor[:, :, None]
        self.assertEqual(reader.locate(image), (250, 120))
        image[400:418, 600:613] = self.cursor[:, :, None]
        self.assertIsNone(reader.locate(image))
        image[:] = 0
        self.assertIsNone(reader.locate(image))

    def test_existing_recording_shows_tree_hover_and_bank_log_stack(self):
        video = Path(__file__).resolve().parent.parent / "錄製內容 2026-12-05 194413.mp4"
        if not video.is_file() or not PROFILE.is_file() or not EVIDENCE_PROFILE.is_file() or not DIGIT_PROFILE.is_file():
            self.skipTest("Original recording or calibration profiles are not present")
        if _fingerprint(video) != VIDEO_SHA256:
            self.skipTest("Recording differs from the original calibration source")
        vision = Vision(PROFILE)
        cursor = RecordedCursor(EVIDENCE_PROFILE)
        capture = _open(video)
        try:
            for sequence, (seconds, hover, quantity, bank_total, dep_ok, point, tree, bank) in enumerate((
                (10, "tree", None, None, None, (880, 470), None, None),
                (390, "tree", None, None, None, (1095, 638), (1095, 638), None),
                (414, "bank", None, None, None, (979, 503), None, (979, 503)),
                (419, "deposit", None, None, None, (1022, 799), None, None),
                (419.5, None, 28, 28, None, (1034, 603), None, None),
                (420, None, 28, 28, None, (1031, 46), None, None),
            ), 1):
                client = _read(capture, seconds)[
                    VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH
                ]
                obs = vision.detect(Frame(
                    Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT),
                    VideoImage(client), sequence,
                ))
                with self.subTest(seconds=seconds):
                    self.assertEqual(obs.bank_open is True, seconds >= 419)
                    self.assertEqual(obs.hover, hover)
                    self.assertEqual(obs.bank_log_candidate, quantity)
                    self.assertEqual(obs.bank_log_count, bank_total)
                    self.assertEqual(obs.deposit_verified, dep_ok)
                    self.assertEqual(cursor.locate(client), point)
                    self.assertEqual(obs.tree_candidate, tree)
                    self.assertEqual(obs.bank_candidate, bank)
                    if tree is not None:
                        self.assertEqual(obs.tree, Rect(*tree, 1, 1))
                    elif obs.at_trees is True:
                        self.assertIsNotNone(obs.tree)
                    else:
                        self.assertIsNone(obs.tree)
                    self.assertEqual(obs.bank, Rect(*bank, 1, 1) if bank is not None else None)
                    if obs.bank_open:
                        self.assertTrue(obs.at_bank)
                        self.assertEqual(obs.deposit, Rect(1022, 799, 1, 1))
                        self.assertIsNotNone(obs.close_bank)
        finally:
            capture.release()

    def test_video_derived_zero_and_nine_on_synthetic_quantity(self):
        if not EVIDENCE_PROFILE.is_file() or not DIGIT_PROFILE.is_file():
            self.skipTest("Recording-derived calibration profiles are not present")
        with np.load(PROFILE, allow_pickle=False) as data:
            reader = BankLogCandidate(EVIDENCE_PROFILE, data["logs"][0], data["empty"][0])
        for expected in ("90", "109", "290"):
            image = np.zeros((8, 40, 3), dtype=np.uint8)
            x = 0
            for digit in expected:
                glyph = reader.glyphs[digit]
                image[:, x:x + glyph.shape[1]][glyph] = (255, 255, 0)
                x += glyph.shape[1] + 1
            self.assertEqual(_read_quantity(image, reader.glyphs), int(expected))

    def test_recorded_equipment_tab_is_not_an_inventory(self):
        video = Path(__file__).resolve().parent.parent / "錄製內容 2026-12-05 194413.mp4"
        if not video.is_file() or _fingerprint(video) != VIDEO_SHA256:
            self.skipTest("Original recording is not present")
        capture = _open(video)
        try:
            client = _read(capture, 90)[
                VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH
            ]
            obs = Vision(PROFILE).detect(Frame(
                Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT), VideoImage(client), 1,
            ))
            self.assertIsNone(obs.inventory_slots)
            self.assertIsNone(obs.log_count)
            self.assertIsNone(obs.bank_open)
        finally:
            capture.release()

    def test_verified_bank_log_count_rejects_scrolled_or_overflow_bank(self):
        if not EVIDENCE_PROFILE.is_file() or not DIGIT_PROFILE.is_file():
            self.skipTest("Recording-derived calibration profiles are not present")
        with np.load(PROFILE, allow_pickle=False) as data:
            reader = BankLogCandidate(EVIDENCE_PROFILE, data["logs"][0], data["empty"][0])
        image = np.zeros((1009, 1920, 3), dtype=np.uint8)
        # A visible item count and top scrollbar cannot prove that absent logs equal zero.
        x = 600
        for digit in "30":
            glyph = reader.glyphs[digit]
            image[29:37, x:x + glyph.shape[1]][glyph] = (255, 160, 0)
            x += glyph.shape[1] + 1
        image[125:155, 1054:1066] = (100, 88, 66)
        self.assertIsNone(reader.read_verified_log_count(image))
        # Scrollbar not at top -> returns None instead of assuming 0.
        image[125:155, 1054:1066] = (40, 34, 26)
        self.assertIsNone(reader.read_verified_log_count(image))

    def test_obscured_log_stack_is_not_treated_as_zero(self):
        video = next(Path(__file__).resolve().parent.parent.glob("*.mp4"), None)
        if video is None or _fingerprint(video) != VIDEO_SHA256:
            self.skipTest("Original recording is not present")
        vision = Vision(PROFILE)
        reader = vision.bank_log_candidate
        self.assertIsNotNone(reader)
        capture = _open(video)
        try:
            image = _read(capture, 420)[
                VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH
            ].copy()
            self.assertEqual(reader.read_verified_log_count(image), 28)
            x, y = reader._find_log_slots(image)[0]
            image[y + 12:y + 32, x:x + 32] = 0
            self.assertIsNone(reader.read_verified_log_count(image))
        finally:
            capture.release()

    def test_recorded_route_corridor_does_not_claim_a_scene(self):
        video = Path(__file__).resolve().parent.parent / "錄製內容 2026-12-05 194413.mp4"
        minimap_profile = PROFILE.parent / "minimap_atlas.npz"
        if not video.is_file() or not minimap_profile.is_file() or _fingerprint(video) != VIDEO_SHA256:
            self.skipTest("Original recording or minimap calibration is not present")
        capture = _open(video)
        try:
            for seconds in (406, 430):
                client = _read(capture, seconds)[
                    VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH
                ]
                obs = Vision(PROFILE).detect(Frame(
                    Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT), VideoImage(client), 1,
                ))
                self.assertIsNotNone(obs.minimap_position)
                self.assertIsNone(obs.scene_candidate)
                self.assertFalse(obs.at_trees)
                self.assertFalse(obs.at_bank)
        finally:
            capture.release()

    def test_offline_round_trip_does_not_deposit_without_a_verified_baseline(self):
        video = Path(__file__).resolve().parent.parent / "錄製內容 2026-12-05 194413.mp4"
        minimap_profile = PROFILE.parent / "minimap_atlas.npz"
        if not video.is_file() or not minimap_profile.is_file() or _fingerprint(video) != VIDEO_SHA256:
            self.skipTest("Original recording or minimap calibration is not present")

        class RecordingClicker:
            def __init__(self):
                self.clicks = []
                self.hovers = []

            def click(self, target, captured_bounds, *, hold=False):
                self.clicks.append(target)

            def hover(self, target, captured_bounds):
                point = Rect(target.left + (target.width - 1) // 2, target.top + (target.height - 1) // 2, 1, 1)
                self.hovers.append(point)
                return point

            def click_hovered(self, point, captured_bounds):
                self.clicks.append(point)

        now = [0.0]
        clicker = RecordingClicker()
        machine = StateMachine(clicker, Settings(action_timeout=8.0, state_timeout=45.0), clock=lambda: now[0])
        vision = Vision(PROFILE)
        capture = _open(video)
        try:
            # The recording starts with no recognised log stack in the bank.  The
            # replay must not treat that absence as a verified zero or deposit.
            timeline = [
                390, 390,              # full inventory -> WALK_TO_BANK
                402, 404, 406,         # walking through corridor
                410, 412,              # arrive at bank -> BANKING (open phase)
                414, 414, 414, 414, 414,  # settle idle, hover & click bank booth
                419, 419, 419, 419, 419,  # bank open, 0 logs in bank, hover & click deposit
                419.5, 420, 420,       # 28 logs verified in bank + empty inventory -> click close
                429, 429,              # bank closed -> WALK_TO_TREES
                430, 434, 435,         # walk back and arrive at trees -> CHOPPING
            ]
            states_seen = [machine.state]
            for seq, seconds in enumerate(timeline, 1):
                client = _read(capture, seconds)[
                    VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH
                ]
                frame = Frame(Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT), VideoImage(client), seq)
                goal = (
                    "bank" if machine.state is State.WALK_TO_BANK
                    else "trees" if machine.state is State.WALK_TO_TREES
                    else None
                )
                obs = vision.detect(frame, goal=goal, finished_waypoints=machine.finished_waypoints)
                machine.step(frame, obs)
                states_seen.append(machine.state)
                now[0] += 0.5
            self.assertEqual(machine.state, State.STOPPED)
            self.assertEqual(machine.bank_trips, 0)
            self.assertIn(State.WALK_TO_BANK, states_seen)
            self.assertIn(State.BANKING, states_seen)
            self.assertNotIn(State.WALK_TO_TREES, states_seen)
            self.assertNotIn(Rect(1022, 799, 1, 1), clicker.clicks)
        finally:
            capture.release()


if __name__ == "__main__":
    unittest.main()
