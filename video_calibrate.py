from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from minimap_vision import (
    MATCH_RADIUS,
    MINIMAP_RADIUS,
    _circle_mask,
    _dynamic_dot_mask,
    crop_minimap,
)
from models import Frame, Rect
from recorded_cursor import RecordedCursor
from vision import CLIENT_HEIGHT, CLIENT_WIDTH, PROFILE, VIDEO_TITLE_HEIGHT, Vision

VIDEO_SHA256 = "65adbfb6695bfa35c3a845664ee9eb48ee4ebb551cdcf192e7aa84b056472054"
ROUTE_PROFILE = PROFILE.parent / "route_scenes.npz"
TREE_VIEWS_PROFILE = PROFILE.parent / "tree_views.npz"
MINIMAP_PROFILE = PROFILE.parent / "minimap_atlas.npz"
EVIDENCE_PROFILE = PROFILE.parent / "video_evidence.npz"
DIGIT_PROFILE = PROFILE.parent / "bank_digits.npz"


def _open(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (1920, 1080):
        capture.release()
        raise ValueError("This calibration requires the supplied 1920x1080 recording")
    return capture


def _read(capture: cv2.VideoCapture, seconds: float) -> np.ndarray:
    if not capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000):
        raise RuntimeError(f"Cannot seek to {seconds:.2f} seconds")
    ok, image = capture.read()
    if not ok or image is None:
        raise RuntimeError(f"Cannot decode video at {seconds:.2f} seconds")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibrate(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    try:
        empty, tree, full, bank, bank_hover, deposit = (
            _read(capture, t) for t in (0, 40, 390, 417, 415, 419)
        )
    finally:
        capture.release()

    def slots(image: np.ndarray) -> np.ndarray:
        return np.stack([
            image[752 + row * 36 - 16:752 + row * 36 + 16,
                  1713 + col * 42 - 16:1713 + col * 42 + 16]
            for row in range(7) for col in range(4)
        ])

    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids replacing an existing calibration.
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            empty=slots(empty),
            logs=slots(full),
            tab=tree[999:1028, 1551:1581],
            bank_header=bank[50:75, 760:900],
            hover_tree=full[28:42, 0:104],
            hover_bank=bank_hover[28:42, 0:114],
            hover_deposit=deposit[28:42, 0:122],
        )
    print(f"Saved video-derived templates: {output}")


def calibrate_route(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    orb = cv2.ORB_create(nfeatures=2000)
    references: dict[str, np.ndarray] = {}
    try:
        for name, seconds in (("trees_before", 390), ("bank", 414), ("trees_after", 435)):
            image = _read(capture, seconds)
            region = cv2.cvtColor(image[60:860, :1600], cv2.COLOR_RGB2GRAY)
            keypoints, descriptors = orb.detectAndCompute(region, None)
            if descriptors is None or len(keypoints) < 30:
                raise ValueError(f"Insufficient visual features for {name}")
            references[f"{name}_points"] = np.float32([point.pt for point in keypoints])
            references[f"{name}_descriptors"] = descriptors
    finally:
        capture.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **references)
    print(f"Saved recorded route scene features: {output}")


def calibrate_tree_views(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    sift = cv2.SIFT_create(nfeatures=3000)
    references: dict[str, np.ndarray] = {}
    try:
        for seconds in (90, 290):
            image = _read(capture, seconds)
            region = cv2.cvtColor(image[60:860, :1600], cv2.COLOR_RGB2GRAY)
            keypoints, descriptors = sift.detectAndCompute(region, None)
            if descriptors is None or len(keypoints) < 70:
                raise ValueError(f"Insufficient visual features at {seconds} seconds")
            references[f"trees_{seconds}_points"] = np.float32([point.pt for point in keypoints])
            references[f"trees_{seconds}_descriptors"] = descriptors
    finally:
        capture.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **references)
    print(f"Saved recorded tree view features: {output}")


def calibrate_minimap(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    minimap_frames: dict[int, np.ndarray] = {}
    try:
        fps = max(1, round(capture.get(cv2.CAP_PROP_FPS)))
        frame_index = 0
        while True:
            if frame_index % fps == 0:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                client = cv2.cvtColor(
                    frame[VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH],
                    cv2.COLOR_BGR2RGB,
                )
                minimap_frames[frame_index // fps] = crop_minimap(client, MINIMAP_RADIUS).copy()
            elif not capture.grab():
                break
            frame_index += 1
    finally:
        capture.release()

    if 435 not in minimap_frames:
        raise ValueError("Recording is shorter than expected for minimap calibration")

    radius = MINIMAP_RADIUS
    reg_radius = MATCH_RADIUS
    offset = radius - reg_radius
    full_mask = _circle_mask(radius) > 0
    reg_mask = _circle_mask(reg_radius)
    canvas_h, canvas_w = 500, 500
    origin_x, origin_y = 250, 220
    accum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    weight = np.zeros((canvas_h, canvas_w), dtype=np.float64)

    def add_frame(mm: np.ndarray, px: int, py: int) -> None:
        clean = full_mask & (~_dynamic_dot_mask(mm))
        accum[py - radius:py + radius + 1, px - radius:px + radius + 1][clean] += mm[clean]
        weight[py - radius:py + radius + 1, px - radius:px + radius + 1][clean] += 1.0

    def stitch_sequence(seconds_list: list[int], start_xy: tuple[int, int]) -> dict[int, tuple[int, int]]:
        px, py = start_xy
        prev_mm = minimap_frames[seconds_list[0]]
        positions = {seconds_list[0]: (px, py)}
        for sec in seconds_list[1:]:
            curr_mm = minimap_frames[sec]
            inner = curr_mm[offset:offset + 2 * reg_radius + 1, offset:offset + 2 * reg_radius + 1]
            res = cv2.matchTemplate(prev_mm, inner, cv2.TM_CCOEFF_NORMED, mask=reg_mask)
            _, step_score, _, step_loc = cv2.minMaxLoc(res)
            tx = px + (step_loc[0] + reg_radius) - radius
            ty = py + (step_loc[1] + reg_radius) - radius

            # Re-anchor locally against the accumulated atlas when coverage is high to prevent drift.
            pad = 12
            sub_w = weight[ty - reg_radius - pad:ty + reg_radius + 1 + pad,
                           tx - reg_radius - pad:tx + reg_radius + 1 + pad]
            anchored = False
            if sub_w.shape == (2 * (reg_radius + pad) + 1, 2 * (reg_radius + pad) + 1) and (sub_w > 0).mean() > 0.90:
                sub_accum = accum[ty - reg_radius - pad:ty + reg_radius + 1 + pad,
                                  tx - reg_radius - pad:tx + reg_radius + 1 + pad]
                sub_atlas = np.zeros_like(sub_accum, dtype=np.uint8)
                v = sub_w > 0
                sub_atlas[v] = np.clip(sub_accum[v] / sub_w[v, None], 0, 255).astype(np.uint8)
                res_a = cv2.matchTemplate(sub_atlas, inner, cv2.TM_CCOEFF_NORMED, mask=reg_mask)
                _, anchor_score, _, anchor_loc = cv2.minMaxLoc(res_a)
                if anchor_score >= 0.80:
                    px = (tx - pad) + anchor_loc[0]
                    py = (ty - pad) + anchor_loc[1]
                    add_frame(curr_mm, px, py)
                    anchored = True
            if not anchored:
                if step_score < 0.55:
                    raise ValueError(f"Minimap tracking lost at {sec} seconds (score={step_score:.3f})")
                px, py = tx, ty
                if step_score >= 0.72:
                    add_frame(curr_mm, px, py)
            positions[sec] = (px, py)
            prev_mm = curr_mm
        return positions

    add_frame(minimap_frames[390], origin_x, origin_y)
    max_sec = max(minimap_frames)
    fwd = stitch_sequence(list(range(390, max_sec + 1)), (origin_x, origin_y))
    bwd = stitch_sequence(list(range(390, -1, -1)), (origin_x, origin_y))
    all_pos = {**bwd, **fwd}

    valid = weight > 0
    atlas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    atlas[valid] = np.clip(accum[valid] / weight[valid, None], 0, 255).astype(np.uint8)
    ys, xs = np.where(valid)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    atlas_crop = atlas[y0:y1, x0:x1]
    valid_crop = valid[y0:y1, x0:x1].astype(np.uint8)

    # Derive strictly non-overlapping tree-grove and bank-booth arrival zones.
    tree_pts = np.array([(all_pos[s][0] - x0, all_pos[s][1] - y0) for s in list(range(0, 396)) + [435, 436]])
    bank_pts = np.array([(all_pos[s][0] - x0, all_pos[s][1] - y0) for s in range(412, 429)])
    bank_x_min = max(0, int(bank_pts[:, 0].min()) - 10)
    bank_box = np.array([
        bank_x_min,
        max(0, int(bank_pts[:, 1].min()) - 10),
        min(atlas_crop.shape[1] - 1, int(bank_pts[:, 0].max()) + 10),
        min(atlas_crop.shape[0] - 1, int(bank_pts[:, 1].max()) + 10),
    ], dtype=np.int32)
    # Keep tree zone west of the connecting road (leaving a clear corridor before the bank).
    trees_x_max = min(atlas_crop.shape[1] - 1, int(tree_pts[:, 0].max()), bank_x_min - 26)
    trees_box = np.array([
        max(0, int(tree_pts[:, 0].min()) - 12),
        max(0, int(tree_pts[:, 1].min()) - 12),
        trees_x_max,
        min(atlas_crop.shape[0] - 1, int(tree_pts[:, 1].max()) + 10),
    ], dtype=np.int32)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            atlas=atlas_crop,
            valid=valid_crop,
            trees_box=trees_box,
            bank_box=bank_box,
        )
    print(f"Saved recorded minimap atlas ({atlas_crop.shape[1]}x{atlas_crop.shape[0]}): {output}")


def calibrate_evidence(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    try:
        cursor_frame, bank_before, bank_frame = (_read(capture, t) for t in (10, 419, 420))
    finally:
        capture.release()
    cursor = cv2.cvtColor(cursor_frame[493:511, 880:893], cv2.COLOR_RGB2GRAY)
    white = (cursor > 210).astype(np.uint8)
    border = (cv2.dilate(white, np.ones((3, 3), dtype=np.uint8)) > 0) & (cursor < 50)
    evidence: dict[str, np.ndarray] = {
        "cursor_template": np.where(white, 255, 0).astype(np.uint8),
        "cursor_mask": ((white > 0) | border).astype(np.uint8) * 255,
    }
    positions = {
        "1": (645, 158, 3), "2": (885, 230, 5), "3": (933, 122, 5),
        "4": (645, 122, 4), "5": (789, 230, 5), "6": (789, 158, 5),
        "7": (650, 122, 5), "8": (892, 230, 5),
    }
    for digit, (x, y, width) in positions.items():
        sample = bank_frame[y:y + 8, x:x + width]
        glyph = (sample[:, :, 0] > 160) & (sample[:, :, 1] > 160)
        columns = np.flatnonzero(glyph.any(axis=0))
        if not len(columns):
            raise ValueError(f"No recorded glyph for digit {digit}")
        evidence[f"digit_{digit}"] = glyph[:, columns[0]:columns[-1] + 1].astype(np.uint8)
    evidence.update(_extra_digits(bank_before, bank_frame))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **evidence)
    print(f"Saved recorded cursor and bank quantity evidence: {output}")


def _extra_digits(bank_before: np.ndarray, bank_after: np.ndarray) -> dict[str, np.ndarray]:
    # The orange bank slot counter changes from 29 to 30 in the recording.
    return {
        "digit_9": (bank_before[52:60, 607:612, 1] > 140).astype(np.uint8),
        "digit_0": (bank_after[52:60, 606:611, 1] > 140).astype(np.uint8),
    }


def calibrate_digits(video: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing profile: {output}")
    if _fingerprint(video) != VIDEO_SHA256:
        raise ValueError("Recording fingerprint differs from the verified calibration source")
    capture = _open(video)
    try:
        bank_before, bank_after = (_read(capture, t) for t in (419, 420))
    finally:
        capture.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(file, **_extra_digits(bank_before, bank_after))
    print(f"Saved recorded zero and nine glyphs: {output}")


class VideoImage:
    def __init__(self, image: np.ndarray) -> None:
        self.rgb = image.tobytes()
        self.size = (image.shape[1], image.shape[0])


def inspect(video: Path, profile: Path, times: list[float]) -> None:
    if not profile.is_file():
        raise FileNotFoundError(f"Calibration profile not found: {profile}")
    vision = Vision(profile)
    evidence = profile.parent / "video_evidence.npz"
    cursor = RecordedCursor(evidence) if evidence.is_file() else None
    capture = _open(video)
    try:
        for sequence, seconds in enumerate(times, 1):
            screenshot = _read(capture, seconds)
            client = screenshot[VIDEO_TITLE_HEIGHT:VIDEO_TITLE_HEIGHT + CLIENT_HEIGHT, :CLIENT_WIDTH]
            frame = Frame(Rect(0, VIDEO_TITLE_HEIGHT, CLIENT_WIDTH, CLIENT_HEIGHT), VideoImage(client), sequence)
            obs = vision.detect(frame)
            slots = obs.inventory_slots
            print(json.dumps({
                "seconds": seconds,
                "logs": obs.log_count,
                "inventory_full": obs.inventory_full,
                "unknown_slots": slots.count("unknown") if slots is not None else None,
                "bank_open": obs.bank_open,
                "hover": obs.hover,
                "scene_candidate": obs.scene_candidate,
                "minimap_position": obs.minimap_position,
                "tree_candidate_client": obs.tree_candidate,
                "bank_candidate_client": obs.bank_candidate,
                "bank_log_candidate": obs.bank_log_candidate,
                "recorded_cursor_client": cursor.locate(client) if cursor else None,
            }, ensure_ascii=False))
    finally:
        capture.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline calibration and inspection of the supplied video")
    parser.add_argument(
        "command", choices=("calibrate", "calibrate-route", "calibrate-tree-views",
                            "calibrate-minimap", "calibrate-evidence", "calibrate-digits", "inspect")
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--times", type=float, nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "calibrate":
            calibrate(args.video, args.profile or PROFILE)
        elif args.command == "calibrate-route":
            calibrate_route(args.video, args.profile or ROUTE_PROFILE)
        elif args.command == "calibrate-tree-views":
            calibrate_tree_views(args.video, args.profile or TREE_VIEWS_PROFILE)
        elif args.command == "calibrate-minimap":
            calibrate_minimap(args.video, args.profile or MINIMAP_PROFILE)
        elif args.command == "calibrate-evidence":
            calibrate_evidence(args.video, args.profile or EVIDENCE_PROFILE)
        elif args.command == "calibrate-digits":
            calibrate_digits(args.video, args.profile or DIGIT_PROFILE)
        else:
            inspect(args.video, args.profile or PROFILE, args.times or [20, 40, 80, 90, 150, 300, 390, 403, 415, 417, 419, 420, 429, 435])
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
