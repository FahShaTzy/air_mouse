"""Offline unit tests for Air Mouse Studio core filters, trackers, hybrid fusion, and Win32 structs."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, EyeTrackingStyle, HandTrackingStyle  # noqa: E402
from src.eye_tracker import (  # noqa: E402
    EyeGazeProcessor,
    extract_eye_features,
    fit_calibration,
    fit_head_calibration,
)
from src.hand_tracker import HandGestureProcessor, compute_stable_anchor  # noqa: E402
from src.hybrid_controller import HybridController  # noqa: E402
from src.smoothing import (  # noqa: E402
    DwellDetector,
    FixationLock,
    HysteresisBool,
    OneEuroFilter,
    OneEuroFilter2D,
)
from src.win_input import (  # noqa: E402
    INPUT,
    INPUT_MOUSE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_WHEEL,
    WinMouseController,
    normalize_virtual_coords,
)


@dataclass
class Pt:
    x: float
    y: float
    z: float = 0.0


def make_hand_landmarks(
    cx: float = 0.5,
    cy: float = 0.5,
    palm: float = 0.16,
    thumb: bool = True,
    index: bool = True,
    middle: bool = True,
    ring: bool = True,
    pinky: bool = True,
    pinch_idx: bool = False,
    pinch_mid: bool = False,
) -> list[Pt]:
    """Generate a synthetic 21-point hand matching MediaPipe landmark topology."""
    lm = [Pt(cx, cy) for _ in range(21)]
    lm[0] = Pt(cx, cy + palm)  # Wrist

    # MCP knuckles
    lm[5] = Pt(cx - palm * 0.35, cy)  # Index MCP
    lm[9] = Pt(cx, cy)                 # Middle MCP
    lm[13] = Pt(cx + palm * 0.30, cy + palm * 0.05)
    lm[17] = Pt(cx + palm * 0.55, cy + palm * 0.12)

    # Thumb chain
    lm[1] = Pt(cx - palm * 0.30, cy + palm * 0.72)
    lm[2] = Pt(cx - palm * 0.52, cy + palm * 0.48)
    lm[3] = Pt(cx - palm * 0.65, cy + palm * 0.30)
    if thumb:
        lm[4] = Pt(cx - palm * 0.85, cy + palm * 0.18)
    else:
        lm[4] = Pt(cx - palm * 0.25, cy + palm * 0.32)

    def set_finger(mcp_i: int, pip_i: int, dip_i: int, tip_i: int, extended: bool) -> None:
        mx, my = lm[mcp_i].x, lm[mcp_i].y
        if extended:
            lm[pip_i] = Pt(mx, my - palm * 0.45)
            lm[dip_i] = Pt(mx, my - palm * 0.75)
            lm[tip_i] = Pt(mx, my - palm * 1.02)
        else:
            lm[pip_i] = Pt(mx, my - palm * 0.18)
            lm[dip_i] = Pt(mx, my + palm * 0.10)
            lm[tip_i] = Pt(mx, my + palm * 0.24)

    set_finger(5, 6, 7, 8, index)
    set_finger(9, 10, 11, 12, middle)
    set_finger(13, 14, 15, 16, ring)
    set_finger(17, 18, 19, 20, pinky)

    if pinch_idx:
        target = Pt(cx - palm * 0.42, cy - palm * 0.35)
        lm[4] = Pt(target.x, target.y)
        lm[8] = Pt(target.x + palm * 0.08, target.y)
    elif pinch_mid:
        target = Pt(cx - palm * 0.10, cy - palm * 0.38)
        lm[4] = Pt(target.x, target.y)
        lm[12] = Pt(target.x + palm * 0.08, target.y)
        lm[8] = Pt(cx - palm * 0.35, cy - palm * 1.05)

    return lm


def make_face_landmarks(
    iris_rx: float = 0.50,
    iris_ry: float = 0.00,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
) -> list[Pt]:
    """Generate a synthetic 478-point face with exact iris & head-pose ratios."""
    lm = [Pt(0.5, 0.5) for _ in range(478)]
    # Outer face bounds
    lm[234] = Pt(0.30, 0.50)
    lm[454] = Pt(0.70, 0.50)  # face_w = 0.40
    lm[10] = Pt(0.50, 0.20)
    lm[152] = Pt(0.50, 0.80)  # face_h = 0.60
    lm[1] = Pt(0.50 + head_yaw * 0.40, 0.50 + head_pitch * 0.60)

    # Left eye in frame (33, 133), iris 468
    lm[33] = Pt(0.38, 0.42)
    lm[133] = Pt(0.46, 0.42)  # eye_w = 0.08
    lm[468] = Pt(0.38 + iris_rx * 0.08, 0.42 + iris_ry * 0.08)

    # Right eye in frame (362, 263), iris 473
    lm[362] = Pt(0.54, 0.42)
    lm[263] = Pt(0.62, 0.42)  # eye_w = 0.08
    lm[473] = Pt(0.54 + iris_rx * 0.08, 0.42 + iris_ry * 0.08)
    return lm


class TestSmoothing(unittest.TestCase):
    def test_one_euro_jitter_suppression_and_tracking(self) -> None:
        flt = OneEuroFilter(min_cutoff=0.8, beta=0.01)
        rng = np.random.default_rng(42)
        raw = [100.0 + float(rng.normal(0.0, 5.0)) for _ in range(40)]
        filtered = [flt.filter(x, 1.0 / 30.0) for x in raw]
        # Filtered jitter std must be substantially lower than raw jitter
        self.assertLess(float(np.std(filtered[10:])), float(np.std(raw[10:])) * 0.65)
        # Fast jump should track quickly
        for _ in range(15):
            y = flt.filter(500.0, 1.0 / 30.0)
        self.assertGreater(y, 460.0)

    def test_one_euro_2d_deadzone(self) -> None:
        f2 = OneEuroFilter2D(deadzone_px=5.0)
        x0, y0 = f2.filter(100.0, 100.0, 0.033)
        x1, y1 = f2.filter(101.0, 100.5, 0.033)
        self.assertEqual((x0, y0), (x1, y1))

    def test_one_euro_2d_pixel_scale_suppresses_jitter(self) -> None:
        f2 = OneEuroFilter2D(scale_x=1920.0, scale_y=1080.0)
        f2.set_eye_smoothness(0.55)
        rng = np.random.default_rng(123)
        raw_x = [960.0 + float(rng.normal(0.0, 30.0)) for _ in range(80)]
        raw_y = [540.0 + float(rng.normal(0.0, 30.0)) for _ in range(80)]
        out = [f2.filter(rx, ry, 1.0 / 30.0) for rx, ry in zip(raw_x, raw_y)]
        ox = [p[0] for p in out[20:]]
        oy = [p[1] for p in out[20:]]
        self.assertLess(float(np.std(ox)), float(np.std(raw_x[20:])) * 0.35)
        self.assertLess(float(np.std(oy)), float(np.std(raw_y[20:])) * 0.35)

    def test_fixation_lock_stability_spike_and_unlock(self) -> None:
        lock = FixationLock(lock_radius_px=28.0, unlock_radius_px=44.0, break_frames=2, settle_frames=3)
        p0 = lock.update(500.0, 500.0)
        self.assertEqual(p0, (500.0, 500.0))
        # Drift inside lock radius -> exact 0px drift
        self.assertEqual(lock.update(518.0, 512.0), p0)
        self.assertEqual(lock.update(485.0, 490.0), p0)
        # Single-frame spike outside unlock radius must NOT break lock
        self.assertEqual(lock.update(650.0, 500.0), p0)
        # Back inside resets outside counter
        self.assertEqual(lock.update(505.0, 500.0), p0)
        # Sustained shift breaks lock and glides toward target
        lock.update(750.0, 500.0)
        p_break = lock.update(750.0, 500.0)
        self.assertGreater(p_break[0], 560.0)
        # Settle at new target and re-lock
        for _ in range(18):
            last = lock.update(750.0, 500.0)
        self.assertTrue(lock._locked)
        self.assertAlmostEqual(last[0], 750.0, delta=15.0)

    def test_hysteresis(self) -> None:
        h = HysteresisBool(on_threshold=0.28, off_threshold=0.36, invert=True)
        self.assertFalse(h.update(0.40))
        self.assertFalse(h.update(0.30))
        self.assertTrue(h.update(0.25))
        self.assertTrue(h.update(0.32))  # Stays active inside deadband
        self.assertFalse(h.update(0.38))

    def test_dwell_detector_trigger_and_rearm(self) -> None:
        d = DwellDetector(radius_px=25.0, duration_sec=0.8, rearm_sec=1.0)
        fired, prog = d.update(500, 300, 0.0)
        self.assertFalse(fired)
        self.assertEqual(prog, 0.0)
        fired, prog = d.update(505, 302, 0.4)
        self.assertFalse(fired)
        self.assertAlmostEqual(prog, 0.5, places=2)
        fired, _ = d.update(504, 301, 0.85)
        self.assertTrue(fired)
        # Holding at same spot must NOT spam repeat clicks
        fired, _ = d.update(504, 301, 2.5)
        self.assertFalse(fired)
        # Moving to new anchor rearms after cooldown
        fired, _ = d.update(700, 300, 2.6)
        self.assertFalse(fired)
        fired, _ = d.update(700, 300, 3.5)
        self.assertTrue(fired)


class TestHandTracker(unittest.TestCase):
    def test_anti_pinch_drift_anchor_stability(self) -> None:
        open_lm = make_hand_landmarks(0.5, 0.5, pinch_idx=False)
        pinch_lm = make_hand_landmarks(0.5, 0.5, pinch_idx=True)
        a1 = compute_stable_anchor(open_lm)
        a2 = compute_stable_anchor(pinch_lm)
        # Palm anchor moves ZERO even though index tip moved massively
        self.assertAlmostEqual(a1[0], a2[0], places=6)
        self.assertAlmostEqual(a1[1], a2[1], places=6)

    def test_left_click_and_double_click(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig()
        open_lm = make_hand_landmarks(0.5, 0.5)
        pinch_lm = make_hand_landmarks(0.5, 0.5, pinch_idx=True)

        proc.process(open_lm, 0.0, cfg)
        proc.process(pinch_lm, 0.05, cfg)
        out1 = proc.process(open_lm, 0.12, cfg)
        clicks1 = [e for e in out1.events if e.kind == "left_click"]
        self.assertEqual(len(clicks1), 1)
        self.assertEqual(clicks1[0].toast, "KLIK KIRI")

        proc.process(pinch_lm, 0.25, cfg)
        out2 = proc.process(open_lm, 0.32, cfg)
        clicks2 = [e for e in out2.events if e.kind == "left_click"]
        self.assertEqual(len(clicks2), 1)
        self.assertEqual(clicks2[0].toast, "DOUBLE KLIK")

    def test_drag_and_drop(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig()
        open_lm = make_hand_landmarks(0.5, 0.5)
        pinch_lm = make_hand_landmarks(0.5, 0.5, pinch_idx=True)

        proc.process(open_lm, 0.0, cfg)
        proc.process(pinch_lm, 0.05, cfg)
        out_hold = proc.process(pinch_lm, 0.35, cfg)
        self.assertTrue(any(e.kind == "left_down" for e in out_hold.events))
        self.assertTrue(out_hold.is_dragging)

        out_drop = proc.process(open_lm, 0.50, cfg)
        self.assertTrue(any(e.kind == "left_up" for e in out_drop.events))
        self.assertFalse(out_drop.is_dragging)

    def test_right_click(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig()
        out = proc.process(make_hand_landmarks(0.5, 0.5, pinch_mid=True), 0.1, cfg)
        self.assertTrue(any(e.kind == "right_click" for e in out.events))

    def test_fist_clutch_pauses_movement(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig()
        fist = make_hand_landmarks(0.3, 0.3, thumb=False, index=False, middle=False, ring=False, pinky=False)
        out = proc.process(fist, 0.1, cfg)
        self.assertEqual(out.hud_state, "PAUSE")
        self.assertFalse(any(e.kind == "move" for e in out.events))

    def test_peace_scroll(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig()
        p1 = make_hand_landmarks(0.5, 0.55, thumb=False, index=True, middle=True, ring=False, pinky=False)
        p2 = make_hand_landmarks(0.5, 0.45, thumb=False, index=True, middle=True, ring=False, pinky=False)
        proc.process(p1, 0.0, cfg)
        out = proc.process(p2, 0.05, cfg)
        scrolls = [e for e in out.events if e.kind == "scroll"]
        self.assertTrue(len(scrolls) >= 1 and scrolls[0].delta > 0)

    def test_air_shortcuts_volume_media_swipe(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        cfg = AppConfig(air_shortcuts_enabled=True)

        # Shaka volume up
        s1 = make_hand_landmarks(0.5, 0.55, thumb=True, index=False, middle=False, ring=False, pinky=True)
        s2 = make_hand_landmarks(0.5, 0.49, thumb=True, index=False, middle=False, ring=False, pinky=True)
        proc.process(s1, 0.0, cfg)
        out_v = proc.process(s2, 0.06, cfg)
        self.assertTrue(any(e.kind == "volume_up" for e in out_v.events))

        # Rock play/pause
        rock = make_hand_landmarks(0.5, 0.5, thumb=False, index=True, middle=False, ring=False, pinky=True)
        proc.process(rock, 1.0, cfg)
        out_m = proc.process(rock, 1.25, cfg)
        self.assertTrue(any(e.kind == "media_play_pause" for e in out_m.events))

        # 3-finger swipe right -> forward
        t1 = make_hand_landmarks(0.35, 0.5, thumb=False, index=True, middle=True, ring=True, pinky=False)
        t2 = make_hand_landmarks(0.46, 0.5, thumb=False, index=True, middle=True, ring=True, pinky=False)
        t3 = make_hand_landmarks(0.58, 0.5, thumb=False, index=True, middle=True, ring=True, pinky=False)
        proc.process(t1, 2.0, cfg)
        proc.process(t2, 2.05, cfg)
        out_sw = proc.process(t3, 2.10, cfg)
        self.assertTrue(any(e.kind == "nav_forward" for e in out_sw.events))

    def test_relative_touchpad_mode(self) -> None:
        proc = HandGestureProcessor(1920, 1080)
        proc.set_cursor_pos(960, 540)
        cfg = AppConfig(hand_style=HandTrackingStyle.RELATIVE, smoothness=0.0)
        proc.process(make_hand_landmarks(0.50, 0.50), 0.0, cfg)
        out = proc.process(make_hand_landmarks(0.55, 0.50), 0.04, cfg)
        self.assertGreater(out.cursor_xy[0], 960)


class TestEyeTracker(unittest.TestCase):
    def test_five_point_ridge_calibration_accuracy(self) -> None:
        # Ground-truth linear mapping from [1, iris_x, iris_y, yaw, pitch] -> (x_norm, y_norm)
        true_w = np.array([
            [0.10, 0.45],
            [0.80, 0.00],
            [0.00, 1.80],
            [1.50, 0.00],
            [0.00, 2.20],
        ])
        grid = [(0.5, 0.5), (0.12, 0.14), (0.88, 0.14), (0.12, 0.86), (0.88, 0.86)]
        feats = []
        targets = []
        rng = np.random.default_rng(7)
        for tx, ty in grid:
            for _ in range(10):
                ix = 0.25 + tx * 0.5 + float(rng.normal(0, 0.002))
                iy = -0.05 + ty * 0.1 + float(rng.normal(0, 0.001))
                yaw = (tx - 0.5) * 0.2 + float(rng.normal(0, 0.001))
                pitch = (ty - 0.5) * 0.15 + float(rng.normal(0, 0.001))
                vec = np.array([1.0, ix, iy, yaw, pitch])
                y = vec @ true_w
                feats.append(vec)
                targets.append((float(y[0]), float(y[1])))

        w = fit_calibration(feats, targets, ridge=1e-5)
        preds = np.asarray(feats) @ w
        err = np.max(np.abs(preds - np.asarray(targets)))
        self.assertLess(err, 0.01)

    def test_mirror_blink_swap_and_blink_freeze(self) -> None:
        lm = make_face_landmarks(iris_rx=0.5, iris_ry=0.0)
        # eyeBlinkRight in raw mirrored MediaPipe = user's physical LEFT eye
        f = extract_eye_features(lm, {"eyeBlinkRight": 0.82, "eyeBlinkLeft": 0.05})
        self.assertAlmostEqual(f.user_left_blink, 0.82, places=3)
        self.assertAlmostEqual(f.user_right_blink, 0.05, places=3)

        proc = EyeGazeProcessor(1920, 1080)
        cfg = AppConfig(dwell_click_enabled=False)
        out1 = proc.process(make_face_landmarks(iris_rx=0.5), {}, 0.0, cfg)
        # Move iris drastically while blinking -> cursor MUST stay frozen
        out2 = proc.process(
            make_face_landmarks(iris_rx=0.95),
            {"eyeBlinkRight": 0.85, "eyeBlinkLeft": 0.05},
            0.05,
            cfg,
        )
        self.assertEqual(out1.cursor_xy, out2.cursor_xy)

    def test_wink_clicks_and_double_blink_rejection(self) -> None:
        proc = EyeGazeProcessor(1920, 1080)
        cfg = AppConfig(dwell_click_enabled=False)
        lm = make_face_landmarks()

        # Left wink (user's left -> raw eyeBlinkRight)
        proc.process(lm, {"eyeBlinkRight": 0.75, "eyeBlinkLeft": 0.05}, 0.0, cfg)
        out_lw = proc.process(lm, {"eyeBlinkRight": 0.05, "eyeBlinkLeft": 0.05}, 0.22, cfg)
        self.assertTrue(any(e.kind == "left_click" for e in out_lw.events))

        # Right wink (user's right -> raw eyeBlinkLeft)
        proc.process(lm, {"eyeBlinkLeft": 0.75, "eyeBlinkRight": 0.05}, 1.0, cfg)
        out_rw = proc.process(lm, {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}, 1.22, cfg)
        self.assertTrue(any(e.kind == "right_click" for e in out_rw.events))

        # Natural double blink -> MUST NOT click
        proc.process(lm, {"eyeBlinkLeft": 0.80, "eyeBlinkRight": 0.80}, 2.0, cfg)
        out_db = proc.process(lm, {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}, 2.22, cfg)
        self.assertFalse(any(e.kind in ("left_click", "right_click") for e in out_db.events))

    def test_jaw_drag_toggle_and_brow_scroll(self) -> None:
        proc = EyeGazeProcessor(1920, 1080)
        cfg = AppConfig(dwell_click_enabled=False)
        lm = make_face_landmarks(head_pitch=-0.10)

        proc.process(lm, {"jawOpen": 0.65}, 0.0, cfg)
        out_on = proc.process(lm, {"jawOpen": 0.05}, 0.25, cfg)
        self.assertTrue(any(e.kind == "left_down" for e in out_on.events))

        proc.process(lm, {"jawOpen": 0.65}, 1.0, cfg)
        out_off = proc.process(lm, {"jawOpen": 0.05}, 1.25, cfg)
        self.assertTrue(any(e.kind == "left_up" for e in out_off.events))

        # Brow raise + looking up -> positive scroll
        out_sc = proc.process(lm, {"browInnerUp": 0.60}, 2.0, cfg)
        scrolls = [e for e in out_sc.events if e.kind == "scroll"]
        self.assertTrue(len(scrolls) >= 1 and scrolls[0].delta > 0)

    def test_calibration_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eye_cal.json"
            # Legacy v1 file (no version field) must be rejected
            p.write_text('{"weights": [[0.1, 0.2], [1, 0], [0, 10], [0, 0], [0, 0]]}', encoding="utf-8")
            proc_old = EyeGazeProcessor(1920, 1080, calibration_path=p)
            self.assertFalse(proc_old.is_calibrated)

            # v2 saves & loads both weights and head_weights
            w = np.ones((5, 2)) * 0.25
            hw = np.ones((3, 2)) * 0.50
            proc_old.set_calibration(w, head_weights=hw, save=True)
            self.assertTrue(p.exists())
            proc2 = EyeGazeProcessor(1920, 1080, calibration_path=p)
            self.assertTrue(proc2.is_calibrated)
            self.assertIsNotNone(proc2._head_weights)

    def test_extract_3d_pose_and_eyelook_fusion(self) -> None:
        lm = make_face_landmarks(iris_rx=0.5, iris_ry=0.0)
        yaw = 0.22
        pitch = -0.15
        # Construct rotation matrix Ry(yaw) * Rx(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.array([
            [cy, sy * sp, sy * cp],
            [0.0, cp, -sp],
            [-sy, cy * sp, cy * cp],
        ])
        f_3d = extract_eye_features(lm, {}, transform_matrix=mat)
        self.assertTrue(f_3d.has_3d_pose)
        self.assertGreater(f_3d.head_yaw, 0.15)
        self.assertLess(f_3d.head_pitch, -0.10)

        # Mirrored eyeLook* blendshape fusion shifts iris_x right when looking right in mirror
        f_look = extract_eye_features(
            lm,
            {
                "eyeLookInRight": 0.9,
                "eyeLookOutRight": 0.0,
                "eyeLookOutLeft": 0.9,
                "eyeLookInLeft": 0.0,
            },
        )
        self.assertGreater(f_look.iris_x, 0.55)

    def test_median_prefilter_rejects_one_frame_glitch(self) -> None:
        proc = EyeGazeProcessor(1920, 1080)
        cfg = AppConfig(dwell_click_enabled=False, smoothness=0.60)
        lm_base = make_face_landmarks(iris_rx=0.5, iris_ry=0.0)
        lm_spike = make_face_landmarks(iris_rx=0.98, iris_ry=0.35)
        for i in range(6):
            proc.process(lm_base, {}, i * 0.033, cfg)
        before = proc._cursor_x
        out_spike = proc.process(lm_spike, {}, 0.25, cfg)
        self.assertLess(abs(out_spike.cursor_xy[0] - before), 5.0)

    def test_head_only_style_ignores_iris_jitter(self) -> None:
        proc = EyeGazeProcessor(1920, 1080)
        cfg = AppConfig(
            dwell_click_enabled=False,
            eye_style=EyeTrackingStyle.HEAD_ONLY,
            smoothness=0.55,
        )
        lm1 = make_face_landmarks(iris_rx=0.20, iris_ry=-0.10, head_yaw=0.0, head_pitch=0.0)
        lm2 = make_face_landmarks(iris_rx=0.90, iris_ry=0.15, head_yaw=0.0, head_pitch=0.0)
        out1 = proc.process(lm1, {}, 0.0, cfg)
        out2 = proc.process(lm2, {}, 0.04, cfg)
        self.assertEqual(out1.cursor_xy, out2.cursor_xy)

    def test_standardized_weighted_ridge_bounds_iris_y(self) -> None:
        grid = [(0.5, 0.5), (0.12, 0.14), (0.88, 0.14), (0.12, 0.86), (0.88, 0.86)]
        feats = []
        targets = []
        rng = np.random.default_rng(99)
        for tx, ty in grid:
            for _ in range(15):
                # Very small noisy iris_y + clear head pitch signal
                ix = 0.45 + (tx - 0.5) * 0.08 + float(rng.normal(0, 0.015))
                iy = 0.00 + (ty - 0.5) * 0.02 + float(rng.normal(0, 0.015))
                yaw = (tx - 0.5) * 0.35 + float(rng.normal(0, 0.004))
                pitch = (ty - 0.5) * 0.28 + float(rng.normal(0, 0.004))
                feats.append(np.array([1.0, ix, iy, yaw, pitch]))
                targets.append((tx, ty))
        w = fit_calibration(feats, targets, ridge=0.08)
        hw = fit_head_calibration(feats, targets, ridge=0.05)
        self.assertLess(abs(float(w[2, 1])), 5.0)
        self.assertEqual(hw.shape, (3, 2))


class TestHybridController(unittest.TestCase):
    def test_look_to_jump_and_cooldown(self) -> None:
        eye = EyeGazeProcessor(1920, 1080)
        hand = HandGestureProcessor(1920, 1080)
        hybrid = HybridController(eye, hand, jump_distance_px=150.0, gaze_stable_sec=0.12, jump_cooldown_sec=0.5)
        hybrid.set_cursor_pos(200, 540)
        cfg = AppConfig(smoothness=0.0)

        far_face = make_face_landmarks(iris_rx=0.95, head_yaw=0.18)
        still_hand = make_hand_landmarks(0.5, 0.5)

        hybrid.process(far_face, {}, still_hand, 0.0, cfg)
        out = hybrid.process(far_face, {}, still_hand, 0.20, cfg)
        self.assertEqual(out.hud_state, "JUMP")
        self.assertEqual(out.toast_text, "VISION JUMP")
        # Subsequent glide frames move cursor rightward dramatically
        for i in range(4):
            out = hybrid.process(far_face, {}, still_hand, 0.24 + i * 0.03, cfg)
        self.assertGreater(out.cursor_xy[0], 1000)


class TestWinInput(unittest.TestCase):
    def test_input_struct_size_on_x64(self) -> None:
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(INPUT), 40)

    def test_normalize_virtual_coords_bounds(self) -> None:
        self.assertEqual(normalize_virtual_coords(0, 0, (0, 0, 1920, 1080)), (0, 0))
        self.assertEqual(normalize_virtual_coords(1919, 1079, (0, 0, 1920, 1080)), (65535, 65535))
        self.assertEqual(normalize_virtual_coords(-500, 5000, (0, 0, 1920, 1080)), (0, 65535))

    def test_controller_negative_scroll_and_yield_override(self) -> None:
        sent: list[INPUT] = []
        pos = [500, 500]

        def fake_send(inputs: list[INPUT]) -> int:
            sent.extend(inputs)
            return len(inputs)

        ctrl = WinMouseController(
            send_input_fn=fake_send,
            get_cursor_pos_fn=lambda: (pos[0], pos[1]),
            virtual_bounds_fn=lambda: (0, 0, 1920, 1080),
        )
        ctrl.move_abs(500, 500)
        ctrl.left_down()
        self.assertTrue(ctrl.left_is_down)

        # Negative wheel delta must NOT raise OverflowError
        ctrl.scroll(-120)
        wheel_evt = sent[-1]
        self.assertEqual(wheel_evt.type, INPUT_MOUSE)
        self.assertEqual(wheel_evt.mi.dwFlags, MOUSEEVENTF_WHEEL)
        self.assertEqual(wheel_evt.mi.mouseData, ctypes.c_uint32(-120).value)

        # Sudden real mouse jump triggers auto-yield and releases stuck left button
        pos[0] = 650
        yielded = ctrl.check_real_mouse_override(now=1.0, threshold_px=45.0, pause_sec=1.4)
        self.assertTrue(yielded)
        self.assertFalse(ctrl.left_is_down)
        self.assertEqual(sent[-1].mi.dwFlags, MOUSEEVENTF_LEFTUP)
        self.assertTrue(any(inp.mi.dwFlags == MOUSEEVENTF_LEFTDOWN for inp in sent))


if __name__ == "__main__":
    unittest.main()
