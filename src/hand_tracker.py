"""Hand gesture tracking logic (anti-pinch-drift) and MediaPipe HandLandmarker wrapper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .config import ActionEvent, AppConfig, HandTrackingStyle, TrackerOutput
from .smoothing import HysteresisBool, OneEuroFilter2D

# Standard 21-landmark hand skeleton connections for preview drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),
]


@dataclass
class _Pt:
    x: float
    y: float
    z: float = 0.0


def _dist(a: Any, b: Any) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def compute_palm_size(lm: Sequence[Any]) -> float:
    return max(0.04, _dist(lm[9], lm[0]))


def compute_stable_anchor(lm: Sequence[Any]) -> tuple[float, float]:
    """Palm-weighted anchor (MCP index + MCP middle + slight wrist) to eliminate pinch drift."""
    ax = 0.45 * float(lm[5].x) + 0.45 * float(lm[9].x) + 0.10 * float(lm[0].x)
    ay = 0.45 * float(lm[5].y) + 0.45 * float(lm[9].y) + 0.10 * float(lm[0].y)
    return ax, ay


def classify_finger_states(lm: Sequence[Any]) -> tuple[bool, bool, bool, bool, bool]:
    """Return (thumb, index, middle, ring, pinky) extension booleans using wrist-ratio."""
    wrist = lm[0]
    palm = compute_palm_size(lm)

    # Thumb: compare tip-to-pinky-MCP vs IP-to-pinky-MCP (orientation resilient)
    pinky_mcp = lm[17]
    thumb_ext = _dist(lm[4], pinky_mcp) > max(_dist(lm[3], pinky_mcp) * 1.12, palm * 0.52)

    def _finger_ext(tip_idx: int, pip_idx: int) -> bool:
        return _dist(lm[tip_idx], wrist) > _dist(lm[pip_idx], wrist) * 1.12

    return (
        thumb_ext,
        _finger_ext(8, 6),
        _finger_ext(12, 10),
        _finger_ext(16, 14),
        _finger_ext(20, 18),
    )


class HandGestureProcessor:
    """Pure state-machine processing 21 normalized hand landmarks into mouse actions."""

    def __init__(self, screen_w: int, screen_h: int) -> None:
        self.screen_w = max(1, int(screen_w))
        self.screen_h = max(1, int(screen_h))

        self._filter = OneEuroFilter2D(
            deadzone_px=1.2,
            scale_x=self.screen_w,
            scale_y=self.screen_h,
        )
        self._left_pinch_hyst = HysteresisBool(on_threshold=0.28, off_threshold=0.36, invert=True)
        self._right_pinch_hyst = HysteresisBool(on_threshold=0.28, off_threshold=0.36, invert=True)

        self._cursor_x = float(self.screen_w // 2)
        self._cursor_y = float(self.screen_h // 2)
        self._last_anchor: Optional[tuple[float, float]] = None
        self._last_t: Optional[float] = None
        self._last_seen_t: Optional[float] = None

        # Pinch / drag state
        self._left_pinch_active = False
        self._left_pinch_start_t = 0.0
        self._left_pinch_start_anchor: tuple[float, float] = (0.5, 0.5)
        self._drag_active = False
        self._last_left_click_t = -10.0

        self._right_pinch_active = False
        self._last_right_click_t = -10.0

        # Scroll & Volume accumulators
        self._scroll_prev_y: Optional[float] = None
        self._scroll_accum = 0.0
        self._volume_prev_y: Optional[float] = None
        self._volume_accum = 0.0

        # Rock (play/pause) hold
        self._rock_start_t: Optional[float] = None
        self._rock_fired = False
        self._last_media_t = -10.0

        # 3-finger horizontal swipe
        self._swipe_hist: deque[tuple[float, float]] = deque(maxlen=16)
        self._last_swipe_t = -10.0

        # Last computed metrics for overlay rendering
        self.last_anchor: Optional[tuple[float, float]] = None
        self.last_pinch_ratio_idx: float = 1.0
        self.last_pinch_ratio_mid: float = 1.0
        self.last_pose_name: str = "NONE"

    def set_screen_size(self, w: int, h: int) -> None:
        self.screen_w = max(1, int(w))
        self.screen_h = max(1, int(h))
        self._filter.set_scale(self.screen_w, self.screen_h)

    def set_cursor_pos(self, x: float, y: float) -> None:
        self._cursor_x = max(0.0, min(float(self.screen_w - 1), float(x)))
        self._cursor_y = max(0.0, min(float(self.screen_h - 1), float(y)))
        self._filter.reset()

    def reset_gesture_state(self, emit_release: bool = True) -> list[ActionEvent]:
        events: list[ActionEvent] = []
        if emit_release and self._drag_active:
            events.append(ActionEvent(kind="left_up", toast="DROP"))
        self._drag_active = False
        self._left_pinch_active = False
        self._right_pinch_active = False
        self._left_pinch_hyst.reset()
        self._right_pinch_hyst.reset()
        self._last_anchor = None
        self._scroll_prev_y = None
        self._scroll_accum = 0.0
        self._volume_prev_y = None
        self._volume_accum = 0.0
        self._rock_start_t = None
        self._rock_fired = False
        self._swipe_hist.clear()
        self._filter.reset()
        self.last_anchor = None
        self.last_pose_name = "NONE"
        return events

    def _sync_thresholds(self, config: AppConfig) -> None:
        self._left_pinch_hyst.on_threshold = config.pinch_press_ratio
        self._left_pinch_hyst.off_threshold = config.pinch_release_ratio
        self._right_pinch_hyst.on_threshold = config.pinch_press_ratio
        self._right_pinch_hyst.off_threshold = config.pinch_release_ratio
        self._filter.set_smoothness(config.smoothness)

    def _map_roi_to_screen(self, ax: float, ay: float, config: AppConfig) -> tuple[float, float]:
        x0 = config.roi_margin_x
        x1 = max(x0 + 0.1, 1.0 - config.roi_margin_x)
        y0 = config.roi_margin_top
        y1 = max(y0 + 0.1, 1.0 - config.roi_margin_bottom)
        nx = (ax - x0) / (x1 - x0)
        ny = (ay - y0) / (y1 - y0)
        # Apply sensitivity centered around 0.5
        nx = 0.5 + (nx - 0.5) * config.sensitivity
        ny = 0.5 + (ny - 0.5) * config.sensitivity
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))
        return nx * (self.screen_w - 1), ny * (self.screen_h - 1)

    def process(
        self,
        landmarks: Optional[Sequence[Any]],
        now: float,
        config: AppConfig,
        style_override: Optional[HandTrackingStyle] = None,
        relative_gain_scale: float = 1.0,
    ) -> TrackerOutput:
        self._sync_thresholds(config)
        events: list[ActionEvent] = []

        dt = 1.0 / 30.0 if self._last_t is None else max(1e-3, min(0.2, now - self._last_t))
        self._last_t = now

        if landmarks is None or len(landmarks) < 21:
            if self._drag_active and self._last_seen_t is not None and (now - self._last_seen_t) > 0.35:
                events.extend(self.reset_gesture_state(emit_release=True))
            elif self._last_anchor is not None and self._last_seen_t is not None and (now - self._last_seen_t) > 0.25:
                self._last_anchor = None
                self._scroll_prev_y = None
                self._volume_prev_y = None
                self._swipe_hist.clear()
                self._filter.reset()
            self.last_anchor = None
            self.last_pose_name = "NONE"
            return TrackerOutput(
                detected=False,
                cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
                events=events,
                hud_state="IDLE",
                status_label="Tangan tidak terdeteksi",
                is_dragging=self._drag_active,
            )

        self._last_seen_t = now
        palm = compute_palm_size(landmarks)
        ax, ay = compute_stable_anchor(landmarks)
        self.last_anchor = (ax, ay)

        d_idx = _dist(landmarks[4], landmarks[8]) / palm
        d_mid = _dist(landmarks[4], landmarks[12]) / palm
        self.last_pinch_ratio_idx = d_idx
        self.last_pinch_ratio_mid = d_mid

        anchor_dx = 0.0 if self._last_anchor is None else (ax - self._last_anchor[0])
        anchor_dy = 0.0 if self._last_anchor is None else (ay - self._last_anchor[1])
        hand_speed = math.hypot(anchor_dx, anchor_dy) / dt

        thumb_ext, idx_ext, mid_ext, ring_ext, pinky_ext = classify_finger_states(landmarks)
        four = (idx_ext, mid_ext, ring_ext, pinky_ext)
        is_fist_pose = (four == (False, False, False, False))

        # Suppress new pinch clicks while making a fist (clutch/pause gesture)
        allow_pinch = self._drag_active or self._left_pinch_active or not is_fist_pose

        # Update pinch hysteresis
        left_now = self._left_pinch_hyst.update(d_idx if allow_pinch else 1.0)
        right_candidate = (
            allow_pinch
            and (not left_now)
            and (not self._left_pinch_active)
            and (d_mid < d_idx * 0.92)
        )
        right_now = self._right_pinch_hyst.update(d_mid if right_candidate else 1.0)

        hud_state = "MOVE"
        hud_progress = 0.0
        toast = ""
        status_label = "Gerak Kursor"

        # ------------------------------------------------------------------
        # 1. Left pinch state machine (Click / Double Click / Drag & Drop)
        # ------------------------------------------------------------------
        if left_now and not self._left_pinch_active:
            self._left_pinch_active = True
            self._left_pinch_start_t = now
            self._left_pinch_start_anchor = (ax, ay)

        if self._left_pinch_active:
            hold_t = now - self._left_pinch_start_t
            move_from_start = math.hypot(
                ax - self._left_pinch_start_anchor[0],
                ay - self._left_pinch_start_anchor[1],
            )
            if left_now:
                if not self._drag_active and (
                    hold_t >= config.drag_hold_sec
                    or (hold_t >= config.drag_early_hold_sec and move_from_start >= config.drag_early_move_norm)
                ):
                    self._drag_active = True
                    events.append(ActionEvent(kind="left_down", toast="DRAG"))
                    toast = "DRAG"
                if self._drag_active:
                    hud_state = "DRAG"
                    status_label = "Sedang Drag & Drop"
                else:
                    hud_state = "PRE_PINCH"
                    hud_progress = min(1.0, hold_t / max(0.05, config.drag_hold_sec))
                    status_label = "Pinch (tahan untuk Drag)"
            else:
                # Left pinch released
                self._left_pinch_active = False
                if self._drag_active:
                    self._drag_active = False
                    events.append(ActionEvent(kind="left_up", toast="DROP"))
                    toast = "DROP"
                    status_label = "Drop selesai"
                else:
                    if (now - self._last_left_click_t) <= config.double_click_window_sec:
                        toast = "DOUBLE KLIK"
                    else:
                        toast = "KLIK KIRI"
                    self._last_left_click_t = now
                    events.append(ActionEvent(kind="left_click", toast=toast))
                    status_label = toast

        # ------------------------------------------------------------------
        # 2. Right pinch (thumb + middle) -> Right Click
        # ------------------------------------------------------------------
        if right_now and not self._right_pinch_active:
            self._right_pinch_active = True
            if (now - self._last_right_click_t) > 0.35:
                self._last_right_click_t = now
                toast = "KLIK KANAN"
                events.append(ActionEvent(kind="right_click", toast=toast))
                status_label = toast
        elif not right_now:
            self._right_pinch_active = False

        # ------------------------------------------------------------------
        # 3. Pose classification when not dragging or actively pinching
        # ------------------------------------------------------------------
        is_fist = four == (False, False, False, False) and not self._left_pinch_active
        is_peace = four == (True, True, False, False) and not self._left_pinch_active
        is_shaka = (
            config.air_shortcuts_enabled
            and thumb_ext
            and four == (False, False, False, True)
            and not self._left_pinch_active
        )
        is_rock = (
            config.air_shortcuts_enabled
            and four == (True, False, False, True)
            and not self._left_pinch_active
        )
        is_three = (
            config.air_shortcuts_enabled
            and four == (True, True, True, False)
            and not self._left_pinch_active
        )

        # Reset auxiliary pose states when leaving them
        if not is_peace:
            self._scroll_prev_y = None
            self._scroll_accum = 0.0
        if not is_shaka:
            self._volume_prev_y = None
            self._volume_accum = 0.0
        if not is_rock:
            self._rock_start_t = None
            self._rock_fired = False
        if not is_three:
            self._swipe_hist.clear()

        active_style = style_override or config.hand_style

        if is_fist:
            self.last_pose_name = "FIST"
            hud_state = "PAUSE"
            status_label = "Pause / Clutch (Kepal)"
            self._filter.reset()
        elif is_peace:
            self.last_pose_name = "PEACE"
            hud_state = "SCROLL"
            status_label = "Scroll (✌️ naik/turun)"
            if self._scroll_prev_y is not None:
                dy = ay - self._scroll_prev_y
                if abs(dy) > 0.002:
                    # Hand moves up (dy < 0) -> scroll up (positive wheel delta)
                    self._scroll_accum += (-dy) * 1650.0 * config.sensitivity
                    step = int(self._scroll_accum)
                    if abs(step) >= 24:
                        events.append(ActionEvent(kind="scroll", delta=step))
                        self._scroll_accum -= step
            self._scroll_prev_y = ay
        elif is_shaka:
            self.last_pose_name = "SHAKA"
            hud_state = "VOLUME"
            status_label = "Volume (🤙 naik/turun)"
            if self._volume_prev_y is not None:
                dy = ay - self._volume_prev_y
                self._volume_accum += (-dy)
                if self._volume_accum >= 0.032:
                    events.append(ActionEvent(kind="volume_up", toast="VOL +"))
                    toast = "VOL +"
                    self._volume_accum = 0.0
                elif self._volume_accum <= -0.032:
                    events.append(ActionEvent(kind="volume_down", toast="VOL -"))
                    toast = "VOL -"
                    self._volume_accum = 0.0
            self._volume_prev_y = ay
        elif is_rock:
            self.last_pose_name = "ROCK"
            hud_state = "VOLUME"
            status_label = "Play/Pause (🤘 tahan)"
            if self._rock_start_t is None:
                self._rock_start_t = now
            held = now - self._rock_start_t
            hud_progress = min(1.0, held / 0.22)
            if not self._rock_fired and held >= 0.22 and (now - self._last_media_t) >= 1.5:
                self._rock_fired = True
                self._last_media_t = now
                toast = "PLAY / PAUSE"
                events.append(ActionEvent(kind="media_play_pause", toast=toast))
        elif is_three:
            self.last_pose_name = "THREE"
            hud_state = "MOVE"
            status_label = "Swipe 3-Jari (Back/Forward)"
            self._swipe_hist.append((now, ax))
            while self._swipe_hist and (now - self._swipe_hist[0][0]) > 0.28:
                self._swipe_hist.popleft()
            if len(self._swipe_hist) >= 3 and (now - self._last_swipe_t) >= 0.9:
                disp = self._swipe_hist[-1][1] - self._swipe_hist[0][1]
                if disp >= 0.16:
                    self._last_swipe_t = now
                    self._swipe_hist.clear()
                    toast = "FORWARD →"
                    events.append(ActionEvent(kind="nav_forward", toast=toast))
                elif disp <= -0.16:
                    self._last_swipe_t = now
                    self._swipe_hist.clear()
                    toast = "← BACK"
                    events.append(ActionEvent(kind="nav_back", toast=toast))
        else:
            # Move cursor (Open Palm, Index Only, or actively Dragging)
            self.last_pose_name = "DRAG" if self._drag_active else "MOVE"

            # Pinch-approach damping prevents cursor drift right before clicking
            damp = 1.0
            if not self._drag_active and d_idx < config.pinch_freeze_ratio:
                damp = 0.08
                if hud_state == "MOVE":
                    hud_state = "PRE_PINCH"

            if active_style == HandTrackingStyle.ABSOLUTE:
                raw_x, raw_y = self._map_roi_to_screen(ax, ay, config)
                if damp < 0.5 and self._last_anchor is not None:
                    # Blend heavily toward previous cursor to lock aim while pinching
                    target_x = self._cursor_x + (raw_x - self._cursor_x) * damp
                    target_y = self._cursor_y + (raw_y - self._cursor_y) * damp
                else:
                    target_x, target_y = raw_x, raw_y
                fx, fy = self._filter.filter(target_x, target_y, dt)
                self._cursor_x = max(0.0, min(float(self.screen_w - 1), fx))
                self._cursor_y = max(0.0, min(float(self.screen_h - 1), fy))
                events.append(ActionEvent(kind="move", x=int(self._cursor_x), y=int(self._cursor_y)))
            else:
                # RELATIVE touchpad mode with pointer acceleration
                if self._last_anchor is not None:
                    gain = (
                        (0.7 + min(2.8, hand_speed * 1.4))
                        * config.sensitivity
                        * relative_gain_scale
                        * float(self.screen_w)
                        * 1.35
                    )
                    dx_px = anchor_dx * gain * damp
                    dy_px = anchor_dy * gain * damp
                    tx = max(0.0, min(float(self.screen_w - 1), self._cursor_x + dx_px))
                    ty = max(0.0, min(float(self.screen_h - 1), self._cursor_y + dy_px))
                    fx, fy = self._filter.filter(tx, ty, dt)
                    self._cursor_x = max(0.0, min(float(self.screen_w - 1), fx))
                    self._cursor_y = max(0.0, min(float(self.screen_h - 1), fy))
                    events.append(ActionEvent(kind="move", x=int(self._cursor_x), y=int(self._cursor_y)))

        self._last_anchor = (ax, ay)

        return TrackerOutput(
            detected=True,
            cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
            events=events,
            hud_state=hud_state,
            hud_progress=hud_progress,
            status_label=status_label,
            toast_text=toast,
            is_dragging=self._drag_active,
            hand_speed=hand_speed,
        )


def draw_hand_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[Any]],
    output: TrackerOutput,
    config: AppConfig,
    draw_roi: bool = True,
) -> None:
    """Annotate webcam preview with ROI box, hand skeleton, anchor, and pinch bar."""
    h, w = frame_bgr.shape[:2]

    if draw_roi and config.hand_style == HandTrackingStyle.ABSOLUTE:
        x0 = int(config.roi_margin_x * w)
        x1 = int((1.0 - config.roi_margin_x) * w)
        y0 = int(config.roi_margin_top * h)
        y1 = int((1.0 - config.roi_margin_bottom) * h)
        cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), (56, 189, 248), 1, cv2.LINE_AA)
        cv2.putText(
            frame_bgr,
            "ROI AKTIF",
            (x0 + 6, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (56, 189, 248),
            1,
            cv2.LINE_AA,
        )

    if landmarks is None or len(landmarks) < 21:
        return

    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (148, 163, 184), 2, cv2.LINE_AA)

    for i, (px, py) in enumerate(pts):
        color = (248, 250, 252)
        radius = 3
        if i in (4, 8, 12):
            color = (250, 204, 21)
            radius = 5
        cv2.circle(frame_bgr, (px, py), radius, color, -1, cv2.LINE_AA)

    # Draw pinch line between thumb tip (4) and index tip (8)
    pinch_color = (34, 197, 94) if output.hud_state in ("DRAG", "PRE_PINCH") else (250, 204, 21)
    cv2.line(frame_bgr, pts[4], pts[8], pinch_color, 2, cv2.LINE_AA)

    # Draw anti-drift palm anchor crosshair
    ax, ay = compute_stable_anchor(landmarks)
    cpx, cpy = int(ax * w), int(ay * h)
    cv2.circle(frame_bgr, (cpx, cpy), 9, (249, 115, 22) if output.is_dragging else (56, 189, 248), 2, cv2.LINE_AA)
    cv2.line(frame_bgr, (cpx - 13, cpy), (cpx + 13, cpy), (56, 189, 248), 1, cv2.LINE_AA)
    cv2.line(frame_bgr, (cpx, cpy - 13), (cpx, cpy + 13), (56, 189, 248), 1, cv2.LINE_AA)


class HandTracker:
    """Thin wrapper over MediaPipe Tasks HandLandmarker (VIDEO mode)."""

    def __init__(self, model_path: Path | str) -> None:
        import mediapipe as mp

        self._mp = mp
        self._last_ts_ms = 0

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> Optional[list[Any]]:
        ts = max(self._last_ts_ms + 1, int(timestamp_ms))
        self._last_ts_ms = ts
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        result = self._landmarker.detect_for_video(mp_image, ts)
        if result.hand_landmarks:
            return result.hand_landmarks[0]
        return None

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
