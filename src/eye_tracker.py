"""Eye-gaze + 3D head-assisted tracking (standardized ridge calibration) and FaceLandmarker wrapper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .config import ActionEvent, AppConfig, EyeTrackingStyle, TrackerOutput
from .smoothing import DwellDetector, FixationLock, OneEuroFilter2D

CALIBRATION_VERSION = 2

_EYE_LOOK_KEYS = (
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookOutLeft",
    "eyeLookInLeft",
    "eyeLookDownLeft",
    "eyeLookUpLeft",
    "eyeLookDownRight",
    "eyeLookUpRight",
)


@dataclass
class EyeFeatures:
    feature_vec: np.ndarray  # [1.0, iris_x, iris_y, head_yaw, head_pitch]
    iris_x: float
    iris_y: float
    head_yaw: float
    head_pitch: float
    user_left_blink: float   # Swapped for mirrored webcam frame!
    user_right_blink: float  # Swapped for mirrored webcam frame!
    jaw_open: float
    brow_up: float
    has_3d_pose: bool = False


def _eye_iris_ratio(
    lm: Sequence[Any],
    corner_a_idx: int,
    corner_b_idx: int,
    iris_indices: Sequence[int],
) -> tuple[float, float]:
    """Compute horizontal and vertical iris ratios relative to eye corners."""
    ca = lm[corner_a_idx]
    cb = lm[corner_b_idx]
    ix = float(np.mean([float(lm[i].x) for i in iris_indices]))
    iy = float(np.mean([float(lm[i].y) for i in iris_indices]))
    x_min = min(float(ca.x), float(cb.x))
    x_max = max(float(ca.x), float(cb.x))
    eye_w = max(1e-4, x_max - x_min)
    mid_y = 0.5 * (float(ca.y) + float(cb.y))
    rx = (ix - x_min) / eye_w
    ry = (iy - mid_y) / eye_w
    return rx, ry


def extract_eye_features(
    landmarks: Sequence[Any],
    blendshapes: Optional[dict[str, float]] = None,
    transform_matrix: Optional[np.ndarray] = None,
) -> Optional[EyeFeatures]:
    """Extract normalized gaze + head-pose features and mirrored blendshapes."""
    if landmarks is None or len(landmarks) < 474:
        return None

    bs = blendshapes or {}

    if len(landmarks) >= 478:
        left_iris_ids = (468, 469, 470, 471, 472)
        right_iris_ids = (473, 474, 475, 476, 477)
    else:
        left_iris_ids = (468,)
        right_iris_ids = (473,)

    lx, ly = _eye_iris_ratio(landmarks, 33, 133, left_iris_ids)
    rx, ry = _eye_iris_ratio(landmarks, 362, 263, right_iris_ids)
    lm_iris_x = 0.5 * (lx + rx)
    lm_iris_y = 0.5 * (ly + ry)

    # Fuse MediaPipe eyeLook* blendshapes when available (smoother in webcam frames)
    if any(k in bs for k in _EYE_LOOK_KEYS):
        bs_x = 0.5 * (
            (float(bs.get("eyeLookInRight", 0.0)) - float(bs.get("eyeLookOutRight", 0.0)))
            + (float(bs.get("eyeLookOutLeft", 0.0)) - float(bs.get("eyeLookInLeft", 0.0)))
        )
        bs_y = 0.5 * (
            (float(bs.get("eyeLookDownLeft", 0.0)) - float(bs.get("eyeLookUpLeft", 0.0)))
            + (float(bs.get("eyeLookDownRight", 0.0)) - float(bs.get("eyeLookUpRight", 0.0)))
        )
        iris_x = 0.55 * lm_iris_x + 0.45 * (0.5 + 0.35 * bs_x)
        iris_y = 0.45 * lm_iris_y + 0.55 * (0.25 * bs_y)
    else:
        iris_x = lm_iris_x
        iris_y = lm_iris_y

    # Prefer smooth 3D head pose from facial transformation matrix when provided
    has_3d_pose = False
    if transform_matrix is not None:
        mat = np.asarray(transform_matrix, dtype=np.float64)
        if mat.shape == (4, 4):
            R = mat[:3, :3]
            rz = max(0.1, float(R[2, 2]))
            head_yaw = math.atan2(float(R[0, 2]), rz)
            head_pitch = math.atan2(-float(R[1, 2]), rz)
            has_3d_pose = True

    if not has_3d_pose:
        # Geometric fallback from nose tip relative to outer face bounds
        face_w = max(1e-4, abs(float(landmarks[454].x) - float(landmarks[234].x)))
        face_h = max(1e-4, abs(float(landmarks[152].y) - float(landmarks[10].y)))
        head_yaw = (
            float(landmarks[1].x) - 0.5 * (float(landmarks[234].x) + float(landmarks[454].x))
        ) / face_w
        head_pitch = (
            float(landmarks[1].y) - 0.5 * (float(landmarks[10].y) + float(landmarks[152].y))
        ) / face_h

    # CRITICAL: Webcam frame is horizontally flipped (cv2.flip(frame, 1)), so swap L/R blink!
    user_left_blink = float(bs.get("eyeBlinkRight", 0.0))
    user_right_blink = float(bs.get("eyeBlinkLeft", 0.0))
    jaw_open = float(bs.get("jawOpen", 0.0))
    brow_up = float(bs.get("browInnerUp", 0.0))

    vec = np.array([1.0, iris_x, iris_y, head_yaw, head_pitch], dtype=np.float64)
    return EyeFeatures(
        feature_vec=vec,
        iris_x=iris_x,
        iris_y=iris_y,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        user_left_blink=user_left_blink,
        user_right_blink=user_right_blink,
        jaw_open=jaw_open,
        brow_up=brow_up,
        has_3d_pose=has_3d_pose,
    )


def fit_calibration(
    feature_rows: Sequence[np.ndarray],
    target_xy_norm: Sequence[tuple[float, float]],
    ridge: float = 1e-2,
) -> np.ndarray:
    """Standardized weighted ridge regression mapping [1, iris_x, iris_y, yaw, pitch] -> (x_norm, y_norm)."""
    X = np.asarray(feature_rows, dtype=np.float64)
    Y = np.asarray(target_xy_norm, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 5:
        raise ValueError("feature_rows harus berbentuk (N, 5)")
    if Y.ndim != 2 or Y.shape[1] != 2 or Y.shape[0] != X.shape[0]:
        raise ValueError("target_xy_norm harus berbentuk (N, 2) sesuai jumlah sampel")
    if X.shape[0] < 5:
        raise ValueError("Minimal 5 sampel untuk kalibrasi")

    Xf = X[:, 1:]
    mu = np.mean(Xf, axis=0)
    sigma = np.maximum(np.std(Xf, axis=0), 1e-3)
    Xz = (Xf - mu) / sigma
    y_mu = np.mean(Y, axis=0)
    Yc = Y - y_mu

    # Heavier penalty on noisy iris channels (especially iris_y) relative to head pose
    n = float(X.shape[0])
    pen = np.array([ridge * 4.0, ridge * 8.0, ridge * 1.0, ridge * 1.0], dtype=np.float64)
    reg = np.diag(pen * max(1.0, n / 25.0))
    Wz = np.linalg.solve(Xz.T @ Xz + reg, Xz.T @ Yc)

    # Transform back to original feature space: (5, 2)
    W_feat = Wz / sigma[:, None]
    bias = y_mu - mu @ W_feat
    weights = np.vstack([bias[None, :], W_feat])
    return weights


def fit_head_calibration(
    feature_rows: Sequence[np.ndarray],
    target_xy_norm: Sequence[tuple[float, float]],
    ridge: float = 1e-2,
) -> np.ndarray:
    """Standardized ridge regression mapping [1, head_yaw, head_pitch] -> (x_norm, y_norm)."""
    X = np.asarray(feature_rows, dtype=np.float64)
    Y = np.asarray(target_xy_norm, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] not in (3, 5):
        raise ValueError("feature_rows harus berbentuk (N, 3) atau (N, 5)")
    if Y.ndim != 2 or Y.shape[1] != 2 or Y.shape[0] != X.shape[0]:
        raise ValueError("target_xy_norm harus berbentuk (N, 2) sesuai jumlah sampel")
    if X.shape[0] < 5:
        raise ValueError("Minimal 5 sampel untuk kalibrasi")

    Xh = X[:, 3:5] if X.shape[1] == 5 else X[:, 1:3]
    mu = np.mean(Xh, axis=0)
    sigma = np.maximum(np.std(Xh, axis=0), 1e-3)
    Xz = (Xh - mu) / sigma
    y_mu = np.mean(Y, axis=0)
    Yc = Y - y_mu

    n = float(X.shape[0])
    reg = np.eye(2, dtype=np.float64) * (float(ridge) * max(1.0, n / 25.0))
    Wz = np.linalg.solve(Xz.T @ Xz + reg, Xz.T @ Yc)

    W_feat = Wz / sigma[:, None]
    bias = y_mu - mu @ W_feat
    return np.vstack([bias[None, :], W_feat])  # Shape (3, 2)


class EyeGazeProcessor:
    """Stateful eye-gaze & facial-action processor (testable offline)."""

    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        calibration_path: Optional[Path | str] = None,
    ) -> None:
        self.screen_w = max(1, int(screen_w))
        self.screen_h = max(1, int(screen_h))
        self._calibration_path = Path(calibration_path) if calibration_path else None

        self._weights: Optional[np.ndarray] = None
        self._head_weights: Optional[np.ndarray] = None
        self._neutral: np.ndarray = np.array([1.0, 0.50, 0.0, 0.0, 0.0], dtype=np.float64)
        self._neutral_samples: list[np.ndarray] = []
        self._neutral_ready = False

        self._filter = OneEuroFilter2D(
            deadzone_px=0.0,
            scale_x=self.screen_w,
            scale_y=self.screen_h,
        )
        self._fixation = FixationLock()
        self._feat_buf: deque[np.ndarray] = deque(maxlen=5)
        self._dwell = DwellDetector(radius_px=30.0, duration_sec=1.0, rearm_sec=1.6)

        self._cursor_x = float(self.screen_w // 2)
        self._cursor_y = float(self.screen_h // 2)
        self._last_t: Optional[float] = None
        self._last_seen_t: Optional[float] = None
        self.last_features: Optional[EyeFeatures] = None

        # Wink state machines
        self._lwink_start: Optional[float] = None
        self._lwink_invalid = False
        self._rwink_start: Optional[float] = None
        self._rwink_invalid = False
        self._last_wink_click_t = -10.0

        # Jaw open drag toggle
        self._jaw_start: Optional[float] = None
        self._last_jaw_toggle_t = -10.0
        self._drag_active = False

        # Brow scroll accumulator
        self._scroll_accum = 0.0

        if self._calibration_path and self._calibration_path.exists():
            self.load_calibration(self._calibration_path)

    @property
    def is_calibrated(self) -> bool:
        return self._weights is not None or self._head_weights is not None

    def set_screen_size(self, w: int, h: int) -> None:
        self.screen_w = max(1, int(w))
        self.screen_h = max(1, int(h))
        self._filter.set_scale(self.screen_w, self.screen_h)

    def reset_tracking_state(self) -> None:
        self._feat_buf.clear()
        self._filter.reset()
        self._fixation.reset()
        self._dwell.reset()

    def set_calibration(
        self,
        weights: np.ndarray,
        head_weights: Optional[np.ndarray] = None,
        save: bool = True,
    ) -> None:
        arr = np.asarray(weights, dtype=np.float64)
        if arr.shape != (5, 2):
            raise ValueError("Bobot kalibrasi harus berbentuk (5, 2)")
        h_arr: Optional[np.ndarray] = None
        if head_weights is not None:
            h_arr = np.asarray(head_weights, dtype=np.float64)
            if h_arr.shape != (3, 2):
                raise ValueError("Bobot kalibrasi kepala harus berbentuk (3, 2)")

        self._weights = arr
        self._head_weights = h_arr
        self.reset_tracking_state()
        if save and self._calibration_path is not None:
            self._calibration_path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "version": CALIBRATION_VERSION,
                "weights": arr.tolist(),
            }
            if h_arr is not None:
                payload["head_weights"] = h_arr.tolist()
            self._calibration_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

    def load_calibration(self, path: Path | str) -> bool:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(data.get("version", 1)) != CALIBRATION_VERSION:
                return False
            w = np.asarray(data["weights"], dtype=np.float64)
            if w.shape != (5, 2):
                return False
            hw: Optional[np.ndarray] = None
            if "head_weights" in data and data["head_weights"] is not None:
                cand = np.asarray(data["head_weights"], dtype=np.float64)
                if cand.shape == (3, 2):
                    hw = cand
            self._weights = w
            self._head_weights = hw
            return True
        except Exception:
            pass
        return False

    def reset_neutral(self) -> bool:
        if self.last_features is None:
            return False
        self._neutral = self.last_features.feature_vec.copy()
        self._neutral_samples.clear()
        self._neutral_ready = True
        self.reset_tracking_state()
        return True

    def reset_actions(self, emit_release: bool = True) -> list[ActionEvent]:
        events: list[ActionEvent] = []
        if emit_release and self._drag_active:
            events.append(ActionEvent(kind="left_up", toast="DROP"))
        self._drag_active = False
        self._lwink_start = None
        self._rwink_start = None
        self._jaw_start = None
        self._scroll_accum = 0.0
        self._dwell.reset()
        return events

    def predict_norm(
        self,
        feat: EyeFeatures,
        sensitivity: float = 1.0,
        eye_style: EyeTrackingStyle = EyeTrackingStyle.EYE_AND_HEAD,
        feat_vec_override: Optional[np.ndarray] = None,
    ) -> tuple[float, float]:
        vec = feat_vec_override if feat_vec_override is not None else feat.feature_vec
        iris_x, iris_y, yaw, pitch = float(vec[1]), float(vec[2]), float(vec[3]), float(vec[4])

        if eye_style == EyeTrackingStyle.HEAD_ONLY:
            if self._head_weights is not None:
                hv = np.array([1.0, yaw, pitch], dtype=np.float64)
                xy = hv @ self._head_weights
                nx, ny = float(xy[0]), float(xy[1])
                nx = 0.5 + (nx - 0.5) * sensitivity
                ny = 0.5 + (ny - 0.5) * sensitivity
            else:
                d_yaw = yaw - float(self._neutral[3])
                d_pitch = pitch - float(self._neutral[4])
                if feat.has_3d_pose:
                    nx = 0.5 + d_yaw * 2.2 * sensitivity
                    ny = 0.5 + d_pitch * 2.8 * sensitivity
                else:
                    nx = 0.5 + d_yaw * 4.5 * sensitivity
                    ny = 0.5 + d_pitch * 5.0 * sensitivity
        elif self._weights is not None:
            xy = vec @ self._weights
            nx, ny = float(xy[0]), float(xy[1])
            nx = 0.5 + (nx - 0.5) * sensitivity
            ny = 0.5 + (ny - 0.5) * sensitivity
        else:
            # Uncalibrated fallback centered around neutral iris & head pose
            d_iris_x = iris_x - float(self._neutral[1])
            d_iris_y = iris_y - float(self._neutral[2])
            d_yaw = yaw - float(self._neutral[3])
            d_pitch = pitch - float(self._neutral[4])
            if feat.has_3d_pose:
                nx = 0.5 + (d_iris_x * 1.6 + d_yaw * 2.2) * sensitivity
                ny = 0.5 + (d_iris_y * 1.8 + d_pitch * 2.8) * sensitivity
            else:
                nx = 0.5 + (d_iris_x * 2.2 + d_yaw * 4.5) * sensitivity
                ny = 0.5 + (d_iris_y * 3.0 + d_pitch * 5.0) * sensitivity
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def process(
        self,
        landmarks: Optional[Sequence[Any]],
        blendshapes: Optional[dict[str, float]],
        now: float,
        config: AppConfig,
        enable_actions: bool = True,
        transform_matrix: Optional[np.ndarray] = None,
        use_fixation_lock: bool = True,
    ) -> TrackerOutput:
        dt = 1.0 / 30.0 if self._last_t is None else max(1e-3, min(0.2, now - self._last_t))
        self._last_t = now

        # Stricter normalized-space smoothing & magnetic fixation lock for Eye/Head tracking
        self._filter.set_eye_smoothness(config.smoothness)
        self._fixation.set_from_smoothness(config.smoothness)
        self._dwell.duration_sec = max(0.4, config.dwell_time_sec)
        self._dwell.radius_px = config.dwell_radius_px

        events: list[ActionEvent] = []
        if landmarks is None or len(landmarks) < 474:
            if self._last_seen_t is not None and (now - self._last_seen_t) > 0.35:
                self._feat_buf.clear()
                self._fixation.reset()
                self._filter.reset()
            self._dwell.reset()
            self.last_features = None
            return TrackerOutput(
                detected=False,
                cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
                events=events,
                hud_state="IDLE",
                status_label="Wajah / mata tidak terdeteksi",
                is_dragging=self._drag_active,
            )

        feat = extract_eye_features(landmarks, blendshapes, transform_matrix=transform_matrix)
        if feat is None:
            return TrackerOutput(detected=False, status_label="Landmark mata kurang")
        self._last_seen_t = now
        self.last_features = feat

        is_blinking = feat.user_left_blink > 0.35 or feat.user_right_blink > 0.35
        both_blink = feat.user_left_blink > 0.40 and feat.user_right_blink > 0.40

        # Auto-capture neutral pose from first 8 clean frames when uncalibrated
        if not is_blinking and not self._neutral_ready and not self.is_calibrated:
            self._neutral_samples.append(feat.feature_vec.copy())
            if len(self._neutral_samples) >= 8:
                self._neutral = np.median(np.vstack(self._neutral_samples), axis=0)
                self._neutral_ready = True
                self._neutral_samples.clear()

        # Freeze gaze cursor whenever blinking so eyelids never jump the pointer
        if not is_blinking:
            self._feat_buf.append(feat.feature_vec.copy())
            win = 5 if config.smoothness >= 0.45 else 3
            recent = list(self._feat_buf)[-win:]
            med_vec = np.median(np.vstack(recent), axis=0)

            nx, ny = self.predict_norm(
                feat,
                sensitivity=config.sensitivity,
                eye_style=config.eye_style,
                feat_vec_override=med_vec,
            )
            raw_x = nx * (self.screen_w - 1)
            raw_y = ny * (self.screen_h - 1)
            fx, fy = self._filter.filter(raw_x, raw_y, dt)
            if use_fixation_lock:
                fx, fy = self._fixation.update(fx, fy)
            self._cursor_x = max(0.0, min(float(self.screen_w - 1), fx))
            self._cursor_y = max(0.0, min(float(self.screen_h - 1), fy))

        hud_state = "DRAG" if self._drag_active else "MOVE"
        hud_progress = 0.0
        toast = ""
        if config.eye_style == EyeTrackingStyle.HEAD_ONLY:
            status_label = "Kepala Stabil (Terkalibrasi)" if self._head_weights is not None else "Kepala Stabil (Auto-Center)"
        else:
            status_label = "Terkalibrasi" if self._weights is not None else "Belum Kalibrasi (mode kepala+iris)"

        if not enable_actions:
            return TrackerOutput(
                detected=True,
                cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
                events=events,
                hud_state=hud_state,
                status_label=status_label,
                is_dragging=self._drag_active,
            )

        # Emit move event (even while blinking we hold steady last coordinate)
        events.append(ActionEvent(kind="move", x=int(self._cursor_x), y=int(self._cursor_y)))

        # ------------------------------------------------------------------
        # 1. Left / Right intentional wink detection (ignore natural double blink)
        # ------------------------------------------------------------------
        if both_blink:
            self._lwink_invalid = True
            self._rwink_invalid = True
        else:
            # Left wink -> Left Click
            if feat.user_left_blink >= config.wink_threshold and feat.user_right_blink <= config.wink_other_max:
                if self._lwink_start is None:
                    self._lwink_start = now
                    self._lwink_invalid = False
            elif self._lwink_start is not None:
                dur = now - self._lwink_start
                if (
                    not self._lwink_invalid
                    and config.wink_min_sec <= dur <= config.wink_max_sec
                    and (now - self._last_wink_click_t) > 0.35
                ):
                    self._last_wink_click_t = now
                    toast = "KLIK KIRI (WINK)"
                    events.append(ActionEvent(kind="left_click", toast=toast))
                self._lwink_start = None
                self._lwink_invalid = False

            # Right wink -> Right Click
            if feat.user_right_blink >= config.wink_threshold and feat.user_left_blink <= config.wink_other_max:
                if self._rwink_start is None:
                    self._rwink_start = now
                    self._rwink_invalid = False
            elif self._rwink_start is not None:
                dur = now - self._rwink_start
                if (
                    not self._rwink_invalid
                    and config.wink_min_sec <= dur <= config.wink_max_sec
                    and (now - self._last_wink_click_t) > 0.35
                ):
                    self._last_wink_click_t = now
                    toast = "KLIK KANAN (WINK)"
                    events.append(ActionEvent(kind="right_click", toast=toast))
                self._rwink_start = None
                self._rwink_invalid = False

        # ------------------------------------------------------------------
        # 2. Jaw open -> Toggle Drag & Drop
        # ------------------------------------------------------------------
        if feat.jaw_open >= config.jaw_drag_threshold:
            if self._jaw_start is None:
                self._jaw_start = now
        elif self._jaw_start is not None:
            dur = now - self._jaw_start
            self._jaw_start = None
            if dur >= config.jaw_min_sec and (now - self._last_jaw_toggle_t) > 0.6:
                self._last_jaw_toggle_t = now
                if not self._drag_active:
                    self._drag_active = True
                    toast = "DRAG ON"
                    events.append(ActionEvent(kind="left_down", toast=toast))
                else:
                    self._drag_active = False
                    toast = "DROP"
                    events.append(ActionEvent(kind="left_up", toast=toast))

        # ------------------------------------------------------------------
        # 3. Brow raise -> Head-pitch vertical scroll
        # ------------------------------------------------------------------
        is_scrolling = feat.brow_up >= config.brow_scroll_threshold
        if is_scrolling:
            hud_state = "SCROLL"
            status_label = "Scroll (angkat alis + angguk)"
            dpitch = feat.head_pitch - float(self._neutral[4])
            pitch_dead = 0.025 if feat.has_3d_pose else 0.015
            pitch_gain = 380.0 if feat.has_3d_pose else 650.0
            if abs(dpitch) > pitch_dead:
                # Looking up (dpitch < 0) -> scroll up (positive wheel)
                self._scroll_accum += (-dpitch) * pitch_gain * config.sensitivity
                step = int(self._scroll_accum)
                if abs(step) >= 24:
                    events.append(ActionEvent(kind="scroll", delta=step))
                    self._scroll_accum -= step
        else:
            self._scroll_accum = 0.0

        # ------------------------------------------------------------------
        # 4. Dwell Click (only when enabled, not dragging, not scrolling, not blinking)
        # ------------------------------------------------------------------
        dwell_active = (
            config.dwell_click_enabled
            and not self._drag_active
            and not is_scrolling
            and not is_blinking
        )
        fired, prog = self._dwell.update(self._cursor_x, self._cursor_y, now, active=dwell_active)
        if dwell_active and prog > 0.08:
            hud_state = "DWELL"
            hud_progress = prog
            status_label = f"Dwell Click {int(prog * 100)}%"
        if fired:
            toast = "DWELL KLIK"
            events.append(ActionEvent(kind="left_click", toast=toast))
            status_label = toast

        if self._drag_active:
            hud_state = "DRAG"
            status_label = "Drag aktif (buka mulut lagi untuk Drop)"

        return TrackerOutput(
            detected=True,
            cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
            events=events,
            hud_state=hud_state,
            hud_progress=hud_progress,
            status_label=status_label,
            toast_text=toast,
            is_dragging=self._drag_active,
        )


def draw_eye_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[Any]],
    features: Optional[EyeFeatures],
    gaze_xy: Optional[tuple[int, int]],
    screen_size: tuple[int, int],
) -> None:
    """Annotate webcam preview with iris dots, eye corners, and gaze mini-bar."""
    h, w = frame_bgr.shape[:2]
    if landmarks is None or len(landmarks) < 474:
        return

    for idx in (33, 133, 362, 263):
        pt = landmarks[idx]
        cv2.circle(frame_bgr, (int(pt.x * w), int(pt.y * h)), 2, (148, 163, 184), -1, cv2.LINE_AA)

    for iris_idx in (468, 473):
        pt = landmarks[iris_idx]
        cv2.circle(frame_bgr, (int(pt.x * w), int(pt.y * h)), 4, (56, 189, 248), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (int(pt.x * w), int(pt.y * h)), 7, (34, 211, 238), 1, cv2.LINE_AA)

    if features is not None:
        pose_tag = "3D" if features.has_3d_pose else "2D"
        txt = (
            f"{pose_tag} L:{features.user_left_blink:.2f} R:{features.user_right_blink:.2f} "
            f"Jaw:{features.jaw_open:.2f} Brow:{features.brow_up:.2f}"
        )
        cv2.putText(frame_bgr, txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1, cv2.LINE_AA)

    # Mini screen gaze radar in top-right corner
    if gaze_xy is not None:
        sw, sh = max(1, screen_size[0]), max(1, screen_size[1])
        mw, mh = 112, 63
        mx, my = w - mw - 12, 12
        cv2.rectangle(frame_bgr, (mx, my), (mx + mw, my + mh), (15, 23, 42), -1)
        cv2.rectangle(frame_bgr, (mx, my), (mx + mw, my + mh), (56, 189, 248), 1)
        gx = mx + int(max(0.0, min(1.0, gaze_xy[0] / sw)) * mw)
        gy = my + int(max(0.0, min(1.0, gaze_xy[1] / sh)) * mh)
        cv2.circle(frame_bgr, (gx, gy), 4, (236, 72, 153), -1, cv2.LINE_AA)


class EyeTracker:
    """Thin wrapper over MediaPipe Tasks FaceLandmarker (VIDEO mode + blendshapes + 3D pose)."""

    def __init__(self, model_path: Path | str) -> None:
        import mediapipe as mp

        self._mp = mp
        self._last_ts_ms = 0

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def detect(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[Optional[list[Any]], dict[str, float], Optional[np.ndarray]]:
        ts = max(self._last_ts_ms + 1, int(timestamp_ms))
        self._last_ts_ms = ts
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.face_landmarks:
            return None, {}, None
        landmarks = result.face_landmarks[0]
        bs_dict: dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                name = getattr(cat, "category_name", "")
                score = float(getattr(cat, "score", 0.0))
                if name:
                    bs_dict[name] = score
        transform_matrix: Optional[np.ndarray] = None
        if result.facial_transformation_matrixes:
            transform_matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        return landmarks, bs_dict, transform_matrix

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
