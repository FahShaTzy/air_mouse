"""Dedicated zero-lag camera grabber and real-time Air Mouse processing engine."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Optional

import cv2
import numpy as np

from .config import (
    ActionEvent,
    AppConfig,
    ControlMode,
    EngineSnapshot,
    EyeTrackingStyle,
    HandTrackingStyle,
)
from .eye_tracker import (
    EyeGazeProcessor,
    EyeTracker,
    draw_eye_overlay,
    fit_calibration,
    fit_head_calibration,
)
from .hand_tracker import HandGestureProcessor, HandTracker, draw_hand_overlay
from .hybrid_controller import HybridController
from .win_input import HotkeyPoller, WinMouseController


class CameraEngine:
    """Runs camera capture and MediaPipe inference off the UI thread."""

    def __init__(
        self,
        config: AppConfig,
        hand_model_path: Path | str,
        face_model_path: Path | str,
        calibration_path: Path | str,
        screen_w: int,
        screen_h: int,
    ) -> None:
        self.config = config
        self._hand_model_path = Path(hand_model_path)
        self._face_model_path = Path(face_model_path)
        self._calibration_path = Path(calibration_path)
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)

        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._calib_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_seq = 0
        self._processed_frame_seq = 0

        self._snapshot = EngineSnapshot(
            mode=config.mode,
            hand_style=config.hand_style,
            mouse_enabled=config.mouse_enabled,
        )
        self._calib_samples: list[np.ndarray] = []
        self._calibrating = False

        self._mouse = WinMouseController()
        self._hotkeys = HotkeyPoller()

        self._hand_proc = HandGestureProcessor(screen_w, screen_h)
        self._eye_proc = EyeGazeProcessor(screen_w, screen_h, calibration_path=self._calibration_path)
        self._hybrid = HybridController(self._eye_proc, self._hand_proc)

        self._hand_tracker: Optional[HandTracker] = None
        self._eye_tracker: Optional[EyeTracker] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_error = ""

        self._toast_text = ""
        self._toast_expire = 0.0
        self._flash_type = ""
        self._flash_expire = 0.0

    def start(self) -> None:
        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="AirMouseCam", daemon=True)
        self._worker_thread = threading.Thread(target=self._process_loop, name="AirMouseProc", daemon=True)
        self._capture_thread.start()
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
        self._mouse.release_all()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._hand_tracker is not None:
            self._hand_tracker.close()
            self._hand_tracker = None
        if self._eye_tracker is not None:
            self._eye_tracker.close()
            self._eye_tracker = None

    # ------------------------------------------------------------------
    # Thread-safe control methods called from UI
    # ------------------------------------------------------------------
    def set_mouse_enabled(self, enabled: bool) -> None:
        with self._lock:
            changed = self.config.mouse_enabled != enabled
            self.config.mouse_enabled = bool(enabled)
        if changed:
            if not enabled:
                self._mouse.release_all()
                self._hand_proc.reset_gesture_state(emit_release=False)
                self._eye_proc.reset_actions(emit_release=False)
                self._set_toast("MOUSE PAUSE", 1.1)
            else:
                cx, cy = self._mouse.get_cursor_pos()
                self._mouse.reset_tracking_anchor()
                self._hand_proc.set_cursor_pos(cx, cy)
                self._hybrid.set_cursor_pos(cx, cy)
                self._set_toast("MOUSE AKTIF", 1.1)

    def set_mode(self, mode: ControlMode) -> None:
        with self._lock:
            if self.config.mode == mode:
                return
            self.config.mode = mode
        self._mouse.release_all()
        self._hand_proc.reset_gesture_state(emit_release=False)
        self._eye_proc.reset_actions(emit_release=False)
        self._hybrid.reset(emit_release=False)
        cx, cy = self._mouse.get_cursor_pos()
        self._hand_proc.set_cursor_pos(cx, cy)
        self._hybrid.set_cursor_pos(cx, cy)
        labels = {
            ControlMode.HAND: "MODE TANGAN",
            ControlMode.EYE: "MODE MATA",
            ControlMode.HYBRID: "MODE HYBRID",
        }
        self._set_toast(labels[mode], 1.2)

    def cycle_mode(self) -> None:
        order = [ControlMode.HAND, ControlMode.EYE, ControlMode.HYBRID]
        with self._lock:
            cur = self.config.mode
        idx = (order.index(cur) + 1) % len(order)
        self.set_mode(order[idx])

    def set_hand_style(self, style: HandTrackingStyle) -> None:
        with self._lock:
            self.config.hand_style = style
        cx, cy = self._mouse.get_cursor_pos()
        self._hand_proc.set_cursor_pos(cx, cy)

    def set_eye_style(self, style: EyeTrackingStyle) -> None:
        with self._lock:
            self.config.eye_style = style
        self._eye_proc.reset_tracking_state()
        label = "KEPALA STABIL" if style == EyeTrackingStyle.HEAD_ONLY else "MATA + KEPALA"
        self._set_toast(label, 1.1)

    def update_tuning(
        self,
        sensitivity: float,
        smoothness: float,
        dwell_time_sec: float,
    ) -> None:
        with self._lock:
            self.config.sensitivity = float(sensitivity)
            self.config.smoothness = float(smoothness)
            self.config.dwell_time_sec = float(dwell_time_sec)

    def update_flags(
        self,
        air_shortcuts_enabled: bool,
        dwell_click_enabled: bool,
        hud_enabled: bool,
    ) -> None:
        with self._lock:
            self.config.air_shortcuts_enabled = bool(air_shortcuts_enabled)
            self.config.dwell_click_enabled = bool(dwell_click_enabled)
            self.config.hud_enabled = bool(hud_enabled)

    def reset_eye_neutral(self) -> bool:
        return self._eye_proc.reset_neutral()

    def begin_calibration(self) -> None:
        self._mouse.release_all()
        with self._calib_lock:
            self._calibrating = True
            self._calib_samples.clear()

    def end_calibration(self) -> None:
        with self._calib_lock:
            self._calibrating = False
            self._calib_samples.clear()

    def drain_calibration_samples(self) -> list[np.ndarray]:
        with self._calib_lock:
            out = list(self._calib_samples)
            self._calib_samples.clear()
            return out

    def finish_calibration(
        self,
        feature_rows: list[np.ndarray],
        targets: list[tuple[float, float]],
    ) -> tuple[bool, str]:
        try:
            weights = fit_calibration(feature_rows, targets, ridge=0.08)
            head_weights = fit_head_calibration(feature_rows, targets, ridge=0.05)
            self._eye_proc.set_calibration(weights, head_weights=head_weights, save=True)
            self._set_toast("KALIBRASI OK", 1.8)
            return True, f"Kalibrasi v2 berhasil ({len(feature_rows)} sampel) dan disimpan."
        except Exception as exc:
            return False, f"Kalibrasi gagal: {exc}"

    def get_snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._snapshot

    def _set_toast(self, text: str, duration: float = 1.0) -> None:
        if not text:
            return
        self._toast_text = text
        self._toast_expire = time.monotonic() + duration

    # ------------------------------------------------------------------
    # Camera capture thread
    # ------------------------------------------------------------------
    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        idx = self.config.camera_index
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            if cap is not None:
                cap.release()
        return None

    def _capture_loop(self) -> None:
        cap = self._open_camera()
        if cap is None:
            self._camera_error = (
                "Kamera tidak dapat dibuka. Pastikan webcam tidak dipakai aplikasi lain."
            )
            with self._lock:
                self._snapshot = EngineSnapshot(
                    mode=self.config.mode,
                    hand_style=self.config.hand_style,
                    camera_error=self._camera_error,
                    status_label="Error kamera",
                )
            return

        self._cap = cap
        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_frame_seq += 1

    # ------------------------------------------------------------------
    # Inference & action dispatch thread
    # ------------------------------------------------------------------
    def _ensure_hand_tracker(self) -> HandTracker:
        if self._hand_tracker is None:
            self._hand_tracker = HandTracker(self._hand_model_path)
        return self._hand_tracker

    def _ensure_eye_tracker(self) -> EyeTracker:
        if self._eye_tracker is None:
            self._eye_tracker = EyeTracker(self._face_model_path)
        return self._eye_tracker

    def _dispatch_events(self, events: list[ActionEvent], now: float) -> None:
        for ev in events:
            if ev.toast:
                self._set_toast(ev.toast, 0.9)
            if ev.kind == "move" and ev.x is not None and ev.y is not None:
                self._mouse.move_abs(ev.x, ev.y)
            elif ev.kind == "left_down":
                self._mouse.left_down()
            elif ev.kind == "left_up":
                self._mouse.left_up()
            elif ev.kind == "left_click":
                self._mouse.left_click()
                self._flash_type = "left"
                self._flash_expire = now + 0.28
            elif ev.kind == "right_click":
                self._mouse.right_click()
                self._flash_type = "right"
                self._flash_expire = now + 0.28
            elif ev.kind == "scroll":
                self._mouse.scroll(ev.delta)
            elif ev.kind == "volume_up":
                self._mouse.volume_up()
            elif ev.kind == "volume_down":
                self._mouse.volume_down()
            elif ev.kind == "media_play_pause":
                self._mouse.media_play_pause()
            elif ev.kind == "nav_back":
                self._mouse.nav_back()
            elif ev.kind == "nav_forward":
                self._mouse.nav_forward()

    def _process_loop(self) -> None:
        fps_ema = 0.0
        prev_loop_t = time.monotonic()
        frames_processed = 0

        while not self._stop_event.is_set():
            now = time.monotonic()

            # Poll global hotkeys even when idle
            for hk in self._hotkeys.poll(now):
                if hk == "toggle_mouse":
                    self.set_mouse_enabled(not self.config.mouse_enabled)
                elif hk == "cycle_mode":
                    self.cycle_mode()
                elif hk == "emergency_stop":
                    self.set_mouse_enabled(False)
                    self._set_toast("EMERGENCY STOP", 1.8)

            # Fetch newest camera frame
            with self._frame_lock:
                if self._latest_frame is None or self._latest_frame_seq == self._processed_frame_seq:
                    frame = None
                else:
                    frame = self._latest_frame.copy()
                    self._processed_frame_seq = self._latest_frame_seq

            if frame is None:
                time.sleep(0.005)
                continue

            dt = max(1e-4, now - prev_loop_t)
            prev_loop_t = now
            inst_fps = min(120.0, 1.0 / dt)
            fps_ema = inst_fps if fps_ema <= 0.1 else (0.85 * fps_ema + 0.15 * inst_fps)
            frames_processed += 1

            # Mirror frame so gestures match user's visual perspective
            flipped = cv2.flip(frame, 1)
            rgb = np.ascontiguousarray(cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB))
            ts_ms = int(time.perf_counter() * 1000.0)

            with self._lock:
                cfg_mode = self.config.mode
                mouse_enabled = self.config.mouse_enabled

            with self._calib_lock:
                is_calibrating = self._calibrating

            hand_lm = None
            face_lm = None
            bs: dict[str, float] = {}
            out_hud_state = "IDLE"
            out_hud_progress = 0.0
            out_status = "Pause — Tekan F8 untuk mulai"
            events: list[ActionEvent] = []
            cursor_x, cursor_y = self._mouse.get_cursor_pos()

            try:
                if is_calibrating:
                    eye_tr = self._ensure_eye_tracker()
                    face_lm, bs, face_mat = eye_tr.detect(rgb, ts_ms)
                    eye_out = self._eye_proc.process(
                        face_lm,
                        bs,
                        now,
                        self.config,
                        enable_actions=False,
                        transform_matrix=face_mat,
                        use_fixation_lock=False,
                    )
                    if eye_out.detected and self._eye_proc.last_features is not None:
                        f = self._eye_proc.last_features
                        if f.user_left_blink < 0.30 and f.user_right_blink < 0.30:
                            with self._calib_lock:
                                self._calib_samples.append(f.feature_vec.copy())
                    draw_eye_overlay(
                        flipped,
                        face_lm,
                        self._eye_proc.last_features,
                        eye_out.cursor_xy,
                        (self.screen_w, self.screen_h),
                    )
                    out_status = "Sedang kalibrasi mata 5-titik..."
                elif cfg_mode == ControlMode.HAND:
                    hand_tr = self._ensure_hand_tracker()
                    hand_lm = hand_tr.detect(rgb, ts_ms)
                    out = self._hand_proc.process(hand_lm, now, self.config)
                    draw_hand_overlay(flipped, hand_lm, out, self.config, draw_roi=True)
                    events = out.events
                    out_hud_state = out.hud_state
                    out_hud_progress = out.hud_progress
                    out_status = out.status_label
                    if out.cursor_xy is not None:
                        cursor_x, cursor_y = out.cursor_xy
                    if out.toast_text:
                        self._set_toast(out.toast_text, 0.9)
                elif cfg_mode == ControlMode.EYE:
                    eye_tr = self._ensure_eye_tracker()
                    face_lm, bs, face_mat = eye_tr.detect(rgb, ts_ms)
                    out = self._eye_proc.process(
                        face_lm,
                        bs,
                        now,
                        self.config,
                        enable_actions=True,
                        transform_matrix=face_mat,
                        use_fixation_lock=True,
                    )
                    draw_eye_overlay(
                        flipped,
                        face_lm,
                        self._eye_proc.last_features,
                        out.cursor_xy,
                        (self.screen_w, self.screen_h),
                    )
                    events = out.events
                    out_hud_state = out.hud_state
                    out_hud_progress = out.hud_progress
                    out_status = out.status_label
                    if out.cursor_xy is not None:
                        cursor_x, cursor_y = out.cursor_xy
                    if out.toast_text:
                        self._set_toast(out.toast_text, 0.9)
                else:  # HYBRID
                    eye_tr = self._ensure_eye_tracker()
                    hand_tr = self._ensure_hand_tracker()
                    face_lm, bs, face_mat = eye_tr.detect(rgb, ts_ms)
                    hand_lm = hand_tr.detect(rgb, ts_ms)
                    out = self._hybrid.process(
                        face_lm,
                        bs,
                        hand_lm,
                        now,
                        self.config,
                        transform_matrix=face_mat,
                    )
                    draw_eye_overlay(
                        flipped,
                        face_lm,
                        self._eye_proc.last_features,
                        (
                            int(self._eye_proc._cursor_x),
                            int(self._eye_proc._cursor_y),
                        )
                        if face_lm is not None
                        else None,
                        (self.screen_w, self.screen_h),
                    )
                    draw_hand_overlay(flipped, hand_lm, out, self.config, draw_roi=False)
                    events = out.events
                    out_hud_state = out.hud_state
                    out_hud_progress = out.hud_progress
                    out_status = out.status_label
                    if out.cursor_xy is not None:
                        cursor_x, cursor_y = out.cursor_xy
                    if out.toast_text:
                        self._set_toast(out.toast_text, 0.9)
            except Exception as exc:
                out_status = f"Error deteksi: {exc}"

            # Safety yield check when camera mouse is active
            yield_paused = False
            if mouse_enabled and not is_calibrating:
                yield_paused = self._mouse.check_real_mouse_override(
                    now,
                    threshold_px=self.config.yield_real_mouse_px,
                    pause_sec=self.config.yield_pause_sec,
                )
                if yield_paused:
                    out_status = "Auto-Pause: Mouse fisik digerakkan"
                    out_hud_state = "PAUSE"
                    # Re-sync relative trackers to real cursor position
                    rx, ry = self._mouse.get_cursor_pos()
                    self._hand_proc.set_cursor_pos(rx, ry)
                    self._hybrid.set_cursor_pos(rx, ry)
                else:
                    self._dispatch_events(events, now)
            else:
                if self._mouse.left_is_down:
                    self._mouse.release_all()
                if not is_calibrating:
                    out_status = f"Pause (F8) — {out_status}"

            # Draw subtle top-left preview banner
            banner = "AKTIF" if (mouse_enabled and not yield_paused and not is_calibrating) else "PAUSE"
            b_color = (34, 197, 94) if banner == "AKTIF" else (245, 158, 11)
            cv2.rectangle(flipped, (10, 10), (112, 34), (15, 23, 42), -1)
            cv2.putText(
                flipped,
                f"{banner} {cfg_mode.name}",
                (16, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                b_color,
                1,
                cv2.LINE_AA,
            )

            with self._lock:
                self._snapshot = EngineSnapshot(
                    preview_bgr=flipped,
                    fps=fps_ema,
                    mode=self.config.mode,
                    hand_style=self.config.hand_style,
                    eye_style=self.config.eye_style,
                    mouse_enabled=self.config.mouse_enabled,
                    yield_paused=yield_paused,
                    calibrating=is_calibrating,
                    hand_detected=hand_lm is not None,
                    face_detected=face_lm is not None,
                    calibrated=self._eye_proc.is_calibrated,
                    cursor_x=int(cursor_x),
                    cursor_y=int(cursor_y),
                    hud_state=out_hud_state,
                    hud_progress=out_hud_progress,
                    status_label=out_status,
                    toast_text=self._toast_text,
                    toast_expire=self._toast_expire,
                    click_flash_type=self._flash_type,
                    click_flash_expire=self._flash_expire,
                    camera_error=self._camera_error,
                    frames_processed=frames_processed,
                )
