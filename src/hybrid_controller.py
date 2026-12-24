"""Hybrid 'Apple Vision Pro' controller: Eye gaze macro-jump + Hand relative micro-aim."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from .config import ActionEvent, AppConfig, HandTrackingStyle, TrackerOutput
from .eye_tracker import EyeGazeProcessor
from .hand_tracker import HandGestureProcessor


class HybridController:
    """Combines gaze Look-to-Jump (macro) with relaxed touchpad hand aiming (micro)."""

    def __init__(
        self,
        eye_processor: EyeGazeProcessor,
        hand_processor: HandGestureProcessor,
        jump_distance_px: float = 170.0,
        gaze_stable_radius_px: float = 65.0,
        gaze_stable_sec: float = 0.14,
        jump_cooldown_sec: float = 0.45,
        glide_frames: int = 4,
    ) -> None:
        self.eye = eye_processor
        self.hand = hand_processor

        self.jump_distance_px = float(jump_distance_px)
        self.gaze_stable_radius_px = float(gaze_stable_radius_px)
        self.gaze_stable_sec = float(gaze_stable_sec)
        self.jump_cooldown_sec = float(jump_cooldown_sec)
        self.glide_frames = max(1, int(glide_frames))

        self._gaze_anchor: Optional[tuple[float, float]] = None
        self._gaze_anchor_t: float = 0.0
        self._last_jump_t: float = -10.0

        self._glide_target: Optional[tuple[float, float]] = None
        self._glide_remaining: int = 0

        self._cursor_x = float(hand_processor.screen_w // 2)
        self._cursor_y = float(hand_processor.screen_h // 2)

    def reset(self, emit_release: bool = True) -> list[ActionEvent]:
        self._gaze_anchor = None
        self._glide_target = None
        self._glide_remaining = 0
        ev = self.hand.reset_gesture_state(emit_release=emit_release)
        ev.extend(self.eye.reset_actions(emit_release=False))
        return ev

    def set_cursor_pos(self, x: float, y: float) -> None:
        self._cursor_x = float(x)
        self._cursor_y = float(y)
        self.hand.set_cursor_pos(x, y)

    def process(
        self,
        face_landmarks: Optional[Sequence[Any]],
        blendshapes: Optional[dict[str, float]],
        hand_landmarks: Optional[Sequence[Any]],
        now: float,
        config: AppConfig,
        transform_matrix: Optional[Any] = None,
    ) -> TrackerOutput:
        # Eye gaze updates target without firing wink/dwell actions directly
        eye_out = self.eye.process(
            face_landmarks,
            blendshapes,
            now,
            config,
            enable_actions=False,
            transform_matrix=transform_matrix,
            use_fixation_lock=False,
        )

        # Hand operates in forced RELATIVE micro-aim mode with softer gain
        hand_out = self.hand.process(
            hand_landmarks,
            now,
            config,
            style_override=HandTrackingStyle.RELATIVE,
            relative_gain_scale=0.65,
        )

        events = list(hand_out.events)
        toast = hand_out.toast_text
        hud_state = hand_out.hud_state
        hud_progress = hand_out.hud_progress
        status_label = hand_out.status_label

        # If no hand visible, gently follow eye gaze so the user stays mobile
        if not hand_out.detected:
            if eye_out.detected and eye_out.cursor_xy is not None:
                gx, gy = eye_out.cursor_xy
                self._cursor_x += (gx - self._cursor_x) * 0.25
                self._cursor_y += (gy - self._cursor_y) * 0.25
                self.hand.set_cursor_pos(self._cursor_x, self._cursor_y)
                events.append(ActionEvent(kind="move", x=int(self._cursor_x), y=int(self._cursor_y)))
                hud_state = "MOVE"
                status_label = "Hybrid: Ikut Mata (angkat tangan untuk micro-aim)"
            else:
                hud_state = "IDLE"
                status_label = "Hybrid: Wajah/tangan tidak terdeteksi"
            return TrackerOutput(
                detected=eye_out.detected,
                cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
                events=events,
                hud_state=hud_state,
                hud_progress=0.0,
                status_label=status_label,
                toast_text=toast,
                is_dragging=hand_out.is_dragging,
            )

        # Update cursor from hand micro-aim first
        if hand_out.cursor_xy is not None:
            self._cursor_x, self._cursor_y = float(hand_out.cursor_xy[0]), float(hand_out.cursor_xy[1])

        # Check gaze stability for Vision Pro "Look-to-Jump" macro reposition
        is_blinking = False
        if self.eye.last_features is not None:
            f = self.eye.last_features
            is_blinking = f.user_left_blink > 0.35 or f.user_right_blink > 0.35

        if eye_out.detected and eye_out.cursor_xy is not None and not is_blinking:
            gx, gy = float(eye_out.cursor_xy[0]), float(eye_out.cursor_xy[1])
            if self._gaze_anchor is None:
                self._gaze_anchor = (gx, gy)
                self._gaze_anchor_t = now
            else:
                drift = math.hypot(gx - self._gaze_anchor[0], gy - self._gaze_anchor[1])
                if drift > self.gaze_stable_radius_px:
                    self._gaze_anchor = (gx, gy)
                    self._gaze_anchor_t = now

            stable_for = now - self._gaze_anchor_t
            dist_from_cursor = math.hypot(gx - self._cursor_x, gy - self._cursor_y)
            if (
                stable_for >= self.gaze_stable_sec
                and dist_from_cursor > self.jump_distance_px
                and not hand_out.is_dragging
                and hand_out.hand_speed < 0.25
                and (now - self._last_jump_t) >= self.jump_cooldown_sec
            ):
                self._glide_target = (gx, gy)
                self._glide_remaining = self.glide_frames
                self._last_jump_t = now
                toast = "VISION JUMP"
                hud_state = "JUMP"
                status_label = "Hybrid: Look-to-Jump!"

        # Apply smooth multi-frame glide if a jump is active
        if self._glide_remaining > 0 and self._glide_target is not None:
            tx, ty = self._glide_target
            alpha = 1.0 / float(self._glide_remaining)
            self._cursor_x += (tx - self._cursor_x) * alpha
            self._cursor_y += (ty - self._cursor_y) * alpha
            self._glide_remaining -= 1
            if self._glide_remaining <= 0:
                self._glide_target = None
            self.hand.set_cursor_pos(self._cursor_x, self._cursor_y)
            # Replace move events with the glide step
            events = [e for e in events if e.kind != "move"]
            events.append(ActionEvent(kind="move", x=int(self._cursor_x), y=int(self._cursor_y)))
            hud_state = "JUMP"

        return TrackerOutput(
            detected=True,
            cursor_xy=(int(self._cursor_x), int(self._cursor_y)),
            events=events,
            hud_state=hud_state,
            hud_progress=hud_progress,
            status_label=status_label,
            toast_text=toast,
            is_dragging=hand_out.is_dragging,
            hand_speed=hand_out.hand_speed,
        )
