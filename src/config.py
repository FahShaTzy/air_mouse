"""Configuration and shared state types for Air Mouse Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class ControlMode(Enum):
    HAND = "hand"
    EYE = "eye"
    HYBRID = "hybrid"


class HandTrackingStyle(Enum):
    ABSOLUTE = "absolute"
    RELATIVE = "relative"


class EyeTrackingStyle(Enum):
    EYE_AND_HEAD = "eye_and_head"
    HEAD_ONLY = "head_only"


@dataclass
class AppConfig:
    mode: ControlMode = ControlMode.HAND
    hand_style: HandTrackingStyle = HandTrackingStyle.ABSOLUTE
    eye_style: EyeTrackingStyle = EyeTrackingStyle.EYE_AND_HEAD
    mouse_enabled: bool = False  # Starts paused for safety; toggle with button or F8
    air_shortcuts_enabled: bool = True
    dwell_click_enabled: bool = True
    hud_enabled: bool = True

    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480

    sensitivity: float = 1.0
    smoothness: float = 0.55

    # Active Region of Interest (ROI) margins for Hand ABSOLUTE mode (normalized 0..1)
    roi_margin_x: float = 0.16
    roi_margin_top: float = 0.12
    roi_margin_bottom: float = 0.24

    # Pinch thresholds normalized against palm size
    pinch_press_ratio: float = 0.28
    pinch_release_ratio: float = 0.36
    pinch_freeze_ratio: float = 0.44

    drag_hold_sec: float = 0.26
    drag_early_hold_sec: float = 0.14
    drag_early_move_norm: float = 0.035
    double_click_window_sec: float = 0.42

    # Dwell click (Eye mode)
    dwell_time_sec: float = 1.0
    dwell_radius_px: float = 30.0

    # Eye / Face action thresholds
    wink_threshold: float = 0.48
    wink_other_max: float = 0.28
    wink_min_sec: float = 0.14
    wink_max_sec: float = 0.60
    jaw_drag_threshold: float = 0.42
    jaw_min_sec: float = 0.18
    brow_scroll_threshold: float = 0.38

    # Safety: pause camera mouse if physical mouse moves unexpectedly
    yield_real_mouse_px: float = 45.0
    yield_pause_sec: float = 1.4


@dataclass
class ActionEvent:
    kind: str  # "move", "left_down", "left_up", "left_click", "right_click", "scroll",
               # "volume_up", "volume_down", "media_play_pause", "nav_back", "nav_forward"
    x: Optional[int] = None
    y: Optional[int] = None
    delta: int = 0
    toast: str = ""


@dataclass
class TrackerOutput:
    detected: bool = False
    cursor_xy: Optional[tuple[int, int]] = None
    events: list[ActionEvent] = field(default_factory=list)
    hud_state: str = "IDLE"  # IDLE, MOVE, PRE_PINCH, DRAG, SCROLL, VOLUME, PAUSE, DWELL, JUMP
    hud_progress: float = 0.0
    status_label: str = "Siap"
    toast_text: str = ""
    is_dragging: bool = False
    hand_speed: float = 0.0


@dataclass
class EngineSnapshot:
    preview_bgr: Optional[np.ndarray] = None
    fps: float = 0.0
    mode: ControlMode = ControlMode.HAND
    hand_style: HandTrackingStyle = HandTrackingStyle.ABSOLUTE
    eye_style: EyeTrackingStyle = EyeTrackingStyle.EYE_AND_HEAD
    mouse_enabled: bool = False
    yield_paused: bool = False
    calibrating: bool = False
    hand_detected: bool = False
    face_detected: bool = False
    calibrated: bool = False
    cursor_x: int = 0
    cursor_y: int = 0
    hud_state: str = "IDLE"
    hud_progress: float = 0.0
    status_label: str = "Pause (Tekan F8)"
    toast_text: str = ""
    toast_expire: float = 0.0
    click_flash_type: str = ""
    click_flash_expire: float = 0.0
    camera_error: str = ""
    frames_processed: int = 0
