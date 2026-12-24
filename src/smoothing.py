"""Signal smoothing filters, hysteresis, and dwell click detector."""

from __future__ import annotations

import math
from typing import Optional


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


def smoothness_to_params(smoothness: float) -> tuple[float, float]:
    """Map UI smoothness [0.0..1.0] to normalized-space One Euro Filter (min_cutoff, beta) for Hand."""
    s = max(0.0, min(1.0, float(smoothness)))
    min_cutoff = 0.40 + (1.0 - s) * 2.4
    beta = 0.15 + (1.0 - s) * 1.6
    return min_cutoff, beta


def eye_smoothness_to_params(smoothness: float) -> tuple[float, float]:
    """Map UI smoothness [0.0..1.0] to stricter normalized-space params for Eye/Head mode."""
    s = max(0.0, min(1.0, float(smoothness)))
    min_cutoff = 0.15 + (1.0 - s) * 0.85
    beta = 0.02 + (1.0 - s) * 0.42
    return min_cutoff, beta


class OneEuroFilter:
    """One Euro Filter for low-jitter, low-latency real-time tracking."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    def set_params(self, min_cutoff: float, beta: float) -> None:
        self.min_cutoff = max(0.05, float(min_cutoff))
        self.beta = max(0.0, float(beta))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    def filter(self, x: float, dt: float) -> float:
        x = float(x)
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        dt_clamped = max(1e-4, min(0.2, float(dt)))
        dx = (x - self._x_prev) / dt_clamped
        a_d = _smoothing_factor(dt_clamped, self.d_cutoff)
        edx = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(edx)
        a = _smoothing_factor(dt_clamped, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = edx
        return x_hat


class OneEuroFilter2D:
    """2D One Euro Filter operating internally in normalized coordinates (scale_x, scale_y)."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        deadzone_px: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.deadzone_px = max(0.0, float(deadzone_px))
        self._scale_x = max(1e-6, float(scale_x))
        self._scale_y = max(1e-6, float(scale_y))
        self._last_out: Optional[tuple[float, float]] = None

    def set_scale(self, scale_x: float, scale_y: float) -> None:
        self._scale_x = max(1e-6, float(scale_x))
        self._scale_y = max(1e-6, float(scale_y))

    def set_smoothness(self, smoothness: float) -> None:
        min_cutoff, beta = smoothness_to_params(smoothness)
        self._fx.set_params(min_cutoff, beta)
        self._fy.set_params(min_cutoff, beta)
        self._fx.d_cutoff = 1.0
        self._fy.d_cutoff = 1.0

    def set_eye_smoothness(self, smoothness: float) -> None:
        min_cutoff, beta = eye_smoothness_to_params(smoothness)
        self._fx.set_params(min_cutoff, beta)
        self._fy.set_params(min_cutoff, beta)
        self._fx.d_cutoff = 0.8
        self._fy.d_cutoff = 0.8

    def set_params(self, min_cutoff: float, beta: float) -> None:
        self._fx.set_params(min_cutoff, beta)
        self._fy.set_params(min_cutoff, beta)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_out = None

    def filter(self, x: float, y: float, dt: float) -> tuple[float, float]:
        nx = float(x) / self._scale_x
        ny = float(y) / self._scale_y
        fx = self._fx.filter(nx, dt) * self._scale_x
        fy = self._fy.filter(ny, dt) * self._scale_y
        if self._last_out is not None and self.deadzone_px > 0.0:
            if math.hypot(fx - self._last_out[0], fy - self._last_out[1]) < self.deadzone_px:
                return self._last_out
        self._last_out = (fx, fy)
        return fx, fy


class FixationLock:
    """Magnetic deadzone that locks gaze steady on a target and glides smoothly when shifting."""

    def __init__(
        self,
        lock_radius_px: float = 28.0,
        unlock_radius_px: float = 44.0,
        break_frames: int = 2,
        settle_frames: int = 4,
        glide_alpha: float = 0.28,
    ) -> None:
        self.lock_radius_px = max(2.0, float(lock_radius_px))
        self.unlock_radius_px = max(self.lock_radius_px, float(unlock_radius_px))
        self.break_frames = max(1, int(break_frames))
        self.settle_frames = max(1, int(settle_frames))
        self.glide_alpha = max(0.05, min(1.0, float(glide_alpha)))
        self._pos: Optional[tuple[float, float]] = None
        self._locked: bool = True
        self._outside_count: int = 0
        self._settle_count: int = 0

    def set_from_smoothness(self, smoothness: float) -> None:
        s = max(0.0, min(1.0, float(smoothness)))
        self.lock_radius_px = 10.0 + s * 32.0
        self.unlock_radius_px = self.lock_radius_px * 1.55

    def reset(self) -> None:
        self._pos = None
        self._locked = True
        self._outside_count = 0
        self._settle_count = 0

    def update(self, x: float, y: float) -> tuple[float, float]:
        tx = float(x)
        ty = float(y)
        if self._pos is None:
            self._pos = (tx, ty)
            self._locked = True
            self._outside_count = 0
            self._settle_count = 0
            return self._pos

        ox, oy = self._pos
        d = math.hypot(tx - ox, ty - oy)

        if self._locked:
            if d <= self.lock_radius_px:
                self._outside_count = 0
                return ox, oy
            self._outside_count += 1
            if (d > self.unlock_radius_px and self._outside_count >= self.break_frames) or (
                self._outside_count >= (self.break_frames + 2)
            ):
                self._locked = False
                self._outside_count = 0
                self._settle_count = 0
                alpha = min(0.68, self.glide_alpha + d / 550.0)
                self._pos = (ox + (tx - ox) * alpha, oy + (ty - oy) * alpha)
            return self._pos

        alpha = min(0.68, self.glide_alpha + d / 550.0)
        nx = ox + (tx - ox) * alpha
        ny = oy + (ty - oy) * alpha
        self._pos = (nx, ny)
        rem = math.hypot(tx - nx, ty - ny)
        if rem < self.lock_radius_px * 0.65:
            self._settle_count += 1
            if self._settle_count >= self.settle_frames:
                self._locked = True
                self._settle_count = 0
        else:
            self._settle_count = 0
        return self._pos


class HysteresisBool:
    """Boolean Schmitt trigger to prevent chatter near a threshold."""

    def __init__(
        self,
        on_threshold: float,
        off_threshold: float,
        invert: bool = False,
    ) -> None:
        self.on_threshold = float(on_threshold)
        self.off_threshold = float(off_threshold)
        self.invert = bool(invert)
        self.state = False

    def reset(self) -> None:
        self.state = False

    def update(self, value: float) -> bool:
        val = float(value)
        if not self.invert:
            if not self.state and val >= self.on_threshold:
                self.state = True
            elif self.state and val <= self.off_threshold:
                self.state = False
        else:
            if not self.state and val <= self.on_threshold:
                self.state = True
            elif self.state and val >= self.off_threshold:
                self.state = False
        return self.state


class DwellDetector:
    """Detects steady gaze/cursor dwell with rearm hysteresis."""

    def __init__(
        self,
        radius_px: float = 30.0,
        duration_sec: float = 1.0,
        rearm_sec: float = 1.6,
    ) -> None:
        self.radius_px = max(5.0, float(radius_px))
        self.duration_sec = max(0.25, float(duration_sec))
        self.rearm_sec = max(0.4, float(rearm_sec))
        self._anchor: Optional[tuple[float, float]] = None
        self._start_t: float = 0.0
        self._cooldown_until: float = 0.0
        self._fired_at_anchor: bool = False

    def reset(self) -> None:
        self._anchor = None
        self._start_t = 0.0
        self._fired_at_anchor = False

    def update(self, x: float, y: float, now: float, active: bool = True) -> tuple[bool, float]:
        if not active:
            self.reset()
            return False, 0.0

        if self._anchor is None:
            self._anchor = (x, y)
            self._start_t = now
            self._fired_at_anchor = False
            return False, 0.0

        dist = math.hypot(x - self._anchor[0], y - self._anchor[1])
        if dist > self.radius_px:
            self._anchor = (x, y)
            self._start_t = now
            self._fired_at_anchor = False
            return False, 0.0

        if self._fired_at_anchor:
            return False, 0.0

        if now < self._cooldown_until:
            self._start_t = now
            return False, 0.0

        elapsed = max(0.0, now - self._start_t)
        progress = min(1.0, elapsed / self.duration_sec)
        if elapsed >= self.duration_sec:
            self._fired_at_anchor = True
            self._cooldown_until = now + self.rearm_sec
            return True, 1.0
        return False, progress
