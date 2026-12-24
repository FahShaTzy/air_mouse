"""Fullscreen 5-point eye-gaze calibration overlay."""

from __future__ import annotations

import time
import tkinter as tk
from typing import Callable, Optional

import numpy as np

CALIBRATION_TARGETS = [
    (0.50, 0.50, "Tengah"),
    (0.12, 0.14, "Kiri Atas"),
    (0.88, 0.14, "Kanan Atas"),
    (0.12, 0.86, "Kiri Bawah"),
    (0.88, 0.86, "Kanan Bawah"),
]

SETTLE_SEC = 0.75
COLLECT_SEC = 1.05
MIN_SAMPLES_PER_POINT = 6


class EyeCalibrationWindow:
    """Guides the user through 5 screen targets and fits ridge gaze regression."""

    def __init__(
        self,
        root: tk.Tk,
        engine,
        screen_w: int,
        screen_h: int,
        on_complete: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self._root = root
        self._engine = engine
        self._screen_w = int(screen_w)
        self._screen_h = int(screen_h)
        self._on_complete = on_complete

        self._target_idx = 0
        self._phase = "settle"  # "settle" | "collect"
        self._phase_start = time.monotonic()
        self._closed = False

        self._all_features: list[np.ndarray] = []
        self._all_targets: list[tuple[float, float]] = []
        self._current_samples: list[np.ndarray] = []

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.geometry(f"{screen_w}x{screen_h}+0+0")
        self.win.configure(bg="#090d16")
        try:
            self.win.attributes("-alpha", 0.90)
        except tk.TclError:
            pass
        self.win.focus_force()

        self.canvas = tk.Canvas(
            self.win,
            width=screen_w,
            height=screen_h,
            bg="#090d16",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.win.bind("<Escape>", lambda _e: self._finish(False, "Kalibrasi dibatalkan"))

        self._engine.begin_calibration()
        self._tick()

    def _tick(self) -> None:
        if self._closed:
            return

        now = time.monotonic()
        elapsed = now - self._phase_start
        tx_n, ty_n, label = CALIBRATION_TARGETS[self._target_idx]
        tx = int(tx_n * self._screen_w)
        ty = int(ty_n * self._screen_h)

        # Drain latest non-blinking eye feature from engine
        samples = self._engine.drain_calibration_samples()
        if self._phase == "collect":
            self._current_samples.extend(samples)

        c = self.canvas
        c.delete("all")

        # Title header
        c.create_text(
            self._screen_w // 2,
            46,
            text=f"KALIBRASI MATA ({self._target_idx + 1}/{len(CALIBRATION_TARGETS)}) — Lihat titik {label}",
            fill="#f8fafc",
            font=("Segoe UI", 18, "bold"),
        )
        c.create_text(
            self._screen_w // 2,
            80,
            text="Arahkan pandangan & sedikit kepala ke lingkaran biru. Jangan berkedip saat merekam. (ESC untuk batal)",
            fill="#94a3b8",
            font=("Segoe UI", 11),
        )

        # Draw faint markers for upcoming/done targets
        for i, (ox_n, oy_n, _ol) in enumerate(CALIBRATION_TARGETS):
            ox = int(ox_n * self._screen_w)
            oy = int(oy_n * self._screen_h)
            if i < self._target_idx:
                c.create_oval(ox - 10, oy - 10, ox + 10, oy + 10, fill="#22c55e", outline="")
            elif i > self._target_idx:
                c.create_oval(ox - 8, oy - 8, ox + 8, oy + 8, outline="#334155", width=2)

        # Animated active target
        if self._phase == "settle":
            frac = min(1.0, elapsed / SETTLE_SEC)
            r_ring = 48 - frac * 22
            c.create_oval(
                tx - r_ring,
                ty - r_ring,
                tx + r_ring,
                ty + r_ring,
                outline="#38bdf8",
                width=3,
            )
            c.create_oval(tx - 10, ty - 10, tx + 10, ty + 10, fill="#38bdf8", outline="")
            if elapsed >= SETTLE_SEC:
                self._phase = "collect"
                self._phase_start = now
                self._current_samples.clear()
        else:
            frac = min(1.0, elapsed / COLLECT_SEC)
            r_arc = 34
            c.create_oval(
                tx - r_arc,
                ty - r_arc,
                tx + r_arc,
                ty + r_arc,
                outline="#1e293b",
                width=5,
            )
            c.create_arc(
                tx - r_arc,
                ty - r_arc,
                tx + r_arc,
                ty + r_arc,
                start=90,
                extent=-359.0 * frac,
                style=tk.ARC,
                outline="#22d3ee",
                width=5,
            )
            c.create_oval(tx - 9, ty - 9, tx + 9, ty + 9, fill="#facc15", outline="")
            c.create_text(
                tx,
                ty + 54,
                text=f"Merekam... ({len(self._current_samples)} sampel)",
                fill="#e2e8f0",
                font=("Segoe UI", 10, "bold"),
            )

            if elapsed >= COLLECT_SEC:
                if len(self._current_samples) >= MIN_SAMPLES_PER_POINT:
                    arr = np.vstack(self._current_samples)
                    # Reject extreme outliers using median distance
                    med = np.median(arr, axis=0)
                    dists = np.linalg.norm(arr - med, axis=1)
                    cutoff = max(np.percentile(dists, 75) * 1.6, 1e-4)
                    inliers = arr[dists <= cutoff]
                    if len(inliers) == 0:
                        inliers = arr
                    for row in inliers:
                        self._all_features.append(row)
                        self._all_targets.append((tx_n, ty_n))
                    self._target_idx += 1
                    if self._target_idx >= len(CALIBRATION_TARGETS):
                        ok, msg = self._engine.finish_calibration(
                            self._all_features,
                            self._all_targets,
                        )
                        self._finish(ok, msg)
                        return
                    self._phase = "settle"
                    self._phase_start = now
                    self._current_samples.clear()
                elif elapsed >= COLLECT_SEC + 2.5:
                    self._finish(
                        False,
                        "Wajah/mata kurang terdeteksi. Pastikan pencahayaan cukup lalu coba lagi.",
                    )
                    return

        self._root.after(25, self._tick)

    def _finish(self, success: bool, message: str) -> None:
        if self._closed:
            return
        self._closed = True
        self._engine.end_calibration()
        try:
            self.win.destroy()
        except tk.TclError:
            pass
        if self._on_complete is not None:
            self._on_complete(success, message)
