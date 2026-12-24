"""Transparent click-through 'Jarvis' cursor HUD overlay."""

from __future__ import annotations

import ctypes
import math
import time
import tkinter as tk

from .config import AppConfig, EngineSnapshot

# Win32 window style constants for click-through, non-activating overlay
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

TRANSPARENT_KEY = "#010101"
HUD_SIZE = 124
HUD_HALF = HUD_SIZE // 2

STATE_COLORS = {
    "IDLE": "#64748b",
    "MOVE": "#38bdf8",
    "PRE_PINCH": "#facc15",
    "DRAG": "#f97316",
    "SCROLL": "#a855f7",
    "VOLUME": "#22c55e",
    "PAUSE": "#ef4444",
    "DWELL": "#06b6d4",
    "JUMP": "#ec4899",
}


class HudOverlay:
    """Floating circular status ring rendered over the live cursor position."""

    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._visible = False
        self._click_through_applied = False

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=TRANSPARENT_KEY)
        try:
            self.win.attributes("-transparentcolor", TRANSPARENT_KEY)
        except tk.TclError:
            pass
        self.win.geometry(f"{HUD_SIZE}x{HUD_SIZE}+0+0")

        self.canvas = tk.Canvas(
            self.win,
            width=HUD_SIZE,
            height=HUD_SIZE,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self.win.withdraw()

    def _apply_click_through(self) -> None:
        if self._click_through_applied:
            return
        try:
            self.win.update_idletasks()
            user32 = ctypes.windll.user32
            wid = self.win.winfo_id()
            hwnd = user32.GetParent(wid) or wid
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            new_style = (
                ex_style
                | WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_NOACTIVATE
                | WS_EX_TOOLWINDOW
            )
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            self._click_through_applied = True
        except Exception:
            pass

    def hide(self) -> None:
        if self._visible:
            self.win.withdraw()
            self._visible = False

    def destroy(self) -> None:
        try:
            self.win.destroy()
        except tk.TclError:
            pass

    def update_from_snapshot(self, snap: EngineSnapshot, config: AppConfig) -> None:
        should_show = (
            config.hud_enabled
            and snap.mouse_enabled
            and not snap.calibrating
            and not snap.yield_paused
        )
        if not should_show:
            self.hide()
            return

        if not self._visible:
            self.win.deiconify()
            self.win.attributes("-topmost", True)
            self._apply_click_through()
            self._visible = True

        x = int(snap.cursor_x) - HUD_HALF
        y = int(snap.cursor_y) - HUD_HALF
        self.win.geometry(f"{HUD_SIZE}x{HUD_SIZE}+{x}+{y}")

        c = self.canvas
        c.delete("all")

        cx = HUD_HALF
        cy = HUD_HALF
        color = STATE_COLORS.get(snap.hud_state, "#38bdf8")
        now = time.monotonic()

        # Subtle outer halo + crisp inner state ring
        r_outer = 24
        if snap.hud_state == "DRAG":
            r_outer = 20
        elif snap.hud_state == "PRE_PINCH":
            r_outer = 18
        elif snap.hud_state == "JUMP":
            r_outer = 30

        c.create_oval(
            cx - r_outer,
            cy - r_outer,
            cx + r_outer,
            cy + r_outer,
            outline=color,
            width=2.5,
        )

        # Center precision dot
        c.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, fill=color, outline="")

        # Progress arc for Dwell Click or Pre-Pinch
        if snap.hud_progress > 0.02:
            prog = min(1.0, max(0.0, snap.hud_progress))
            extent = -359.0 * prog
            r_arc = r_outer + 6
            c.create_arc(
                cx - r_arc,
                cy - r_arc,
                cx + r_arc,
                cy + r_arc,
                start=90,
                extent=extent,
                style=tk.ARC,
                outline="#e0f2fe" if snap.hud_state == "DWELL" else "#fde047",
                width=3.5,
            )

        # Click ripple animation
        if now < snap.click_flash_expire:
            remaining = (snap.click_flash_expire - now) / 0.28
            frac = max(0.0, min(1.0, 1.0 - remaining))
            r_pulse = 14 + frac * 34
            pulse_color = "#22d3ee" if snap.click_flash_type == "left" else "#f472b6"
            c.create_oval(
                cx - r_pulse,
                cy - r_pulse,
                cx + r_pulse,
                cy + r_pulse,
                outline=pulse_color,
                width=max(1.0, 3.5 * (1.0 - frac)),
            )

        # Compact state / toast badge beneath the ring
        label = ""
        if now < snap.toast_expire and snap.toast_text:
            label = snap.toast_text
        elif snap.hud_state in ("DRAG", "SCROLL", "VOLUME", "PAUSE", "JUMP"):
            label = snap.hud_state

        if label:
            badge_w = min(116, max(54, int(len(label) * 7.2 + 16)))
            by = cy + r_outer + 15
            c.create_rectangle(
                cx - badge_w // 2,
                by - 9,
                cx + badge_w // 2,
                by + 9,
                fill="#0f172a",
                outline=color,
                width=1,
            )
            c.create_text(
                cx,
                by,
                text=label,
                fill="#f8fafc",
                font=("Segoe UI", 8, "bold"),
            )
