"""Modern dark-theme Tkinter Control Center for Air Mouse Studio."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk
from typing import Optional

import cv2
from PIL import Image, ImageTk

from .calibration_ui import EyeCalibrationWindow
from .config import (
    AppConfig,
    ControlMode,
    EngineSnapshot,
    EyeTrackingStyle,
    HandTrackingStyle,
)
from .hud_overlay import HudOverlay

BG_DARK = "#0b1120"
BG_PANEL = "#131c31"
BG_CARD = "#1b2640"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT = "#38bdf8"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"

MODE_GUIDES = {
    ControlMode.HAND: (
        "✋ Mode Tangan (Anti-Drift)\n"
        "• Gerak kursor: Telapak / jari terbuka\n"
        "• Klik kiri: Pinch Jempol + Telunjuk\n"
        "• Double klik: Pinch cepat 2×\n"
        "• Drag & Drop: Pinch lalu tahan\n"
        "• Klik kanan: Pinch Jempol + Tengah\n"
        "• Scroll: Pose Peace (✌️) naik/turun\n"
        "• Pause/Clutch: Kepalkan tangan\n"
        "• Air Shortcut: 🤙 Volume | 🤘 Play/Pause\n"
        "  3 jari swipe kiri/kanan = Back/Forward"
    ),
    ControlMode.EYE: (
        "👁️ Mode Mata / Kepala (Hands-Free)\n"
        "• Mata + Kepala: Iris + rotasi kepala 3D\n"
        "  (Kalibrasi 5-Titik dulu!)\n"
        "• Kepala Stabil: Ultra-halus tanpa iris\n"
        "• Fixation Lock: Kunci diam saat fokus\n"
        "• Klik kiri: Dwell atau Left Wink\n"
        "• Klik kanan: Right Wink\n"
        "• Drag & Drop: Buka mulut (toggle)\n"
        "• Scroll: Angkat alis + angguk/tengadah"
    ),
    ControlMode.HYBRID: (
        "✨ Mode Hybrid (Ala Vision Pro)\n"
        "• Macro Jump: Lihat area baru lalu diam\n"
        "  sejenak → kursor 'melompat' ke sana\n"
        "• Micro Aim: Geser tangan santai\n"
        "  (mode touchpad halus otomatis)\n"
        "• Klik / Drag / Scroll: Sama seperti\n"
        "  mode tangan (pinch & gestur 2 jari)\n"
        "• Fallback: Jika tangan tidak terlihat,\n"
        "  kursor ikut pandangan mata perlahan"
    ),
}


class AirMouseApp:
    """Main Tkinter desktop interface connecting preview, controls, and HUD overlay."""

    def __init__(
        self,
        root: tk.Tk,
        engine,
        config: AppConfig,
        screen_w: int,
        screen_h: int,
        smoke_test: bool = False,
    ) -> None:
        self._root = root
        self._engine = engine
        self._config = config
        self._screen_w = int(screen_w)
        self._screen_h = int(screen_h)
        self._smoke_test = smoke_test
        self._closed = False
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._calib_win: Optional[EyeCalibrationWindow] = None
        self._smoke_start = time.monotonic()
        self.smoke_exit_code = 0

        self._root.title("Air Mouse Studio — Kontrol Mouse Kamera")
        self._root.configure(bg=BG_DARK)
        self._root.geometry("1040x680")
        self._root.minsize(920, 620)

        self._hud = HudOverlay(root)
        self._build_styles()
        self._build_layout()
        self._sync_controls_from_config()

        self._root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll()

    def _build_styles(self) -> None:
        style = ttk.Style(self._root)
        style.theme_use("clam")
        style.configure("TFrame", background=BG_DARK)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_PANEL, foreground=FG_TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG_PANEL, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure(
            "Horizontal.TScale",
            background=BG_CARD,
            troughcolor="#0f172a",
        )
        style.configure(
            "Dark.TCheckbutton",
            background=BG_CARD,
            foreground=FG_TEXT,
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", BG_CARD)],
            foreground=[("active", FG_TEXT)],
        )

    def _build_layout(self) -> None:
        # Header bar
        header = tk.Frame(self._root, bg=BG_PANEL, height=64, padx=18, pady=10)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg=BG_PANEL)
        title_box.pack(side=tk.LEFT)
        tk.Label(
            title_box,
            text="AIR MOUSE STUDIO",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Kontrol Mouse dengan Tangan, Mata, atau Hybrid • F8 Aktif/Pause • F9 Ganti Mode • Ctrl+Shift+Q Stop",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w")

        right_header = tk.Frame(header, bg=BG_PANEL)
        right_header.pack(side=tk.RIGHT)

        self._fps_label = tk.Label(
            right_header,
            text="0 FPS",
            bg=BG_CARD,
            fg=ACCENT,
            font=("Consolas", 10, "bold"),
            padx=10,
            pady=5,
        )
        self._fps_label.pack(side=tk.LEFT, padx=(0, 10))

        self._toggle_btn = tk.Button(
            right_header,
            text="▶  AKTIFKAN MOUSE (F8)",
            command=self._on_toggle_mouse,
            bg=ACCENT_GREEN,
            fg="#052e16",
            activebackground="#4ade80",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=7,
            cursor="hand2",
        )
        self._toggle_btn.pack(side=tk.LEFT)

        # Main split area
        body = tk.Frame(self._root, bg=BG_DARK, padx=14, pady=14)
        body.pack(fill=tk.BOTH, expand=True)

        # Left column: Live webcam preview + status strip
        left = tk.Frame(body, bg=BG_PANEL, padx=10, pady=10)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self._preview_label = tk.Label(
            left,
            bg="#020617",
            fg=FG_MUTED,
            text="Membuka kamera...",
            font=("Segoe UI", 11),
        )
        self._preview_label.pack(fill=tk.BOTH, expand=True)

        status_bar = tk.Frame(left, bg=BG_CARD, padx=12, pady=8)
        status_bar.pack(fill=tk.X, pady=(10, 0))

        self._status_dot = tk.Label(
            status_bar, text="●", bg=BG_CARD, fg=ACCENT_AMBER, font=("Segoe UI", 11)
        )
        self._status_dot.pack(side=tk.LEFT, padx=(0, 6))

        self._status_text = tk.Label(
            status_bar,
            text="Pause — Tekan F8 untuk mulai menggerakkan mouse",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self._status_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._calib_badge = tk.Label(
            status_bar,
            text="Mata: Belum Kalibrasi",
            bg="#334155",
            fg="#e2e8f0",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        self._calib_badge.pack(side=tk.RIGHT)

        # Right column: Controls & dynamic cheat-sheet
        sidebar = tk.Frame(body, bg=BG_PANEL, width=326, padx=12, pady=12)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        # Mode selector card
        self._section_title(sidebar, "MODE KONTROL (F9)")
        mode_row = tk.Frame(sidebar, bg=BG_PANEL)
        mode_row.pack(fill=tk.X, pady=(0, 10))
        self._mode_buttons: dict[ControlMode, tk.Button] = {}
        for mode, lbl in [
            (ControlMode.HAND, "✋ Tangan"),
            (ControlMode.EYE, "👁️ Mata"),
            (ControlMode.HYBRID, "✨ Hybrid"),
        ]:
            btn = tk.Button(
                mode_row,
                text=lbl,
                command=lambda m=mode: self._on_set_mode(m),
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Segoe UI", 9, "bold"),
                relief=tk.FLAT,
                pady=7,
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self._mode_buttons[mode] = btn

        # Hand style toggle
        self._section_title(sidebar, "GAYA TRACKING TANGAN")
        style_row = tk.Frame(sidebar, bg=BG_PANEL)
        style_row.pack(fill=tk.X, pady=(0, 10))
        self._style_buttons: dict[HandTrackingStyle, tk.Button] = {}
        for style_val, lbl in [
            (HandTrackingStyle.ABSOLUTE, "Absolut (ROI)"),
            (HandTrackingStyle.RELATIVE, "Relatif (Touchpad)"),
        ]:
            btn = tk.Button(
                style_row,
                text=lbl,
                command=lambda s=style_val: self._on_set_hand_style(s),
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                pady=6,
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self._style_buttons[style_val] = btn

        # Eye tracking style toggle
        self._section_title(sidebar, "GAYA TRACKING MATA")
        eye_style_row = tk.Frame(sidebar, bg=BG_PANEL)
        eye_style_row.pack(fill=tk.X, pady=(0, 8))
        self._eye_style_buttons: dict[EyeTrackingStyle, tk.Button] = {}
        for style_val, lbl in [
            (EyeTrackingStyle.EYE_AND_HEAD, "Mata + Kepala"),
            (EyeTrackingStyle.HEAD_ONLY, "Kepala Stabil"),
        ]:
            btn = tk.Button(
                eye_style_row,
                text=lbl,
                command=lambda s=style_val: self._on_set_eye_style(s),
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                pady=6,
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self._eye_style_buttons[style_val] = btn

        # Eye calibration buttons
        self._section_title(sidebar, "KALIBRASI MATA")
        calib_row = tk.Frame(sidebar, bg=BG_PANEL)
        calib_row.pack(fill=tk.X, pady=(0, 10))
        tk.Button(
            calib_row,
            text="🎯 Kalibrasi 5-Titik",
            command=self._on_start_calibration,
            bg="#0284c7",
            fg="#f8fafc",
            activebackground="#0ea5e9",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Button(
            calib_row,
            text="⌖ Reset Tengah",
            command=self._on_reset_neutral,
            bg=BG_CARD,
            fg=FG_TEXT,
            activebackground="#334155",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            pady=6,
            padx=8,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # Sliders card
        sliders = tk.Frame(sidebar, bg=BG_CARD, padx=10, pady=8)
        sliders.pack(fill=tk.X, pady=(0, 10))

        self._sens_var = tk.DoubleVar(value=self._config.sensitivity)
        self._smooth_var = tk.DoubleVar(value=self._config.smoothness)
        self._dwell_var = tk.DoubleVar(value=self._config.dwell_time_sec)

        self._add_slider(sliders, "Sensitivitas", self._sens_var, 0.4, 2.2, self._on_slider_change, "{:.2f}×")
        self._add_slider(sliders, "Smoothing (Anti-Getar)", self._smooth_var, 0.0, 0.95, self._on_slider_change, "{:.2f}")
        self._add_slider(sliders, "Dwell Click (detik)", self._dwell_var, 0.5, 2.0, self._on_slider_change, "{:.1f} s")

        # Feature toggles
        toggles = tk.Frame(sidebar, bg=BG_CARD, padx=10, pady=8)
        toggles.pack(fill=tk.X, pady=(0, 10))

        self._shortcuts_var = tk.BooleanVar(value=self._config.air_shortcuts_enabled)
        self._dwell_enabled_var = tk.BooleanVar(value=self._config.dwell_click_enabled)
        self._hud_enabled_var = tk.BooleanVar(value=self._config.hud_enabled)

        for text, var in [
            ("Air Shortcuts (🤙 Vol, 🤘 Play, 3-Jari)", self._shortcuts_var),
            ("Dwell Click Otomatis (Mode Mata)", self._dwell_enabled_var),
            ("Overlay HUD Kursor ('Jarvis')", self._hud_enabled_var),
        ]:
            ttk.Checkbutton(
                toggles,
                text=text,
                variable=var,
                style="Dark.TCheckbutton",
                command=self._on_toggle_options,
            ).pack(anchor="w", pady=2)

        # Cheat-sheet card
        self._section_title(sidebar, "PANDUAN GESTUR")
        guide_card = tk.Frame(sidebar, bg=BG_CARD, padx=10, pady=8)
        guide_card.pack(fill=tk.BOTH, expand=True)
        self._guide_label = tk.Label(
            guide_card,
            text=MODE_GUIDES[self._config.mode],
            bg=BG_CARD,
            fg="#e2e8f0",
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            anchor="nw",
        )
        self._guide_label.pack(fill=tk.BOTH, expand=True)

        # Inline toast/info note
        self._info_note = tk.Label(
            sidebar,
            text="Gerakkan mouse fisik kapan saja untuk auto-pause sementara.",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=296,
            justify=tk.LEFT,
        )
        self._info_note.pack(fill=tk.X, pady=(8, 0))

    @staticmethod
    def _section_title(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))

    def _add_slider(
        self,
        parent: tk.Widget,
        title: str,
        var: tk.DoubleVar,
        lo: float,
        hi: float,
        cb,
        fmt: str,
    ) -> None:
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill=tk.X, pady=(2, 0))
        tk.Label(row, text=title, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        val_lbl = tk.Label(
            row,
            text=fmt.format(var.get()),
            bg=BG_CARD,
            fg=ACCENT,
            font=("Consolas", 8, "bold"),
        )
        val_lbl.pack(side=tk.RIGHT)

        def _on_move(_v: str) -> None:
            val_lbl.config(text=fmt.format(var.get()))
            cb()

        ttk.Scale(
            parent,
            from_=lo,
            to=hi,
            variable=var,
            orient=tk.HORIZONTAL,
            command=_on_move,
        ).pack(fill=tk.X, pady=(0, 4))

    def _sync_controls_from_config(self) -> None:
        for mode, btn in self._mode_buttons.items():
            if mode == self._config.mode:
                btn.configure(bg=ACCENT, fg="#082f49")
            else:
                btn.configure(bg=BG_CARD, fg=FG_TEXT)

        for style_val, btn in self._style_buttons.items():
            if style_val == self._config.hand_style:
                btn.configure(bg="#0284c7", fg="#f8fafc")
            else:
                btn.configure(bg=BG_CARD, fg=FG_TEXT)

        for style_val, btn in self._eye_style_buttons.items():
            if style_val == self._config.eye_style:
                btn.configure(bg="#0284c7", fg="#f8fafc")
            else:
                btn.configure(bg=BG_CARD, fg=FG_TEXT)

        self._guide_label.configure(text=MODE_GUIDES[self._config.mode])

        if self._config.mouse_enabled:
            self._toggle_btn.configure(
                text="⏸  PAUSE MOUSE (F8)",
                bg=ACCENT_RED,
                fg="#fef2f2",
                activebackground="#f87171",
            )
        else:
            self._toggle_btn.configure(
                text="▶  AKTIFKAN MOUSE (F8)",
                bg=ACCENT_GREEN,
                fg="#052e16",
                activebackground="#4ade80",
            )

    def _on_toggle_mouse(self) -> None:
        self._engine.set_mouse_enabled(not self._config.mouse_enabled)
        self._sync_controls_from_config()

    def _on_set_mode(self, mode: ControlMode) -> None:
        self._engine.set_mode(mode)
        self._sync_controls_from_config()

    def _on_set_hand_style(self, style_val: HandTrackingStyle) -> None:
        self._engine.set_hand_style(style_val)
        self._sync_controls_from_config()

    def _on_set_eye_style(self, style_val: EyeTrackingStyle) -> None:
        self._engine.set_eye_style(style_val)
        self._sync_controls_from_config()

    def _on_slider_change(self) -> None:
        self._engine.update_tuning(
            sensitivity=float(self._sens_var.get()),
            smoothness=float(self._smooth_var.get()),
            dwell_time_sec=float(self._dwell_var.get()),
        )

    def _on_toggle_options(self) -> None:
        self._engine.update_flags(
            air_shortcuts_enabled=bool(self._shortcuts_var.get()),
            dwell_click_enabled=bool(self._dwell_enabled_var.get()),
            hud_enabled=bool(self._hud_enabled_var.get()),
        )

    def _on_reset_neutral(self) -> None:
        ok = self._engine.reset_eye_neutral()
        self._info_note.configure(
            text="Posisi tengah mata/kepala direset."
            if ok
            else "Arahkan wajah ke kamera dulu lalu tekan Reset Tengah."
        )

    def _on_start_calibration(self) -> None:
        if self._calib_win is not None:
            return
        self._hud.hide()

        def _done(success: bool, msg: str) -> None:
            self._calib_win = None
            self._info_note.configure(text=msg)
            self._sync_controls_from_config()

        self._calib_win = EyeCalibrationWindow(
            self._root,
            self._engine,
            self._screen_w,
            self._screen_h,
            on_complete=_done,
        )

    def _update_preview(self, snap: EngineSnapshot) -> None:
        if snap.preview_bgr is None:
            if snap.camera_error:
                self._preview_label.configure(text=snap.camera_error, image="")
            return

        target_w = max(320, self._preview_label.winfo_width())
        target_h = max(240, self._preview_label.winfo_height())
        if target_w < 100 or target_h < 100:
            target_w, target_h = 640, 480

        rgb = cv2.cvtColor(snap.preview_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(img)
        self._preview_label.configure(image=self._photo, text="")

    def _poll(self) -> None:
        if self._closed:
            return

        snap = self._engine.get_snapshot()
        self._fps_label.configure(text=f"{snap.fps:4.1f} FPS")
        self._sync_controls_from_config()
        self._update_preview(snap)

        if snap.yield_paused:
            dot_color = ACCENT_AMBER
        elif snap.mouse_enabled:
            dot_color = ACCENT_GREEN
        else:
            dot_color = ACCENT_AMBER
        self._status_dot.configure(fg=dot_color)
        self._status_text.configure(text=snap.status_label)

        if snap.calibrated:
            self._calib_badge.configure(text="Mata: Terkalibrasi", bg="#14532d", fg="#dcfce7")
        else:
            self._calib_badge.configure(text="Mata: Belum Kalibrasi", bg="#334155", fg="#e2e8f0")

        self._hud.update_from_snapshot(snap, self._config)

        if self._smoke_test:
            elapsed = time.monotonic() - self._smoke_start
            if snap.frames_processed >= 10 or elapsed >= 6.0 or snap.camera_error:
                print(
                    f"SMOKE_RESULT frames={snap.frames_processed} fps={snap.fps:.1f} "
                    f"elapsed={elapsed:.2f}s camera_error='{snap.camera_error}' "
                    f"status='{snap.status_label}'"
                )
                if snap.camera_error or snap.frames_processed < 1:
                    self.smoke_exit_code = 1
                self.close()
                return

        self._root.after(20, self._poll)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._engine.stop()
        except Exception:
            pass
        self._hud.destroy()
        try:
            self._root.destroy()
        except tk.TclError:
            pass
