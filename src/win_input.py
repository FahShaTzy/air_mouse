"""Win32 SendInput mouse/keyboard controller, DPI helpers, and global hotkey poller."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import time
from typing import Callable, Optional


# Pointer-sized ULONG_PTR for exact Win32 struct alignment on x86/x64
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

# Virtual key codes
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_Q = 0x51
VK_F8 = 0x77
VK_F9 = 0x78
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_PLAY_PAUSE = 0xB3

# System metrics
SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


_user32 = ctypes.windll.user32
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT
_user32.GetCursorPos.argtypes = (ctypes.POINTER(POINT),)
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
_user32.GetAsyncKeyState.restype = wintypes.SHORT


def enable_dpi_awareness() -> None:
    """Enable per-monitor v2 DPI awareness before creating UI windows."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass
    try:
        _user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def get_primary_screen_size() -> tuple[int, int]:
    w = int(_user32.GetSystemMetrics(SM_CXSCREEN))
    h = int(_user32.GetSystemMetrics(SM_CYSCREEN))
    return max(1, w), max(1, h)


def get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    vx = int(_user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(_user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(_user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(_user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if vw <= 0 or vh <= 0:
        pw, ph = get_primary_screen_size()
        return 0, 0, pw, ph
    return vx, vy, vw, vh


def normalize_virtual_coords(
    x: float,
    y: float,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Map physical desktop coordinates into Win32 [0..65535] virtual desktop space."""
    vx, vy, vw, vh = bounds
    max_x = max(1, vw - 1)
    max_y = max(1, vh - 1)
    nx = int(round(((x - vx) * 65535.0) / max_x))
    ny = int(round(((y - vy) * 65535.0) / max_y))
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def _default_send_input(inputs: list[INPUT]) -> int:
    arr = (INPUT * len(inputs))(*inputs)
    return int(_user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))


def _default_get_cursor_pos() -> tuple[int, int]:
    pt = POINT()
    if _user32.GetCursorPos(ctypes.byref(pt)):
        return int(pt.x), int(pt.y)
    return 0, 0


class WinMouseController:
    """Thread-safe wrapper over Win32 SendInput with button tracking and yield safety."""

    def __init__(
        self,
        send_input_fn: Optional[Callable[[list[INPUT]], int]] = None,
        get_cursor_pos_fn: Optional[Callable[[], tuple[int, int]]] = None,
        virtual_bounds_fn: Optional[Callable[[], tuple[int, int, int, int]]] = None,
    ) -> None:
        self._send_input = send_input_fn or _default_send_input
        self._get_cursor_pos = get_cursor_pos_fn or _default_get_cursor_pos
        self._virtual_bounds_fn = virtual_bounds_fn or get_virtual_screen_bounds

        self.left_is_down: bool = False
        self._last_set_pos: Optional[tuple[int, int]] = None
        self._yield_until: float = 0.0

    def get_cursor_pos(self) -> tuple[int, int]:
        return self._get_cursor_pos()

    def is_yield_paused(self, now: float) -> bool:
        return now < self._yield_until

    def reset_tracking_anchor(self) -> None:
        self._last_set_pos = None

    def check_real_mouse_override(
        self,
        now: float,
        threshold_px: float = 45.0,
        pause_sec: float = 1.4,
    ) -> bool:
        """Yield control automatically if the user moves their physical mouse."""
        if now < self._yield_until:
            self._last_set_pos = self._get_cursor_pos()
            return True

        cur = self._get_cursor_pos()
        if self._last_set_pos is not None:
            dist = math.hypot(cur[0] - self._last_set_pos[0], cur[1] - self._last_set_pos[1])
            if dist > threshold_px:
                self.release_all()
                self._yield_until = now + max(0.2, pause_sec)
                self._last_set_pos = cur
                return True
        return False

    def _mouse_event(self, flags: int, dx: int = 0, dy: int = 0, mouse_data: int = 0) -> None:
        inp = INPUT()
        inp.type = INPUT_MOUSE
        inp.mi = MOUSEINPUT(
            dx=int(dx),
            dy=int(dy),
            mouseData=ctypes.c_uint32(int(mouse_data)).value,
            dwFlags=int(flags),
            time=0,
            dwExtraInfo=0,
        )
        self._send_input([inp])

    def _key_event(self, vk: int, key_up: bool = False, extended: bool = False) -> None:
        flags = 0
        if extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= KEYEVENTF_KEYUP
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.ki = KEYBDINPUT(wVk=int(vk), wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        self._send_input([inp])

    def move_abs(self, x: int, y: int) -> None:
        bounds = self._virtual_bounds_fn()
        vx, vy, vw, vh = bounds
        cx = max(vx, min(vx + vw - 1, int(x)))
        cy = max(vy, min(vy + vh - 1, int(y)))
        nx, ny = normalize_virtual_coords(cx, cy, bounds)
        self._mouse_event(
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            dx=nx,
            dy=ny,
        )
        self._last_set_pos = (cx, cy)

    def left_down(self) -> None:
        if not self.left_is_down:
            self._mouse_event(MOUSEEVENTF_LEFTDOWN)
            self.left_is_down = True

    def left_up(self) -> None:
        if self.left_is_down:
            self._mouse_event(MOUSEEVENTF_LEFTUP)
            self.left_is_down = False

    def left_click(self) -> None:
        self.left_up()
        down = INPUT()
        down.type = INPUT_MOUSE
        down.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)
        up = INPUT()
        up.type = INPUT_MOUSE
        up.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)
        self._send_input([down, up])

    def right_click(self) -> None:
        down = INPUT()
        down.type = INPUT_MOUSE
        down.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_RIGHTDOWN, 0, 0)
        up = INPUT()
        up.type = INPUT_MOUSE
        up.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_RIGHTUP, 0, 0)
        self._send_input([down, up])

    def scroll(self, delta: int) -> None:
        if delta == 0:
            return
        # Convert signed wheel delta to unsigned 32-bit DWORD safely
        self._mouse_event(MOUSEEVENTF_WHEEL, mouse_data=int(delta))

    def release_all(self) -> None:
        if self.left_is_down:
            self._mouse_event(MOUSEEVENTF_LEFTUP)
            self.left_is_down = False

    def volume_up(self) -> None:
        self._key_event(VK_VOLUME_UP, key_up=False, extended=True)
        self._key_event(VK_VOLUME_UP, key_up=True, extended=True)

    def volume_down(self) -> None:
        self._key_event(VK_VOLUME_DOWN, key_up=False, extended=True)
        self._key_event(VK_VOLUME_DOWN, key_up=True, extended=True)

    def media_play_pause(self) -> None:
        self._key_event(VK_MEDIA_PLAY_PAUSE, key_up=False, extended=True)
        self._key_event(VK_MEDIA_PLAY_PAUSE, key_up=True, extended=True)

    def nav_back(self) -> None:
        self._key_event(VK_MENU, key_up=False, extended=False)
        self._key_event(VK_LEFT, key_up=False, extended=True)
        self._key_event(VK_LEFT, key_up=True, extended=True)
        self._key_event(VK_MENU, key_up=True, extended=False)

    def nav_forward(self) -> None:
        self._key_event(VK_MENU, key_up=False, extended=False)
        self._key_event(VK_RIGHT, key_up=False, extended=True)
        self._key_event(VK_RIGHT, key_up=True, extended=True)
        self._key_event(VK_MENU, key_up=True, extended=False)


class HotkeyPoller:
    """Edge-triggered global hotkey polling using Win32 GetAsyncKeyState."""

    def __init__(self, debounce_sec: float = 0.25) -> None:
        self._debounce_sec = debounce_sec
        self._prev: dict[str, bool] = {
            "toggle_mouse": False,
            "cycle_mode": False,
            "emergency_stop": False,
        }
        self._last_fire: dict[str, float] = {k: 0.0 for k in self._prev}

    @staticmethod
    def _is_down(vk: int) -> bool:
        return bool(_user32.GetAsyncKeyState(vk) & 0x8000)

    def poll(self, now: Optional[float] = None) -> list[str]:
        t = time.monotonic() if now is None else now
        current = {
            "toggle_mouse": self._is_down(VK_F8),
            "cycle_mode": self._is_down(VK_F9),
            "emergency_stop": (
                self._is_down(VK_CONTROL)
                and self._is_down(VK_SHIFT)
                and self._is_down(VK_Q)
            ),
        }
        triggered: list[str] = []
        for name, is_pressed in current.items():
            if is_pressed and not self._prev[name]:
                if (t - self._last_fire[name]) >= self._debounce_sec:
                    triggered.append(name)
                    self._last_fire[name] = t
            self._prev[name] = is_pressed
        return triggered
