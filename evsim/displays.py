"""List the monitors (Windows) so the demo window can go fullscreen on any of them.

Numbering: 0 = primary monitor, then the others from left to right.  Sizes and
positions are physical pixels (the process is made DPI aware first), i.e. the same
coordinates OpenCV's moveWindow uses.
"""
import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Monitor:
    index: int
    x: int
    y: int
    w: int
    h: int
    primary: bool = False
    device: str = ""        # e.g. "\\\\.\\DISPLAY1"

    def describe(self) -> str:
        dev = self.device.replace("\\\\.\\", "")
        tags = ", ".join(t for t in (dev, "primary" if self.primary else "") if t)
        return f"{self.index}: {self.w}x{self.h} at ({self.x}, {self.y})" + (f"  [{tags}]" if tags else "")


_dpi_done = False


def set_dpi_aware() -> None:
    """Physical pixels everywhere (call before creating windows).  Idempotent."""
    global _dpi_done
    if _dpi_done or sys.platform != "win32":
        return
    _dpi_done = True
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32)]


_MONITORINFOF_PRIMARY = 1


def _enum_monitors() -> Optional[List[Monitor]]:
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    found = []
    proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(hmon, _hdc, _rect, _lp):
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(mi)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            found.append((r.left, r.top, r.right - r.left, r.bottom - r.top,
                          bool(mi.dwFlags & _MONITORINFOF_PRIMARY), mi.szDevice))
        return True

    try:
        if not user32.EnumDisplayMonitors(None, None, proc_t(cb), 0):
            return None
    except Exception:
        return None
    found.sort(key=lambda m: (not m[4], m[0], m[1]))  # primary first, then left to right
    return [Monitor(i, *m) for i, m in enumerate(found)]


def list_monitors() -> List[Monitor]:
    set_dpi_aware()
    mons = _enum_monitors()
    if mons:
        return mons
    w = h = 0
    try:
        w = int(ctypes.windll.user32.GetSystemMetrics(0))
        h = int(ctypes.windll.user32.GetSystemMetrics(1))
    except Exception:
        pass
    return [Monitor(0, 0, 0, w or 1920, h or 1080, True)]


def get_monitor(index: int) -> Monitor:
    """Monitor ``index``, or the primary one if there is no such monitor (message printed)."""
    mons = list_monitors()
    for m in mons:
        if m.index == index:
            return m
    print(f"[display] no display {index} - using the primary display "
          f"({len(mons)} found: 0..{len(mons) - 1})")
    return mons[0]
