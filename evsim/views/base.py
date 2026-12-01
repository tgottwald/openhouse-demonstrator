"""Shared interface for the visualization modes ("views").

Every view is a subclass of ``View``.  The main loop builds one ``FrameContext`` per
camera frame and calls, in this order:

    for v in views: v.update(ctx, active=(v is current))   # every frame, every view
    current.render(ctx, panel)                               # only the visible view

``panel`` is a preallocated BGR uint8 array of the on-screen panel size (screen
pixels, e.g. 1280x960) - the view must fill ALL of it (black where empty).  Views
that work at camera resolution draw into their own (H, W, 3) buffer and use
``fit_into`` to scale it into the panel (aspect ratio preserved, letterboxed); the
returned ``FitGeometry`` lets the renderer map mouse clicks / crosshairs.

Conventions
-----------
* Colors are BGR. ON events = ON_COLOR (blue), OFF events = OFF_COLOR (red),
  everywhere, so visitors learn one color code.
* Timestamps are int64 microseconds (``evsim.clock.now_us`` time base).
* ``update`` must be cheap when ``active`` is False (< ~1 ms at 640x480): only keep
  state that cannot be rebuilt later (e.g. decay images, per-pixel histories).
* ``render`` budget: <= ~8 ms at a 1280x960 panel (numba / cv2, no per-pixel Python).
* No window / GUI calls in views (headless testable); draw text with ``put_text``.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import SimConfig

ON_COLOR = (255, 0, 0)      # BGR blue
OFF_COLOR = (0, 0, 255)     # BGR red
TEXT_COLOR = (255, 255, 255)
DIM_TEXT_COLOR = (170, 170, 170)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class FrameContext:
    cfg: SimConfig
    gray: np.ndarray                 # (H, W) uint8, current camera frame
    events: np.ndarray               # EVENT_DTYPE, events of this slice, sorted by t (may be empty)
    t_us: int                        # end of this slice (= timestamp of the current frame)
    dt_us: int                       # slice length; 0 on the first frame after (re)start
    ring: object                     # evsim.buffer.EventRingBuffer: last cfg.buffer_duration_s seconds
    sensor: object                   # evsim.sensor.EventSensor: .ref / .L_filt (float32 (H, W) log
                                     #   intensity, None until the first frame was processed)
    frozen: bool = False             # display frozen: no new events this frame (events is empty)
    selected_pixel: Optional[Tuple[int, int]] = None   # (x, y) in camera pixels, set by mouse click
    new_data: bool = True            # False when frozen (same frame shown again)


@dataclass
class FitGeometry:
    """Where an (h, w) image landed inside the panel after ``fit_into``."""
    x0: int
    y0: int
    w: int          # displayed size in panel pixels
    h: int
    scale: float    # panel pixels per image pixel

    def image_to_panel(self, x: float, y: float) -> Tuple[int, int]:
        return int(self.x0 + (x + 0.5) * self.scale), int(self.y0 + (y + 0.5) * self.scale)

    def panel_to_image(self, px: float, py: float) -> Optional[Tuple[int, int]]:
        x = int((px - self.x0) / self.scale)
        y = int((py - self.y0) / self.scale)
        if 0 <= px - self.x0 < self.w and 0 <= py - self.y0 < self.h:
            return x, y
        return None


def fit_into(src: np.ndarray, out: np.ndarray, interp: Optional[int] = None) -> FitGeometry:
    """Scale ``src`` (h, w, 3) uniformly into ``out`` (ph, pw, 3), centered, black borders."""
    h, w = src.shape[:2]
    ph, pw = out.shape[:2]
    scale = min(pw / w, ph / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    x0, y0 = (pw - nw) // 2, (ph - nh) // 2
    if interp is None:
        interp = cv2.INTER_NEAREST if scale >= 1.0 else cv2.INTER_AREA
    if y0 > 0:
        out[:y0] = 0
        out[y0 + nh:] = 0
    if x0 > 0:
        out[:, :x0] = 0
        out[:, x0 + nw:] = 0
    cv2.resize(src, (nw, nh), dst=out[y0:y0 + nh, x0:x0 + nw], interpolation=interp)
    return FitGeometry(x0, y0, nw, nh, scale)


def put_text(img, text, org, scale=0.7, color=TEXT_COLOR, thickness=1, outline=True):
    """Text with a dark outline so it stays readable on any background."""
    if outline:
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


class View:
    """Base class of a visualization mode."""

    key: str = "?"          # hotkey that selects this view (single lowercase char)
    name: str = "View"      # panel title, e.g. "Time surface"
    help: str = ""          # ONE short sentence for visitors: what am I looking at?
    image_aligned: bool = True  # panel shows the camera image geometry (crosshair/click map 1:1)

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.geometry: Optional[FitGeometry] = None  # set by render() when image_aligned

    def update(self, ctx: FrameContext, active: bool) -> None:
        """Called every frame for every view (keep it cheap when not active)."""

    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        """Fill the whole panel ``out`` (ph, pw, 3) uint8 BGR."""
        out.fill(0)

    def on_activate(self, ctx: Optional[FrameContext]) -> None:
        """The view just became visible (e.g. replay takes its snapshot here)."""

    def adjust(self, step: int) -> None:
        """'[' (step=-1) / ']' (step=+1): change this view's main parameter."""

    def param_text(self) -> str:
        """Short current-parameter text for the status line, e.g. 'decay 50 ms'."""
        return ""

    def reset(self) -> None:
        """Sensor was reset (unfreeze, recalibration, resolution change): drop history."""
