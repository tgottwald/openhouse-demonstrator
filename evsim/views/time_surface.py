"""Time surface: color encodes how recently each pixel last fired (exp decay of its timestamp)."""
import math

import cv2
import numpy as np
from numba import njit

from .base import View, FrameContext, fit_into

TAUS_MS = (30, 100, 300, 1000)
DEFAULT_IDX = 1
VERY_OLD = -(1 << 50)
MIN_V = 2           # below this (of 255) a pixel is drawn black


@njit(cache=True)
def _stamp(ev_x, ev_y, ev_t, ts):
    for i in range(ev_x.shape[0]):
        ts[ev_y[i], ev_x[i]] = ev_t[i]


@njit(cache=True)
def _surface(ts, t_now, tau_us, lut, out):
    h, w = ts.shape
    limit = tau_us * math.log(255.0 / MIN_V)
    inv = 1.0 / tau_us
    for y in range(h):
        for x in range(w):
            age = t_now - ts[y, x]
            if age < 0:
                age = 0
            v = 0
            if age < limit:
                v = int(255.0 * math.exp(-age * inv))
            if v < MIN_V:
                out[y, x, 0] = 0
                out[y, x, 1] = 0
                out[y, x, 2] = 0
            else:
                out[y, x, 0] = lut[v, 0]
                out[y, x, 1] = lut[v, 1]
                out[y, x, 2] = lut[v, 2]


class TimeSurfaceView(View):
    key = "t"
    name = "Time surface"
    help = ("Color = how recently each pixel fired (red = just now, blue = long ago): "
            "you can read direction and speed of motion.")
    image_aligned = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self._idx = DEFAULT_IDX
        self._shape = None
        self._ts = self._img = None
        self._t_ref = 0
        ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
        self._lut = np.ascontiguousarray(cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO).reshape(256, 3))

    def _ensure(self, shape):
        if self._shape != shape:
            self._shape = shape
            self._ts = np.full(shape, VERY_OLD, np.int64)
            self._img = np.zeros(shape + (3,), np.uint8)

    def reset(self):
        if self._ts is not None:
            self._ts.fill(VERY_OLD)

    def adjust(self, step):
        self._idx = int(np.clip(self._idx + step, 0, len(TAUS_MS) - 1))

    def param_text(self):
        return f"memory {TAUS_MS[self._idx]} ms"

    def update(self, ctx: FrameContext, active: bool) -> None:
        self._ensure(ctx.gray.shape[:2])
        if ctx.frozen:
            return
        self._t_ref = int(ctx.t_us)
        ev = ctx.events
        if ev is not None and len(ev):
            _stamp(ev["x"], ev["y"], ev["t"], self._ts)

    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        self._ensure(ctx.gray.shape[:2])
        _surface(self._ts, self._t_ref, TAUS_MS[self._idx] * 1000.0, self._lut, self._img)
        self.geometry = fit_into(self._img, out)
