"""Image reconstruction from events only: a simple leaky integrator of +/-C per event."""
import math

import cv2
import numpy as np
from numba import njit

from .base import View, FrameContext, fit_into, put_text, DIM_TEXT_COLOR

TAUS_S = (0.3, 1.0, 3.0, 10.0)
DEFAULT_IDX = 1
MIN_RANGE = 0.4      # log units mapped to half the gray range at least (keeps a quiet scene gray)
CAPTION = "simple leaky integrator - neural nets (e.g. E2VID) do much better"


@njit(cache=True)
def _integrate(ev_x, ev_y, ev_p, rec, c_on, c_off):
    for i in range(ev_x.shape[0]):
        if ev_p[i] > 0:
            rec[ev_y[i], ev_x[i]] += c_on
        else:
            rec[ev_y[i], ev_x[i]] -= c_off


class ReconstructionView(View):
    key = "i"
    name = "Image from events only"
    help = ("No camera frame used: brightness is rebuilt only by adding up events "
            "(+C for blue, -C for red).")
    image_aligned = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self._idx = DEFAULT_IDX
        self._shape = None
        self.rec = None
        self._tmp = self._gray = self._img = None
        self._range = MIN_RANGE

    def _ensure(self, shape):
        if self._shape != shape:
            self._shape = shape
            self.rec = np.zeros(shape, np.float32)
            self._tmp = np.zeros(shape, np.float32)
            self._gray = np.zeros(shape, np.uint8)
            self._img = np.zeros(shape + (3,), np.uint8)
            self._range = MIN_RANGE

    def reset(self):
        if self.rec is not None:
            self.rec.fill(0)
        self._range = MIN_RANGE

    def adjust(self, step):
        self._idx = int(np.clip(self._idx + step, 0, len(TAUS_S) - 1))

    def param_text(self):
        return f"memory {TAUS_S[self._idx]:g} s"

    def update(self, ctx: FrameContext, active: bool) -> None:
        self._ensure(ctx.gray.shape[:2])
        if ctx.frozen:
            return
        if ctx.dt_us > 0:
            self.rec *= np.float32(math.exp(-ctx.dt_us * 1e-6 / TAUS_S[self._idx]))
        ev = ctx.events
        if ev is not None and len(ev):
            _integrate(ev["x"], ev["y"], ev["p"], self.rec,
                       np.float32(self.cfg.c_on), np.float32(self.cfg.c_off))

    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        self._ensure(ctx.gray.shape[:2])
        if not ctx.frozen:
            sub = np.abs(self.rec[::4, ::4])
            target = max(MIN_RANGE, float(np.percentile(sub, 99.0)) * 1.2)
            self._range += 0.15 * (target - self._range)
        scale = 127.0 / self._range
        np.multiply(self.rec, np.float32(scale), out=self._tmp)
        self._tmp += np.float32(127.5)
        np.clip(self._tmp, 0, 255, out=self._tmp)
        self._gray[...] = self._tmp
        cv2.cvtColor(self._gray, cv2.COLOR_GRAY2BGR, dst=self._img)
        self.geometry = fit_into(self._img, out)
        ph = out.shape[0]
        put_text(out, CAPTION, (12, ph - 14), scale=0.8, color=DIM_TEXT_COLOR, thickness=2)
