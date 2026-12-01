"""Events view with fading trails: per-pixel ON/OFF event counts that decay exponentially."""
import math

import numpy as np
from numba import njit

from .base import View, FrameContext, fit_into, ON_COLOR, OFF_COLOR

TAUS_MS = (0, 10, 30, 100, 300, 1000)
DEFAULT_IDX = 2
GAIN = 1.5          # intensity = 1 - exp(-GAIN * acc): one fresh event ~ 78 % bright


@njit(cache=True)
def _accumulate(ev_x, ev_y, ev_p, acc_on, acc_off):
    for i in range(ev_x.shape[0]):
        if ev_p[i] > 0:
            acc_on[ev_y[i], ev_x[i]] += 1.0
        else:
            acc_off[ev_y[i], ev_x[i]] += 1.0


@njit(cache=True)
def _colorize(acc_on, acc_off, gain, out, on_c, off_c):
    h, w = acc_on.shape
    for y in range(h):
        for x in range(w):
            a = acc_on[y, x]
            b = acc_off[y, x]
            if a <= 0.0 and b <= 0.0:
                out[y, x, 0] = 0
                out[y, x, 1] = 0
                out[y, x, 2] = 0
                continue
            ia = 1.0 - math.exp(-gain * a)
            ib = 1.0 - math.exp(-gain * b)
            for c in range(3):
                v = ia * on_c[c] + ib * off_c[c]
                out[y, x, c] = 255 if v > 255.0 else np.uint8(v)


class EventsDecayView(View):
    key = "e"
    name = "Events (fading trails)"
    help = ("Each dot is a pixel that saw its brightness change: blue = brighter, red = darker. "
            "A still scene stays black.")
    image_aligned = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self._idx = DEFAULT_IDX
        self._shape = None
        self._acc_on = self._acc_off = self._img = None
        self._was_active = False
        self._on_c = np.array(ON_COLOR, dtype=np.float32)
        self._off_c = np.array(OFF_COLOR, dtype=np.float32)

    # -- state -------------------------------------------------------------
    def _ensure(self, shape):
        if self._shape != shape:
            self._shape = shape
            self._acc_on = np.zeros(shape, np.float32)
            self._acc_off = np.zeros(shape, np.float32)
            self._img = np.zeros(shape + (3,), np.uint8)

    def _clear(self):
        if self._acc_on is not None:
            self._acc_on.fill(0)
            self._acc_off.fill(0)

    def reset(self):
        self._clear()

    def on_activate(self, ctx):
        self._clear()

    def adjust(self, step):
        self._idx = int(np.clip(self._idx + step, 0, len(TAUS_MS) - 1))

    def param_text(self):
        t = TAUS_MS[self._idx]
        return "trails off" if t == 0 else f"trails {t} ms"

    # -- per frame ---------------------------------------------------------
    def update(self, ctx: FrameContext, active: bool) -> None:
        if not active:
            self._was_active = False
            return
        self._ensure(ctx.gray.shape[:2])
        if not self._was_active:
            self._clear()
            self._was_active = True
        if ctx.frozen:
            return
        tau = TAUS_MS[self._idx]
        if tau == 0:
            self._clear()
        elif ctx.dt_us > 0:
            f = np.float32(math.exp(-ctx.dt_us / (tau * 1000.0)))
            self._acc_on *= f
            self._acc_off *= f
        ev = ctx.events
        if ev is not None and len(ev):
            _accumulate(ev["x"], ev["y"], ev["p"], self._acc_on, self._acc_off)

    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        self._ensure(ctx.gray.shape[:2])
        _colorize(self._acc_on, self._acc_off, GAIN, self._img, self._on_c, self._off_c)
        self.geometry = fit_into(self._img, out)
