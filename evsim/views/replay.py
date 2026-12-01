"""Slow-motion replay of the last seconds of events."""
import time

import cv2
import numpy as np

from .base import (View, FrameContext, ON_COLOR, OFF_COLOR, TEXT_COLOR, DIM_TEXT_COLOR,
                   fit_into, put_text, FONT)

SPEEDS = [(1, 5), (1, 10), (1, 20), (1, 50), (1, 100)]
SLICE_US = 5000
MIN_BRIGHT = 0.3
MSG = "No events recorded yet - move something, then press r"
CAPTION = "simulation: timestamps interpolated between webcam frames"


class ReplayView(View):
    key = "r"
    name = "Slow-motion replay"
    help = ("The last 2 seconds in slow motion: every event has its own timestamp, "
            "so motion can be re-sliced much finer than video frames.")
    image_aligned = True

    def __init__(self, cfg, clock=time.perf_counter):
        super().__init__(cfg)
        self._clock = clock
        self._si = 2
        self._snap = None            # dict(n, t (rel. us), x, y, p, total)
        self._start = clock()
        self._img = None

    # ------------------------------------------------------------------ params
    def adjust(self, step: int) -> None:
        pos = self._pos_us() / 1e6          # keep the replay position across speed changes
        d = 1 if step > 0 else -1 if step < 0 else 0
        self._si = int(min(len(SPEEDS) - 1, max(0, self._si + d)))
        self._start = self._clock() - pos / self.speed

    @property
    def speed(self) -> float:
        n, d = SPEEDS[self._si]
        return n / d

    def param_text(self) -> str:
        n, d = SPEEDS[self._si]
        return f"x{n}/{d}"

    def reset(self) -> None:
        self._snap = None

    # ------------------------------------------------------------------ snapshot / time
    def _take_snapshot(self, ctx) -> None:
        ring = ctx.ring
        ev = ring.latest(ring.duration_us)
        self._start = self._clock()
        if len(ev) == 0:
            self._snap = {"n": 0}
            return
        t = np.ascontiguousarray(ev["t"])
        t = t - t[0]
        self._snap = {"n": len(ev), "t": t, "x": np.ascontiguousarray(ev["x"]),
                      "y": np.ascontiguousarray(ev["y"]), "p": np.ascontiguousarray(ev["p"]),
                      "total": max(int(t[-1]) + 1, 1)}

    def on_activate(self, ctx) -> None:
        if ctx is not None:
            self._take_snapshot(ctx)
        else:
            self._snap = None

    def _pos_us(self) -> float:
        s = self._snap
        if not s or not s["n"]:
            return 0.0
        return ((self._clock() - self._start) * self.speed * 1e6) % s["total"]

    # ------------------------------------------------------------------ render
    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        H, W = ctx.gray.shape[:2]
        if self._snap is None:
            self._take_snapshot(ctx)
        if self._img is None or self._img.shape[:2] != (H, W):
            self._img = np.zeros((H, W, 3), dtype=np.uint8)
        img = self._img
        img.fill(0)
        s = self._snap
        ph, pw = out.shape[:2]
        fs = ph / 960.0
        th = max(1, int(round(2 * fs)))

        if not s["n"]:
            self.geometry = fit_into(img, out)
            sc = 1.1 * fs
            (tw, tht), _ = cv2.getTextSize(MSG, FONT, sc, th)
            if tw > pw * 0.95:
                sc *= pw * 0.95 / tw
                (tw, tht), _ = cv2.getTextSize(MSG, FONT, sc, th)
            put_text(out, MSG, ((pw - tw) // 2, (ph + tht) // 2), sc, TEXT_COLOR, th)
            return

        pos = self._pos_us()
        pos_i = int(pos)                       # int keys: no float cast of the whole array
        i1 = int(np.searchsorted(s["t"], pos_i, side="left"))
        i0 = int(np.searchsorted(s["t"], pos_i - SLICE_US, side="left"))
        if i1 > i0:
            x = s["x"][i0:i1]
            y = s["y"][i0:i1]
            ok = (x < W) & (y < H)
            age = np.clip((pos - s["t"][i0:i1]) / SLICE_US, 0.0, 1.0)   # 0 newest .. 1 oldest
            b = (MIN_BRIGHT + (1 - MIN_BRIGHT) * (1.0 - age))[:, None]
            col = np.where((s["p"][i0:i1] > 0)[:, None], np.array(ON_COLOR), np.array(OFF_COLOR))
            col = (col * b).astype(np.uint8)
            img[y[ok], x[ok]] = col[ok]           # chronological order: newest wins
        g = self.geometry = fit_into(img, out)

        # overlay: progress bar along the bottom of the image, time text above it
        x0, x1 = g.x0, g.x0 + g.w
        bar_h = max(6, int(0.022 * ph))
        by0 = g.y0 + g.h - bar_h - 4
        out[by0:by0 + bar_h, x0:x1] = (50, 50, 50)
        out[by0:by0 + bar_h, x0:x0 + int(g.w * pos / s["total"])] = (230, 230, 230)
        n, d = SPEEDS[self._si]
        txt = f"t = {pos / 1e6:.3f} s / {s['total'] / 1e6:.3f} s   x{n}/{d}"
        put_text(out, txt, (x0 + 8, by0 - int(0.012 * ph)), 0.95 * fs, TEXT_COLOR, th)
        put_text(out, CAPTION, (x0 + 8, g.y0 + int(0.03 * ph)), 0.55 * fs, DIM_TEXT_COLOR,
                 max(1, th - 1))
