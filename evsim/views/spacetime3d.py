"""Space-time (x, y, t) point-cloud view with a slowly swinging camera."""
import math
import time

import cv2
import numpy as np
from numba import njit

from .base import (View, FrameContext, ON_COLOR, OFF_COLOR, TEXT_COLOR, DIM_TEXT_COLOR,
                   put_text)

WINDOWS_S = [0.1, 0.25, 0.5, 1.0, 2.0]
MAX_POINTS = 150_000
AZ_AMP = math.radians(35.0)
AZ_PERIOD_S = 12.0
ELEV = math.radians(20.0)
DEPTH = 1.3          # box depth (time axis) relative to the longer image side
DIST = 2.6           # camera distance (perspective strength)
MIN_BRIGHT = 0.25


@njit(cache=True, nogil=True)
def _splat(t, x, y, p, t_new, inv_win, cx0, cy0, inv_s, depth, dist, rot, scale,
           pcx, pcy, on_c, off_c, size, out):
    ph, pw = out.shape[0], out.shape[1]
    ca, sa, ce, se = rot[0], rot[1], rot[2], rot[3]
    for i in range(t.shape[0]):
        age = (t_new - t[i]) * inv_win
        if age < 0.0:
            age = 0.0
        elif age > 1.0:
            age = 1.0
        X = (x[i] - cx0) * inv_s
        Y = (y[i] - cy0) * inv_s
        Z = (age - 0.5) * depth
        xr = X * ca + Z * sa
        zr = -X * sa + Z * ca
        yr = Y * ce - zr * se
        zz = Y * se + zr * ce
        k = scale / (dist + zz)
        px = int(pcx + xr * k)
        py = int(pcy + yr * k)
        if px < 0 or py < 0 or px + size > pw or py + size > ph:
            continue
        b = MIN_BRIGHT + (1.0 - MIN_BRIGHT) * (1.0 - age)
        if p[i] > 0:
            c0 = np.uint8(on_c[0] * b)
            c1 = np.uint8(on_c[1] * b)
            c2 = np.uint8(on_c[2] * b)
        else:
            c0 = np.uint8(off_c[0] * b)
            c1 = np.uint8(off_c[1] * b)
            c2 = np.uint8(off_c[2] * b)
        for dy in range(size):
            for dx in range(size):
                out[py + dy, px + dx, 0] = c0
                out[py + dy, px + dx, 1] = c1
                out[py + dy, px + dx, 2] = c2


def _rot(az, el=ELEV):
    return np.array([math.cos(az), math.sin(az), math.cos(el), math.sin(el)], dtype=np.float64)


def _proj(P, rot, scale, pcx, pcy):
    """Same math as the kernel for an (n, 3) float array of (X, Y, Z)."""
    ca, sa, ce, se = rot
    xr = P[:, 0] * ca + P[:, 2] * sa
    zr = -P[:, 0] * sa + P[:, 2] * ca
    yr = P[:, 1] * ce - zr * se
    zz = P[:, 1] * se + zr * ce
    k = scale / (DIST + zz)
    return pcx + xr * k, pcy + yr * k


class SpaceTimeView(View):
    key = "d"
    name = "Space-time view (x, y, t)"
    help = ("The event stream as a 3D point cloud - time runs into the depth, "
            "so a moving object draws a tube or spiral.")
    image_aligned = False

    def __init__(self, cfg, clock=time.perf_counter):
        super().__init__(cfg)
        self._clock = clock
        self._wi = 2
        self._t_start = clock()
        self._on = np.array(ON_COLOR, dtype=np.float64)
        self._off = np.array(OFF_COLOR, dtype=np.float64)
        self._fit_key = None
        self._fit_scale = 1.0

    # ------------------------------------------------------------------ params
    def adjust(self, step: int) -> None:
        d = 1 if step > 0 else -1 if step < 0 else 0
        self._wi = int(min(len(WINDOWS_S) - 1, max(0, self._wi + d)))

    @property
    def window_s(self) -> float:
        return WINDOWS_S[self._wi]

    def param_text(self) -> str:
        return f"window {self.window_s:g} s"

    def reset(self) -> None:
        pass

    # ------------------------------------------------------------------ helpers
    def azimuth(self) -> float:
        return AZ_AMP * math.sin(2 * math.pi * (self._clock() - self._t_start) / AZ_PERIOD_S)

    @staticmethod
    def _corners(bw, bh):
        # index bits: bit0 = x(+), bit1 = y(+), bit2 = z(+ = back / old)
        return np.array([[sx * bw / 2, sy * bh / 2, sz * DEPTH / 2]
                         for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], dtype=np.float64)

    def _scale_for(self, ph, pw, bw, bh):
        """Largest scale (and centre) at which the box stays inside the panel over the
        whole azimuth swing - the projection is linear in scale, so fit the union of
        the projected extents once per panel/shape."""
        key = (ph, pw, bw, bh)
        if key != self._fit_key:
            corners = self._corners(bw, bh)
            us, vs = [], []
            for a in np.linspace(-AZ_AMP, AZ_AMP, 15):
                u, v = _proj(corners, _rot(a), 1.0, 0.0, 0.0)
                us.append(u)
                vs.append(v)
            u, v = np.concatenate(us), np.concatenate(vs)
            # leave room for the axis labels around the box
            s = min(0.80 * pw / max(u.max() - u.min(), 1e-6),
                    0.80 * ph / max(v.max() - v.min(), 1e-6))
            self._fit_center = (pw / 2.0 - s * (u.max() + u.min()) / 2.0,
                                ph / 2.0 - s * (v.max() + v.min()) / 2.0)
            self._fit_key, self._fit_scale = key, s
        return self._fit_scale

    # ------------------------------------------------------------------ render
    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        ph, pw = out.shape[:2]
        out.fill(0)
        H, W = ctx.gray.shape[:2]
        S = float(max(W, H))
        bw, bh = W / S, H / S
        win_us = int(self.window_s * 1e6)
        ev = ctx.ring.latest(win_us)
        n = len(ev)
        if n > MAX_POINTS:
            ev = ev[::-(-n // MAX_POINTS)]

        rot = _rot(self.azimuth())
        scale = self._scale_for(ph, pw, bw, bh)
        pcx, pcy = self._fit_center

        # box wireframe (drawn below the points)
        u, v = _proj(self._corners(bw, bh), rot, scale, pcx, pcy)
        pts = [(int(a), int(b)) for a, b in zip(u, v)]
        lw = max(1, ph // 480)
        for a, b in [(4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(out, pts[a], pts[b], (70, 70, 70), lw, cv2.LINE_AA)
        for a, b in [(0, 1), (1, 3), (3, 2), (2, 0)]:
            cv2.line(out, pts[a], pts[b], (130, 130, 130), lw, cv2.LINE_AA)

        if len(ev):
            t_new = int(ev["t"][-1])
            size = 2 if ph >= 600 else 1
            _splat(ev["t"], ev["x"], ev["y"], ev["p"], t_new, 1.0 / win_us, W / 2.0, H / 2.0,
                   1.0 / S, DEPTH, DIST, rot, scale, pcx, pcy, self._on, self._off, size, out)

        # labels
        fs = ph / 960.0
        th = max(1, int(round(2 * fs)))
        lab = 0.9 * fs
        small = 0.75 * fs
        off = int(0.035 * ph)

        def tsize(txt):
            return cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, lab, th)[0]

        def mid(a, b):
            return ((pts[a][0] + pts[b][0]) // 2, (pts[a][1] + pts[b][1]) // 2)

        mx, my = mid(2, 3)                       # x: below the front-bottom edge
        w_, _ = tsize("x")
        put_text(out, "x", (mx - w_ // 2, my + off + int(0.02 * ph)), lab, TEXT_COLOR, th)
        mx, my = mid(0, 2)                       # y: left of the front-left edge
        w_, h_ = tsize("y")
        put_text(out, "y", (mx - off - w_, my + h_ // 2), lab, TEXT_COLOR, th)
        mx, my = mid(3, 7)                       # time: along the bottom-right depth edge
        put_text(out, "time ->", (mx + off // 2, my + off), lab, TEXT_COLOR, th)
        put_text(out, "now", (pts[3][0] + off // 2, pts[3][1] + off + int(0.03 * ph)),
                 small, DIM_TEXT_COLOR, th)
        put_text(out, f"-{self.window_s:g} s", (pts[7][0] + off // 2, pts[7][1] + off // 2),
                 small, DIM_TEXT_COLOR, th)
