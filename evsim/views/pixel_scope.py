"""Pixel scope: ONE pixel shown like an oscilloscope.

Teaches how a DVS pixel works: the (filtered) log brightness L of the pixel is compared with a
reference level; when L moves one threshold step (C_on / C_off) away from the reference, the pixel
fires an event and the reference jumps by exactly that step.

``update`` records, every frame, (t, L_filt, ref) of the selected pixel plus the events of the
slice that belong to that pixel into preallocated ring buffers.  ``render`` draws the last
1 / 3 / 10 s of that history.
"""
from typing import Optional, Tuple

import cv2
import numpy as np

from .base import (DIM_TEXT_COLOR, OFF_COLOR, ON_COLOR, TEXT_COLOR, FrameContext, View,
                   put_text)

_N_SAMPLES = 8192       # >= 10 s at 60 fps (even 600 fps would be 13 s)
_N_EVENTS = 16384       # events of ONE pixel (hot pixel 100 Hz -> 1000 per 10 s)
_WINDOWS = (1.0, 3.0, 10.0)
_PATCH = 21             # magnified patch edge in camera pixels

_L_COLOR = (255, 255, 255)
_REF_COLOR = (0, 255, 255)          # yellow (BGR)
_BAND_COLOR = (0, 140, 170)         # dim yellow
_GRID_COLOR = (55, 55, 55)
_AXIS_COLOR = (130, 130, 130)
_BG = (18, 18, 18)


def _nice_step(span: float, target_lines: int) -> float:
    raw = span / max(1, target_lines)
    mag = 10.0 ** np.floor(np.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


class PixelScopeView(View):
    key = "p"
    name = "Pixel scope"
    help = ("One pixel like an oscilloscope: when its log brightness moves one threshold step "
            "away from the reference level, it fires an event and the reference jumps.")
    image_aligned = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self._win_idx = 1
        self._t = np.zeros(_N_SAMPLES, dtype=np.int64)
        self._L = np.zeros(_N_SAMPLES, dtype=np.float32)
        self._R = np.zeros(_N_SAMPLES, dtype=np.float32)
        self._et = np.zeros(_N_EVENTS, dtype=np.int64)
        self._ep = np.zeros(_N_EVENTS, dtype=np.int8)
        self._sel_none_hint = True
        self._patch_src: Optional[np.ndarray] = None
        self._m_on = 1.0
        self._m_off = 1.0
        self._clear()

    # ------------------------------------------------------------------ state
    def _clear(self):
        self._n = 0          # samples stored (<= capacity)
        self._head = 0       # next write index
        self._en = 0
        self._ehead = 0
        self._pix: Optional[Tuple[int, int]] = None
        self._shape = None
        self._t_now = 0
        self._ylo = None
        self._yhi = None
        self._patch_src = None

    def reset(self) -> None:
        self._clear()

    def adjust(self, step: int) -> None:
        self._win_idx = int(np.clip(self._win_idx + (1 if step > 0 else -1 if step < 0 else 0),
                                    0, len(_WINDOWS) - 1))

    def param_text(self) -> str:
        return "%g s" % _WINDOWS[self._win_idx]

    @staticmethod
    def _pixel_of(ctx: FrameContext, shape) -> Tuple[int, int]:
        h, w = shape
        if ctx.selected_pixel is None:
            return w // 2, h // 2
        x, y = ctx.selected_pixel
        return int(min(max(int(x), 0), w - 1)), int(min(max(int(y), 0), h - 1))

    # ------------------------------------------------------------------ update
    def update(self, ctx: FrameContext, active: bool) -> None:
        s = ctx.sensor
        Lf = getattr(s, "L_filt", None)
        ref = getattr(s, "ref", None)
        if Lf is None or ref is None:
            return
        shape = Lf.shape
        pix = self._pixel_of(ctx, shape)
        if pix != self._pix or shape != self._shape:
            self._clear()
            self._pix, self._shape = pix, shape
        self._sel_none_hint = ctx.selected_pixel is None
        if ctx.frozen or not ctx.new_data:
            return
        x, y = pix
        i = self._head
        self._t[i] = ctx.t_us
        self._L[i] = Lf[y, x]
        self._R[i] = ref[y, x]
        self._head = (i + 1) % _N_SAMPLES
        self._n = min(self._n + 1, _N_SAMPLES)
        self._t_now = int(ctx.t_us)
        mo = getattr(s, "_m_on", None)
        mf = getattr(s, "_m_off", None)
        mm = bool(getattr(ctx.cfg, "mismatch_enabled", False))
        self._m_on = float(mo[y, x]) if (mo is not None and mm) else 1.0
        self._m_off = float(mf[y, x]) if (mf is not None and mm) else 1.0
        # keep the camera pixels around the selection for the magnified patch
        if active:
            self._patch_src = self._grab_patch(ctx.gray, x, y)

        ev = ctx.events
        if len(ev):
            m = ev["x"] == x
            m &= ev["y"] == y
            sel = ev[m]
            k = len(sel)
            if k:
                if k > _N_EVENTS:
                    sel = sel[-_N_EVENTS:]
                    k = _N_EVENTS
                idx = (self._ehead + np.arange(k)) % _N_EVENTS
                self._et[idx] = sel["t"]
                self._ep[idx] = sel["p"]
                self._ehead = (self._ehead + k) % _N_EVENTS
                self._en = min(self._en + k, _N_EVENTS)

    @staticmethod
    def _grab_patch(gray, x, y):
        h, w = gray.shape[:2]
        r = _PATCH // 2
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        p = gray[y0:y1, x0:x1]
        pad = (y0 - (y - r), (y + r + 1) - y1, x0 - (x - r), (x + r + 1) - x1)
        if any(pad):
            p = cv2.copyMakeBorder(p, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=0)
        return p.copy()

    # ------------------------------------------------------------------ history access
    def _samples(self):
        n = self._n
        idx = (self._head - n + np.arange(n)) % _N_SAMPLES
        return self._t[idx], self._L[idx], self._R[idx]

    def _events(self):
        n = self._en
        idx = (self._ehead - n + np.arange(n)) % _N_EVENTS
        return self._et[idx], self._ep[idx]

    # ------------------------------------------------------------------ render
    def render(self, ctx: FrameContext, out: np.ndarray) -> None:
        ph, pw = out.shape[:2]
        out[:] = _BG
        fs = ph / 960.0
        title_sc = max(0.5, 0.95 * fs)
        if self._n == 0 or self._pix is None:
            put_text(out, "waiting for data ...", (int(0.06 * pw), int(0.45 * ph)),
                     max(0.8, 1.6 * fs), TEXT_COLOR, max(1, int(3 * fs)))
            put_text(out, "click into the camera image to choose a pixel",
                     (int(0.06 * pw), int(0.55 * ph)), max(0.6, 1.0 * fs), DIM_TEXT_COLOR,
                     max(1, int(2 * fs)))
            return

        cfg = ctx.cfg
        c_on, c_off = float(cfg.c_on), float(cfg.c_off)
        con, coff = c_on * self._m_on, c_off * self._m_off
        window = _WINDOWS[self._win_idx]
        win_us = int(window * 1e6)
        t_now = self._t_now
        t0 = t_now - win_us

        ts, Ls, Rs = self._samples()
        i0 = max(0, int(np.searchsorted(ts, t0)) - 1)
        ts, Ls, Rs = ts[i0:], Ls[i0:], Rs[i0:]
        ets, eps = self._events()
        em = ets >= t0
        ets, eps = ets[em], eps[em]

        # ---- layout
        px0, px1 = int(0.085 * pw), int(0.715 * pw)
        py0, py1 = int(0.085 * ph), int(ph - 0.125 * ph)
        pwid, phgt = px1 - px0, py1 - py0

        # ---- y range (expand at once, shrink slowly)
        lo = float(min(Ls.min(), (Rs - coff).min()))
        hi = float(max(Ls.max(), (Rs + con).max()))
        pad = 0.08 * max(hi - lo, 0.2)
        lo, hi = lo - pad, hi + pad
        if hi - lo < 1.0:
            c = 0.5 * (hi + lo)
            lo, hi = c - 0.5, c + 0.5
        if self._ylo is None:
            self._ylo, self._yhi = lo, hi
        else:
            span = self._yhi - self._ylo
            if lo < self._ylo:
                self._ylo = lo
            elif self._ylo + 0.2 * span < lo:
                self._ylo += 0.08 * (lo - self._ylo)
            if hi > self._yhi:
                self._yhi = hi
            elif self._yhi - 0.2 * span > hi:
                self._yhi += 0.08 * (hi - self._yhi)
            if self._yhi - self._ylo < 1.0:
                c = 0.5 * (self._yhi + self._ylo)
                self._ylo, self._yhi = c - 0.5, c + 0.5
        ylo, yhi = self._ylo, self._yhi

        def X(t):
            return (np.asarray(t, dtype=np.float64) - t0) * (pwid / win_us)

        def Y(v):
            return (yhi - np.asarray(v, dtype=np.float64)) * (phgt / (yhi - ylo))

        lw = max(1, int(round(3 * fs)))
        lab = max(0.45, 0.62 * fs)
        labt = max(1, int(round(1.5 * fs)))

        # ---- grid and axes (panel coordinates)
        cv2.rectangle(out, (px0, py0), (px1, py1), (0, 0, 0), -1)
        ystep = _nice_step(yhi - ylo, 6)
        v = np.ceil(ylo / ystep) * ystep
        fmt = "%.2f" if ystep < 0.1 else "%.1f"
        while v <= yhi:
            yy = int(py0 + Y(v))
            cv2.line(out, (px0, yy), (px1, yy), _GRID_COLOR, 1)
            put_text(out, fmt % v, (px0 - int(70 * fs) - 4, yy + int(7 * fs)), lab, DIM_TEXT_COLOR,
                     labt, outline=False)
            v += ystep
        tstep = {1.0: 0.2, 3.0: 0.5, 10.0: 2.0}[window]
        k = 0.0
        while k <= window + 1e-9:
            xx = int(px1 - k * pwid / window)
            cv2.line(out, (xx, py0), (xx, py1), _GRID_COLOR, 1)
            txt = "0" if k == 0 else "-%g" % k
            put_text(out, txt, (xx - int(10 * fs * len(txt)), py1 + int(32 * fs)), lab,
                     DIM_TEXT_COLOR, labt, outline=False)
            k += tstep
        cv2.rectangle(out, (px0, py0), (px1, py1), _AXIS_COLOR, max(1, int(2 * fs)))
        put_text(out, "time [s]", ((px0 + px1) // 2 - int(50 * fs), py1 + int(72 * fs)),
                 max(0.5, 0.8 * fs), TEXT_COLOR, max(1, int(2 * fs)), outline=False)
        put_text(out, "log brightness  (ln I)", (px0 - int(70 * fs), py0 - int(18 * fs)),
                 max(0.5, 0.8 * fs), TEXT_COLOR, max(1, int(2 * fs)), outline=False)

        # ---- plot content, clipped by drawing into the plot ROI
        roi = out[py0 + 1:py1, px0 + 1:px1]
        oy = 1

        def pts(xs, ys):
            return np.stack([np.round(xs - 1), np.round(ys - oy)], axis=1).astype(np.int32).reshape(-1, 1, 2)

        x = X(ts)
        # step function of the reference and the threshold band
        n = len(ts)
        # (x_i, R_i) -> (x_{i+1}, R_i), then the next pair starts at R_{i+1}: vertical jump
        sx = np.empty(2 * n)
        sr2 = np.empty(2 * n)
        sx[0::2] = x
        sx[1::2] = np.append(x[1:], X(t_now))
        sr2[0::2] = Rs
        sr2[1::2] = Rs
        # horizontal runs of constant ref, joined by vertical steps via polyline order
        ref_line = pts(sx, Y(sr2))
        cv2.polylines(roi, [pts(sx, Y(sr2 + con))], False, _BAND_COLOR, max(1, lw // 2), cv2.LINE_8)
        cv2.polylines(roi, [pts(sx, Y(sr2 - coff))], False, _BAND_COLOR, max(1, lw // 2), cv2.LINE_8)

        # events: faint full-height line + bold tick at the edge
        if len(ets):
            ex = np.round(X(ets) - 1).astype(np.int32)
            tick = int(0.11 * phgt)
            h_roi = roi.shape[0]
            for xe, p in zip(ex.tolist(), eps.tolist()):
                col = ON_COLOR if p > 0 else OFF_COLOR
                dim = (col[0] // 3, col[1] // 3, col[2] // 3)
                cv2.line(roi, (xe, 0), (xe, h_roi), dim, 1)
                if p > 0:
                    cv2.line(roi, (xe, h_roi), (xe, h_roi - tick), col, lw + 1)
                else:
                    cv2.line(roi, (xe, 0), (xe, tick), col, lw + 1)

        cv2.polylines(roi, [ref_line], False, _REF_COLOR, lw + 1, cv2.LINE_AA)
        cv2.polylines(roi, [pts(x, Y(Ls))], False, _L_COLOR, lw + 1, cv2.LINE_AA)
        cv2.circle(roi, (int(round(X(ts[-1]) - 1)), int(round(Y(Ls[-1]) - oy))),
                   lw + 3, _L_COLOR, -1, cv2.LINE_AA)

        # ---- right column
        cx0 = px1 + int(0.035 * pw)
        cw = pw - cx0 - int(0.02 * pw)
        yy = int(0.04 * ph)
        put_text(out, "pixel sees:", (cx0, yy + int(24 * fs)), max(0.5, 0.8 * fs), DIM_TEXT_COLOR,
                 max(1, int(2 * fs)), outline=False)
        yy += int(38 * fs)
        side = int(min(cw, 0.30 * ph))
        if self._patch_src is not None and side > 8:
            g = cv2.resize(self._patch_src, (side, side), interpolation=cv2.INTER_NEAREST)
            g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            cell = side / _PATCH
            c0 = int(round((_PATCH // 2) * cell))
            c1 = int(round((_PATCH // 2 + 1) * cell))
            cv2.rectangle(g, (c0, c0), (c1, c1), _REF_COLOR, max(2, int(3 * fs)))
            mid = side // 2
            cv2.line(g, (0, mid), (c0 - 3, mid), _REF_COLOR, 1)
            cv2.line(g, (c1 + 3, mid), (side - 1, mid), _REF_COLOR, 1)
            cv2.line(g, (mid, 0), (mid, c0 - 3), _REF_COLOR, 1)
            cv2.line(g, (mid, c1 + 3), (mid, side - 1), _REF_COLOR, 1)
            out[yy:yy + side, cx0:cx0 + side] = g
            cv2.rectangle(out, (cx0, yy), (cx0 + side - 1, yy + side - 1), _AXIS_COLOR, 1)
        yy += side + int(30 * fs)

        sc = max(0.5, 0.75 * fs)
        th = max(1, int(round(2 * fs)))
        lh = int(36 * fs)
        px_, py_ = self._pix
        put_text(out, "pixel (%d, %d)" % (px_, py_), (cx0, yy), sc * 1.1, TEXT_COLOR, th)
        yy += lh
        put_text(out, "C_on %.2f / C_off %.2f" % (con, coff), (cx0, yy), sc, TEXT_COLOR, th)
        yy += lh
        n_on = int((eps > 0).sum())
        n_off = int((eps < 0).sum())
        put_text(out, "events in window:", (cx0, yy), sc, TEXT_COLOR, th)
        yy += lh
        put_text(out, "ON %d" % n_on, (cx0 + int(10 * fs), yy), sc * 1.1, ON_COLOR, th + 1)
        put_text(out, "OFF %d" % n_off, (cx0 + int(130 * fs), yy), sc * 1.1, OFF_COLOR, th + 1)
        yy += int(lh * 1.3)

        # legend
        lsc = max(0.45, 0.6 * fs)
        seg = int(44 * fs)
        for col, thick, txt in (
                (_L_COLOR, lw + 1, "L: filtered brightness"),
                (_REF_COLOR, lw + 1, "reference level"),
                (_BAND_COLOR, max(1, lw // 2), "ref + C_on / ref - C_off"),
        ):
            cv2.line(out, (cx0, yy - int(7 * fs)), (cx0 + seg, yy - int(7 * fs)), col, thick, cv2.LINE_AA)
            put_text(out, txt, (cx0 + seg + int(10 * fs), yy), lsc, TEXT_COLOR, max(1, int(1.5 * fs)),
                     outline=False)
            yy += int(30 * fs)
        cv2.line(out, (cx0 + seg // 2, yy + 2), (cx0 + seg // 2, yy - int(16 * fs)), ON_COLOR, lw + 1)
        put_text(out, "ON event", (cx0 + seg + int(10 * fs), yy), lsc, TEXT_COLOR,
                 max(1, int(1.5 * fs)), outline=False)
        yy += int(30 * fs)
        cv2.line(out, (cx0 + seg // 2, yy - int(16 * fs)), (cx0 + seg // 2, yy + 2), OFF_COLOR, lw + 1)
        put_text(out, "OFF event", (cx0 + seg + int(10 * fs), yy), lsc, TEXT_COLOR,
                 max(1, int(1.5 * fs)), outline=False)

        if self._sel_none_hint:
            put_text(out, "click into the camera image to choose a pixel",
                     (px0, ph - int(0.012 * ph) - 4), max(0.5, 0.7 * fs), DIM_TEXT_COLOR,
                     max(1, int(1.5 * fs)), outline=False)
