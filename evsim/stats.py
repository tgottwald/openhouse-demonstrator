"""Live statistics for the event-camera demo: StatsTracker (numbers) + StatsPanel (strip render).

The panel is meant for a wide strip below the views (e.g. 2560x380 / 1920x290), viewed from
2-3 m: few big numbers, bold bars.  All text is ASCII (cv2 Hershey fonts have no 'mu').
Headless: no GUI calls.
"""
from collections import deque
from typing import Tuple

import cv2
import numpy as np

from .views.base import FONT, ON_COLOR, OFF_COLOR

# Bytes per event in the *simulator's* naive packed record: x (2) + y (2) + p (1) + t (3..4).
# Commercial formats (e.g. Prophesee EVT3) average only ~2-4 B/event, so real event cameras
# look even better than the bandwidth bar suggests.
BYTES_PER_EVENT = 8

_RATE_TAU_S = 0.15      # smoothing time constant of rates / fractions
_SAT_LO, _SAT_HI = 2, 253


class StatsTracker:
    def __init__(self, cfg, history_s: float = 20.0):
        self.cfg = cfg
        self.history_s = float(history_s)
        self._mask = None
        self._mask_shape = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.rate_on = 0.0            # events/s (smoothed)
        self.rate_off = 0.0
        self.rate_total = 0.0
        self.peak_rate = 0.0          # "wave record" (smoothed total rate)
        self.total_events = 0
        self.active_frac = 0.0        # unique pixels with >= 1 event this slice / all pixels
        self.sat_frac = 0.0           # frame-camera saturation (gray <= 2 or >= 253)
        self.frame_bw = 0.0           # bytes/s of an 8-bit gray frame stream
        self.event_bw = 0.0           # bytes/s of the event stream
        self.ratio = 0.0              # event_bw / frame_bw
        self.cam_fps = 0.0
        self.sim_fps = 0.0
        self.t_now_us = 0
        self.width = 0
        self.height = 0
        self._have_rate = False
        self._have_frac = False
        self._hist = deque()          # (t_us, on_rate, off_rate)

    def reset_peak(self) -> None:
        self.peak_rate = 0.0

    # ----------------------------------------------------------------- update
    def update(self, ctx, cam_fps: float, sim_fps: float) -> None:
        if ctx.frozen:
            return
        self.cam_fps = float(cam_fps)
        self.sim_fps = float(sim_fps)
        self.t_now_us = int(ctx.t_us)
        ev = ctx.events
        n = len(ev)
        h, w = ctx.gray.shape[:2]
        self.width, self.height = w, h
        self.total_events += n

        # --- polarity counts, rates
        if n:
            n_on = int(np.count_nonzero(ev["p"] > 0))
        else:
            n_on = 0
        n_off = n - n_on
        if ctx.dt_us > 0:
            dt_s = ctx.dt_us * 1e-6
            r_on, r_off = n_on / dt_s, n_off / dt_s
            if self._have_rate:
                a = 1.0 - np.exp(-dt_s / _RATE_TAU_S)
                self.rate_on += a * (r_on - self.rate_on)
                self.rate_off += a * (r_off - self.rate_off)
            else:
                self.rate_on, self.rate_off = r_on, r_off
                self._have_rate = True
            self.rate_total = self.rate_on + self.rate_off
            if self.rate_total > self.peak_rate:
                self.peak_rate = self.rate_total
            self._hist.append((self.t_now_us, self.rate_on, self.rate_off))
            t_min = self.t_now_us - int(self.history_s * 1e6)
            while self._hist and self._hist[0][0] < t_min:
                self._hist.popleft()

        # --- active pixel fraction (reusable uint8 mask, cleared by re-indexing)
        if self._mask_shape != (h, w):
            self._mask = np.zeros(h * w, dtype=np.uint8)
            self._mask_shape = (h, w)
        if n:
            idx = ev["y"].astype(np.intp) * w + ev["x"]
            self._mask[idx] = 1
            act = np.count_nonzero(self._mask) / float(h * w)
            self._mask[idx] = 0
        else:
            act = 0.0

        # --- frame camera saturation
        sat = 1.0 - cv2.countNonZero(cv2.inRange(ctx.gray, _SAT_LO + 1, _SAT_HI - 1)) / float(h * w)

        if self._have_frac:
            a = 1.0 - np.exp(-max(ctx.dt_us, 1) * 1e-6 / _RATE_TAU_S)
            self.active_frac += a * (act - self.active_frac)
            self.sat_frac += a * (sat - self.sat_frac)
        else:
            self.active_frac, self.sat_frac = act, sat
            self._have_frac = True

        # --- bandwidth
        self.frame_bw = float(w * h * 1 * self.cam_fps)
        self.event_bw = self.rate_total * BYTES_PER_EVENT
        self.ratio = self.event_bw / self.frame_bw if self.frame_bw > 0 else 0.0

    # ---------------------------------------------------------------- history
    def history(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t_rel_s <= 0, on_rate, off_rate) over the last history_s seconds."""
        if not self._hist:
            z = np.zeros(0)
            return z, z, z
        a = np.array(self._hist, dtype=np.float64)
        return (a[:, 0] - self.t_now_us) * 1e-6, a[:, 1], a[:, 2]


# =============================================================================== panel
BG = (24, 20, 18)
PANEL_BG = BG
DIVIDER = (70, 64, 60)
WHITE = (245, 245, 245)
DIM = (160, 160, 160)
ON_TXT = (255, 160, 60)        # lighter variants of ON/OFF colors: readable on a dark background
OFF_TXT = (90, 90, 255)
GOLD = (60, 205, 255)
GREEN = (110, 225, 120)
ORANGE = (50, 150, 255)
VIDEO_COL = (200, 200, 200)
TRACK = (50, 46, 42)

_CAP = 22.0      # Hershey simplex cap height in px at scale 1.0
_FRACS = (0.23, 0.26, 0.25, 0.26)


def fmt_rate(r: float) -> Tuple[str, str]:
    if r >= 1e6:
        return "%.1f M" % (r / 1e6), "ev/s"
    if r >= 1e3:
        return ("%.0f k" % (r / 1e3) if r >= 1e5 else "%.1f k" % (r / 1e3)), "ev/s"
    return "%d" % round(r), "ev/s"


def fmt_count(n: float) -> str:
    for lim, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= lim:
            return "%.1f %s" % (n / lim, suf)
    return "%d" % n


def fmt_bw(b: float) -> str:
    for lim, suf in ((1e9, "GB/s"), (1e6, "MB/s"), (1e3, "kB/s")):
        if b >= lim:
            return "%.1f %s" % (b / lim, suf)
    return "%d B/s" % b


def fmt_pct(f: float) -> str:
    p = f * 100.0
    if p >= 10 or p == 0:
        return "%d %%" % round(p)
    if p < 0.1:
        return "<0.1 %"
    return "%.1f %%" % p


def _text(img, s, x, y, maxw, cap, color, bold=1.0, min_cap=6.0):
    """Draw ``s`` with baseline y, cap height ~cap px, shrunk to fit maxw. Returns drawn width."""
    if cap < min_cap or maxw < 4:
        return 0
    scale = cap / _CAP
    th = max(1, int(round(scale * 1.5 * bold)))
    (tw, _), _ = cv2.getTextSize(s, FONT, scale, th)
    if tw > maxw:
        scale *= maxw / tw
        if scale * _CAP < min_cap:
            return 0
        th = max(1, int(round(scale * 1.5 * bold)))
        (tw, _), _ = cv2.getTextSize(s, FONT, scale, th)
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, th, cv2.LINE_AA if th < 6 else cv2.LINE_8)
    return tw


def _text_w(s, cap, bold=1.0):
    scale = cap / _CAP
    th = max(1, int(round(scale * 1.5 * bold)))
    return cv2.getTextSize(s, FONT, scale, th)[0][0]


class StatsPanel:
    def __init__(self, cfg):
        self.cfg = cfg
        self._bg = None             # cached background (memcpy is much faster than fill)

    # ---------------------------------------------------------------- render
    def render(self, tracker: StatsTracker, out: np.ndarray) -> None:
        h, w = out.shape[:2]
        if self._bg is None or self._bg.shape != out.shape:
            self._bg = np.empty_like(out)
            self._bg[:] = BG
        np.copyto(out, self._bg)
        u = h / 380.0
        xs = [0]
        for f in _FRACS:
            xs.append(xs[-1] + int(round(f * w)))
        xs[-1] = w
        for i, draw in enumerate((self._sec_rate, self._sec_spark, self._sec_bw, self._sec_facts)):
            x0, x1 = xs[i], xs[i + 1]
            if i:
                cv2.line(out, (x0, int(10 * u)), (x0, h - int(10 * u)), DIVIDER, max(1, int(2 * u)))
            pad = int(round(18 * u))
            draw(out, tracker, x0 + pad, x1 - x0 - 2 * pad, h, u)

    # ------------------------------------------------------------ section 1
    def _sec_rate(self, img, t, x, aw, h, u):
        y = int(14 * u)
        y += int(18 * u)
        _text(img, "EVENT RATE", x, y, aw, 18 * u, DIM)
        y += int(16 * u) + int(100 * u)
        num, unit = fmt_rate(t.rate_total)
        unit_cap = 34 * u
        uw = _text_w(unit, unit_cap) + int(12 * u)
        nw = _text(img, num, x, y, aw - uw, 100 * u, WHITE, bold=1.3)
        _text(img, unit, x + nw + int(12 * u), y, aw - nw - int(12 * u), unit_cap, DIM)
        y += int(20 * u) + int(32 * u)
        half = aw // 2
        n_on, _ = fmt_rate(t.rate_on)
        n_off, _ = fmt_rate(t.rate_off)
        _text(img, "ON  " + n_on, x, y, half - int(8 * u), 32 * u, ON_TXT)
        _text(img, "OFF  " + n_off, x + half, y, half, 32 * u, OFF_TXT)
        y += int(30 * u) + int(30 * u)
        rn, _ = fmt_rate(t.peak_rate)
        _text(img, "wave record: %s ev/s" % rn, x, y, aw, 30 * u, GOLD)
        y += int(12 * u) + int(18 * u)
        _text(img, "since start: %s events   [h] reset record" % fmt_count(t.total_events),
              x, y, aw, 17 * u, DIM)

    # ------------------------------------------------------------ section 2
    def _sec_spark(self, img, t, x, aw, h, u):
        y = int(14 * u) + int(18 * u)
        ow = _text_w("OFF", 18 * u, 1.3)
        nw = _text_w("ON", 18 * u, 1.3)
        gap = int(14 * u)
        _text(img, "OFF", x + aw - ow, y, ow + 4, 18 * u, OFF_TXT, bold=1.3)
        _text(img, "ON", x + aw - ow - gap - nw, y, nw + 4, 18 * u, ON_TXT, bold=1.3)
        _text(img, "EVENTS / s, LAST %d s" % round(t.history_s), x, y,
              aw - ow - nw - 2 * gap, 18 * u, DIM)
        top = y + int(18 * u)
        bot = h - int(14 * u) - int(20 * u)
        if bot - top < 10:
            return
        # frame + grid
        cv2.rectangle(img, (x, top), (x + aw, bot), TRACK, 1)
        cv2.line(img, (x, bot), (x + aw, bot), DIVIDER, 1)
        tr, on, off = t.history()
        vmax = 1.0
        if len(tr):
            vmax = max(1.0, float(on.max()), float(off.max())) * 1.05
        ph = bot - top - int(4 * u)
        if len(tr) >= 2:
            step = max(1, len(tr) // max(aw, 1))      # at most ~1 point per pixel column
            tr, on, off = tr[::step], on[::step], off[::step]
            px = x + (tr / t.history_s + 1.0) * aw
            for vals, col in ((off, OFF_TXT), (on, ON_TXT)):
                py = bot - vals / vmax * ph
                pts = np.stack([px, py], axis=1).round().astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], False, col, max(2, int(3 * u)), cv2.LINE_8)
        mn, _ = fmt_rate(vmax / 1.05)
        _text(img, "max " + mn + " ev/s", x + int(6 * u), top + int(20 * u), aw - 12 * u, 20 * u, WHITE)
        yb = h - int(14 * u)
        _text(img, "-%d s" % round(t.history_s), x, yb, aw // 3, 16 * u, DIM)
        nwid = _text_w("now", 16 * u)
        _text(img, "now", x + aw - nwid, yb, nwid + 4, 16 * u, DIM)

    # ------------------------------------------------------------ section 3
    def _sec_bw(self, img, t, x, aw, h, u):
        y = int(14 * u) + int(18 * u)
        _text(img, "DATA RATE: VIDEO vs EVENTS", x, y, aw, 18 * u, DIM)
        y += int(16 * u)
        top = max(t.frame_bw, t.event_bw, 1.0)
        rows = (
            ("video (8-bit gray, %d fps)" % round(t.cam_fps), t.frame_bw, VIDEO_COL, None),
            ("events", t.event_bw, None, True),
        )
        barh = max(3, int(22 * u))
        for label, bw, col, is_ev in rows:
            y += int(20 * u)
            _text(img, label, x, y, aw, 20 * u, WHITE)
            y += int(16 * u) + int(38 * u)
            _text(img, fmt_bw(bw), x, y, aw, 38 * u, VIDEO_COL if not is_ev else WHITE, bold=1.2)
            y += int(6 * u)
            cv2.rectangle(img, (x, y), (x + aw, y + barh), TRACK, -1)
            L = bw / top * aw
            L = int(round(max(L, 3))) if bw > 0 else 0
            if is_ev:
                tot = max(t.rate_total, 1e-9)
                lon = int(round(L * t.rate_on / tot))
                cv2.rectangle(img, (x, y), (x + lon, y + barh), ON_TXT, -1)
                if L > lon:
                    cv2.rectangle(img, (x + lon, y), (x + L, y + barh), OFF_TXT, -1)
            elif L:
                cv2.rectangle(img, (x, y), (x + L, y + barh), col, -1)
            y += barh + int(14 * u)
        y += int(26 * u)
        if t.ratio >= 1.0:
            _text(img, "lots of motion: more data than video!", x, y, aw, 28 * u, ORANGE, bold=1.2)
        else:
            _text(img, "events = %s of video" % fmt_pct(t.ratio), x, y, aw, 34 * u, GREEN, bold=1.2)
        y += int(8 * u) + int(16 * u)
        _text(img, "event = %d B (x,y,p,t); real formats ~2-4 B" % BYTES_PER_EVENT, x, y, aw, 16 * u, DIM)

    # ------------------------------------------------------------ section 4
    def _sec_facts(self, img, t, x, aw, h, u):
        y = int(14 * u) + int(18 * u)
        _text(img, "WHY EVENTS?", x, y, aw, 18 * u, DIM)
        y += int(14 * u) + int(34 * u)
        _text(img, "active pixels: " + fmt_pct(t.active_frac), x, y, aw, 34 * u, WHITE, bold=1.2)
        y += int(24 * u) + int(28 * u)
        _text(img, "frame camera saturated: " + fmt_pct(t.sat_frac), x, y, aw, 28 * u,
              ORANGE if t.sat_frac > 0.1 else WHITE, bold=1.1)
        y += int(8 * u) + int(18 * u)
        _text(img, "(frame ~60 dB vs event pixel >120 dB)", x, y, aw, 18 * u, DIM)
        y += int(22 * u) + int(22 * u)
        ft = 1000.0 / t.cam_fps if t.cam_fps > 0 else 0.0
        _text(img, "time resolution:", x, y, aw, 22 * u, WHITE, bold=1.1)
        y += int(8 * u) + int(18 * u)
        _text(img, "frame %.0f ms | real event camera ~1 us" % ft, x, y, aw, 18 * u, GREEN)
        y += int(7 * u) + int(18 * u)
        _text(img, "this demo: limited by webcam (interpolated)", x, y, aw, 18 * u, DIM)
