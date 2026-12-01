"""Headless tests of evsim.stats. Run: python tests/test_stats.py"""
import os
import sys
import time
import traceback

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evsim import SimConfig, EVENT_DTYPE  # noqa: E402
from evsim.stats import StatsTracker, StatsPanel, BYTES_PER_EVENT, BG  # noqa: E402
from evsim.views.base import FrameContext  # noqa: E402

PREVIEW_DIR = (r"C:\Users\gottwald\AppData\Local\Temp\claude\493f72ed546a75f4"
               r"\39fedda5-48fc-46c6-a129-9c0cdb3cfda3\scratchpad\previews")
W, H = 640, 480
DT = 33_333


def mk_events(n, rng, w=W, h=H, n_on=None, t0=0):
    ev = np.zeros(n, dtype=EVENT_DTYPE)
    ev["x"] = rng.integers(0, w, n)
    ev["y"] = rng.integers(0, h, n)
    n_on = n // 2 if n_on is None else n_on
    ev["p"] = -1
    ev["p"][:n_on] = 1
    ev["t"] = t0 + np.sort(rng.integers(0, DT, n))
    return ev


def ctx_of(cfg, ev, gray=None, t=0, dt=DT, frozen=False):
    if gray is None:
        gray = np.full((H, W), 128, np.uint8)
    return FrameContext(cfg=cfg, gray=gray, events=ev, t_us=t, dt_us=dt, ring=None, sensor=None,
                        frozen=frozen, new_data=not frozen)


def test_rates_and_bandwidth():
    cfg = SimConfig()
    tr = StatsTracker(cfg)
    rng = np.random.default_rng(0)
    ev = mk_events(30000, rng, n_on=20000)
    tr.update(ctx_of(cfg, ev, t=DT), 30.0, 60.0)
    exp_on, exp_off = 20000 / (DT * 1e-6), 10000 / (DT * 1e-6)
    assert abs(tr.rate_on - exp_on) < 1e-6 * exp_on, tr.rate_on
    assert abs(tr.rate_off - exp_off) < 1e-6 * exp_off
    assert abs(tr.rate_total - (exp_on + exp_off)) < 1
    assert tr.total_events == 30000
    assert tr.frame_bw == W * H * 30.0
    assert abs(tr.event_bw - tr.rate_total * BYTES_PER_EVENT) < 1e-3
    assert abs(tr.ratio - tr.event_bw / tr.frame_bw) < 1e-12
    # constant input keeps the smoothed rate
    for k in range(2, 10):
        tr.update(ctx_of(cfg, ev, t=k * DT), 30.0, 60.0)
    assert abs(tr.rate_total - (exp_on + exp_off)) < 1e-3 * exp_on
    assert tr.total_events == 30000 * 9
    # smoothing: rate drops gradually to zero when events stop
    tr.update(ctx_of(cfg, ev[:0], t=11 * DT), 30.0, 60.0)
    assert 0 < tr.rate_total < exp_on + exp_off
    for k in range(12, 80):
        tr.update(ctx_of(cfg, ev[:0], t=k * DT), 30.0, 60.0)
    assert tr.rate_total < 1e-2 * (exp_on + exp_off)
    print("PASS rates / totals / bandwidth")


def test_peak_and_reset():
    cfg = SimConfig()
    tr = StatsTracker(cfg)
    rng = np.random.default_rng(1)
    for k, n in enumerate([100, 5000, 20000, 20000, 1000, 10]):
        tr.update(ctx_of(cfg, mk_events(n, rng), t=(k + 1) * DT), 30.0, 60.0)
    peak = tr.peak_rate
    assert peak >= tr.rate_total and peak > 0
    assert 0.3 * 20000 / (DT * 1e-6) < peak <= 20000 / (DT * 1e-6) + 1e-6, peak
    tr.reset_peak()
    assert tr.peak_rate == 0.0 and tr.total_events > 0
    tr.update(ctx_of(cfg, mk_events(200, rng), t=10 * DT), 30.0, 60.0)
    assert 0 < tr.peak_rate <= tr.rate_total + 1e-9
    tr.reset()
    assert tr.peak_rate == 0 and tr.total_events == 0 and tr.rate_total == 0
    assert len(tr.history()[0]) == 0
    print("PASS peak / reset_peak / reset")


def test_active_and_saturation():
    cfg = SimConfig()
    tr = StatsTracker(cfg)
    ev = np.zeros(1000, dtype=EVENT_DTYPE)
    ev["x"] = np.arange(1000) % 100          # only 100 distinct x, y=0 -> 100 pixels
    ev["y"] = 0
    ev["p"] = 1
    tr.update(ctx_of(cfg, ev, t=DT), 30.0, 60.0)
    assert abs(tr.active_frac - 100 / (W * H)) < 1e-12, tr.active_frac
    # mask must be clean for the next slice
    ev2 = ev[:1].copy()
    tr.reset()
    tr.update(ctx_of(cfg, ev2, t=DT), 30.0, 60.0)
    assert abs(tr.active_frac - 1 / (W * H)) < 1e-12
    # saturation: 25 % black + 25 % white + rest mid
    g = np.full((H, W), 100, np.uint8)
    g[:H // 4] = 0
    g[H // 4:H // 2] = 255
    g[H // 2, :10] = 2       # boundary values count
    g[H // 2, 10:20] = 3     # not saturated
    g[H // 2, 20:30] = 253
    tr.reset()
    tr.update(ctx_of(cfg, ev[:0], gray=g, t=DT), 30.0, 60.0)
    exp = (H // 2 * W + 20) / (W * H)
    assert abs(tr.sat_frac - exp) < 1e-9, (tr.sat_frac, exp)
    assert tr.active_frac == 0.0
    print("PASS active fraction / saturation")


def test_frozen_and_history():
    cfg = SimConfig()
    tr = StatsTracker(cfg, history_s=2.0)
    rng = np.random.default_rng(2)
    for k in range(1, 100):
        tr.update(ctx_of(cfg, mk_events(1000, rng), t=k * DT), 30.0, 60.0)
    t_rel, on, off = tr.history()
    assert len(t_rel) == len(on) == len(off) > 10
    assert t_rel[-1] == 0 and t_rel[0] >= -2.0 - 1e-6 and len(t_rel) < 70
    snap = (tr.rate_on, tr.rate_off, tr.peak_rate, tr.total_events, tr.active_frac,
            tr.sat_frac, tr.ratio, len(t_rel))
    tr.update(ctx_of(cfg, mk_events(50000, rng), t=200 * DT, frozen=True), 10.0, 5.0)
    snap2 = (tr.rate_on, tr.rate_off, tr.peak_rate, tr.total_events, tr.active_frac,
             tr.sat_frac, tr.ratio, len(tr.history()[0]))
    assert snap == snap2 and tr.cam_fps == 30.0
    # dt == 0 (first frame) must not divide by zero
    tr.reset()
    tr.update(ctx_of(cfg, mk_events(10, rng), dt=0), 30.0, 60.0)
    assert tr.rate_total == 0.0
    print("PASS frozen / history window / dt=0")


def realistic_tracker(cfg, w=W, h=H):
    tr = StatsTracker(cfg)
    rng = np.random.default_rng(3)
    # waving a hand: rate ramps up, a record, then calms down; gray with some blown-out area
    g = np.clip(rng.normal(110, 40, (h, w)), 0, 255).astype(np.uint8)
    g[:h // 6] = 255
    g[-h // 12:] = 0
    prof = np.concatenate([np.full(80, 3000), np.linspace(3000, 90000, 60), np.linspace(90000, 8000, 80),
                           np.full(100, 15000) + rng.integers(-4000, 4000, 100),
                           np.linspace(15000, 60000, 40), np.linspace(60000, 20000, 60), np.full(120, 500)])
    t = 0
    for i, n in enumerate(prof.astype(int)):
        t += DT
        on_share = 0.5 + 0.25 * np.sin(i / 15)
        tr.update(ctx_of(cfg, mk_events(max(n, 0), rng, w, h, n_on=int(max(n, 0) * on_share), t0=t - DT),
                         gray=g, t=t), 30.0, 58.0)
    return tr


def test_render_sizes():
    cfg = SimConfig()
    tr = realistic_tracker(cfg)
    panel = StatsPanel(cfg)
    for (w, h) in [(2560, 380), (1920, 290), (1920, 1080 // 4), (1280, 200), (800, 120), (640, 60), (200, 40),
                   (2560, 1440 // 4), (1000, 1000)]:
        out = np.full((h, w, 3), 77, np.uint8)
        panel.render(tr, out)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
        assert not (out == 77).all(axis=2).any(), "left-over pixels at %dx%d" % (w, h)
        assert tuple(out[0, 0]) == BG
    # empty tracker and extreme values
    panel.render(StatsTracker(cfg), np.zeros((380, 2560, 3), np.uint8))
    tr.rate_on = tr.rate_off = 3e9
    tr.rate_total = 6e9
    tr.event_bw = 4.8e10
    tr.ratio = 100.0
    panel.render(tr, np.zeros((290, 1920, 3), np.uint8))
    print("PASS render fills strip at several sizes")


def test_timings():
    cfg = SimConfig()
    tr = StatsTracker(cfg)
    rng = np.random.default_rng(4)
    ev = mk_events(50000, rng)
    g = rng.integers(0, 256, (H, W), dtype=np.uint8)
    cs = [ctx_of(cfg, ev, gray=g, t=(k + 1) * DT) for k in range(200)]
    for c in cs[:20]:
        tr.update(c, 30.0, 60.0)
    t0 = time.perf_counter()
    for c in cs[20:]:
        tr.update(c, 30.0, 60.0)
    upd = (time.perf_counter() - t0) / 180 * 1e3
    panel = StatsPanel(cfg)
    res = {}
    for (w, h) in [(2560, 380), (1920, 290)]:
        out = np.zeros((h, w, 3), np.uint8)
        panel.render(tr, out)
        best = 1e9
        for _ in range(10):         # best of 10 batches: robust against scheduler noise
            t0 = time.perf_counter()
            for _ in range(20):
                panel.render(tr, out)
            best = min(best, (time.perf_counter() - t0) / 20 * 1e3)
        res[(w, h)] = best
    print("TIMING update(50k events, 640x480): %.3f ms | render 2560x380: %.2f ms | render 1920x290: %.2f ms"
          % (upd, res[(2560, 380)], res[(1920, 290)]))
    assert upd <= 1.0, upd
    assert max(res.values()) <= 3.0, res
    print("PASS timings within budget")


def test_previews():
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    cfg = SimConfig()
    tr = realistic_tracker(cfg)
    panel = StatsPanel(cfg)
    for (w, h), name in [((2560, 380), "stats_2560.png"), ((1920, 290), "stats_1920.png")]:
        out = np.zeros((h, w, 3), np.uint8)
        panel.render(tr, out)
        assert cv2.imwrite(os.path.join(PREVIEW_DIR, name), out)
    print("PASS previews written to", PREVIEW_DIR)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    ok = 0
    for fn in tests:
        try:
            fn()
            ok += 1
        except Exception:
            print("FAIL", fn.__name__)
            traceback.print_exc()
    print("%d/%d passed" % (ok, len(tests)))
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
