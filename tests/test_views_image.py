"""Tests of the image-type views (events decay, time surface, reconstruction).

Run: python tests/test_views_image.py
"""
import math
import os
import sys
import time
import traceback

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from evsim import SimConfig, EVENT_DTYPE  # noqa: E402
from evsim.sensor import EventSensor  # noqa: E402
from evsim.views.base import FrameContext  # noqa: E402
from evsim.views.events_decay import EventsDecayView  # noqa: E402
from evsim.views.time_surface import TimeSurfaceView  # noqa: E402
from evsim.views.reconstruction import ReconstructionView  # noqa: E402

PREVIEW_DIR = (r"C:\Users\gottwald\AppData\Local\Temp\claude\493f72ed546a75f4"
               r"\39fedda5-48fc-46c6-a129-9c0cdb3cfda3\scratchpad\previews")
T0 = 1_000_000
DT = 16_667
W, H = 640, 480


def mk_events(pts):
    """pts: list of (t, x, y, p)."""
    ev = np.zeros(len(pts), dtype=EVENT_DTYPE)
    for i, (t, x, y, p) in enumerate(pts):
        ev[i] = (t, x, y, p)
    return ev


def mk_ctx(cfg, events, t_us, dt_us, h=48, w=64, frozen=False):
    return FrameContext(cfg=cfg, gray=np.zeros((h, w), np.uint8), events=events, t_us=t_us,
                        dt_us=dt_us, ring=None, sensor=None, frozen=frozen, new_data=not frozen)


def empty():
    return np.zeros(0, dtype=EVENT_DTYPE)


def panel(h=96, w=128):
    return np.zeros((h, w, 3), np.uint8)


def step(view, ctx, active=True):
    view.update(ctx, active)
    p = panel()
    view.render(ctx, p)
    return p


# ------------------------------------------------------------------ events decay
def test_events_static_black():
    v = EventsDecayView(SimConfig())
    for k in range(5):
        p = step(v, mk_ctx(SimConfig(), empty(), T0 + k * DT, DT if k else 0))
    assert p.max() == 0


def test_events_on_blue_off_red():
    cfg = SimConfig()
    v = EventsDecayView(cfg)
    step(v, mk_ctx(cfg, empty(), T0, 0))
    ctx = mk_ctx(cfg, mk_events([(T0 + 5, 10, 20, 1), (T0 + 6, 40, 30, -1)]), T0 + DT, DT)
    step(v, ctx)
    b, g, r = v._img[20, 10]
    assert b > 150 and g == 0 and r == 0, (b, g, r)
    b, g, r = v._img[30, 40]
    assert r > 150 and g == 0 and b == 0, (b, g, r)
    assert v._img[0, 0].sum() == 0
    assert v.geometry is not None


def test_events_decay_half_life():
    cfg = SimConfig()
    v = EventsDecayView(cfg)
    assert v.param_text() == "trails 30 ms"
    v.adjust(1)  # 100 ms
    assert v.param_text() == "trails 100 ms"
    step(v, mk_ctx(cfg, empty(), T0, 0))
    step(v, mk_ctx(cfg, mk_events([(T0, 3, 3, 1)]), T0 + DT, DT))
    a0 = float(v._acc_on[3, 3])
    assert abs(a0 - 1.0) < 1e-6
    dt = int(round(100_000 * math.log(2)))
    step(v, mk_ctx(cfg, empty(), T0 + DT + dt, dt))
    assert abs(float(v._acc_on[3, 3]) - 0.5) < 1e-3, v._acc_on[3, 3]


def test_events_tau_zero_only_this_slice():
    cfg = SimConfig()
    v = EventsDecayView(cfg)
    for _ in range(5):
        v.adjust(-1)
    assert v.param_text() == "trails off"
    step(v, mk_ctx(cfg, mk_events([(T0, 3, 3, 1)]), T0 + DT, DT))
    assert v._acc_on[3, 3] == 1
    step(v, mk_ctx(cfg, empty(), T0 + 2 * DT, DT))
    assert v._acc_on.sum() == 0


def test_events_reset_shape_frozen_inactive():
    cfg = SimConfig()
    v = EventsDecayView(cfg)
    step(v, mk_ctx(cfg, mk_events([(T0, 3, 3, 1)]), T0 + DT, DT))
    before = v._acc_on.copy()
    step(v, mk_ctx(cfg, empty(), T0 + 5 * DT, 4 * DT, frozen=True))
    assert np.array_equal(before, v._acc_on), "frozen must keep state"
    v.reset()
    assert v._acc_on.sum() == 0
    step(v, mk_ctx(cfg, mk_events([(T0, 3, 3, 1)]), T0 + DT, DT))
    v.update(mk_ctx(cfg, mk_events([(T0, 4, 4, 1)]), T0 + DT, DT), False)  # inactive: ignored
    v.on_activate(None)
    assert v._acc_on.sum() == 0
    step(v, mk_ctx(cfg, mk_events([(T0, 3, 3, 1)]), T0 + DT, DT, h=30, w=40))
    assert v._img.shape == (30, 40, 3) and v._acc_on[3, 3] == 1


# ------------------------------------------------------------------ time surface
def test_ts_newest_brightest_and_black_bg():
    cfg = SimConfig()
    v = TimeSurfaceView(cfg)
    t = T0 + DT
    ev = mk_events([(t - 50_000, 5, 5, 1), (t - 20_000, 10, 5, -1), (t - 1_000, 15, 5, 1)])
    step(v, mk_ctx(cfg, ev, t, DT))
    assert v._img[0, 0].sum() == 0
    # TURBO value ordering: newest pixel maps to LUT index near 255, older lower
    idx = {}
    for x in (5, 10, 15):
        px = v._img[5, x]
        idx[x] = int(np.argmin(np.abs(v._lut.astype(int) - px.astype(int)).sum(1)))
    assert idx[15] > idx[10] > idx[5] > 0, idx
    assert idx[15] > 240
    # long after: everything black again
    step(v, mk_ctx(cfg, empty(), t + 3_000_000, DT))
    assert v._img.sum() == 0


def test_ts_updates_when_inactive_reset_shape_frozen():
    cfg = SimConfig()
    v = TimeSurfaceView(cfg)
    t = T0 + DT
    v.update(mk_ctx(cfg, mk_events([(t, 7, 7, 1)]), t, DT), False)
    assert v._ts[7, 7] == t
    v.update(mk_ctx(cfg, mk_events([(t + 5, 8, 8, 1)]), t + DT, DT, frozen=True), True)
    assert v._ts[8, 8] < 0, "frozen must not stamp"
    v.reset()
    assert (v._ts < 0).all()
    v.update(mk_ctx(cfg, empty(), t, DT, h=30, w=40), True)
    assert v._ts.shape == (30, 40)
    assert [v.param_text()] == ["memory 100 ms"]
    v.adjust(1)
    assert v.param_text() == "memory 300 ms"


# ------------------------------------------------------------------ reconstruction
def test_rec_sum_and_polarity():
    cfg = SimConfig()
    v = ReconstructionView(cfg)
    v.adjust(2)
    v.adjust(0)
    assert v.param_text() == "memory 10 s"
    # first frame dt=0 => no leak
    ev = mk_events([(T0, 4, 4, 1)] * 3 + [(T0, 6, 6, -1)])
    step(v, mk_ctx(cfg, ev, T0, 0))
    assert abs(v.rec[4, 4] - 3 * cfg.c_on) < 1e-6, v.rec[4, 4]
    assert abs(v.rec[6, 6] + cfg.c_off) < 1e-6
    p = step(v, mk_ctx(cfg, empty(), T0, 0))
    assert v._gray[4, 4] > 127 + 20 and v._gray[6, 6] < 127 - 20 and 120 <= v._gray[0, 0] <= 135
    assert p.shape == (96, 128, 3)


def test_rec_leak_reset_shape_frozen():
    cfg = SimConfig()
    v = ReconstructionView(cfg)  # 1 s default
    step(v, mk_ctx(cfg, mk_events([(T0, 4, 4, 1)]), T0, 0))
    step(v, mk_ctx(cfg, empty(), T0 + 1_000_000, 1_000_000))
    assert abs(v.rec[4, 4] - cfg.c_on * math.exp(-1)) < 1e-5
    before = v.rec.copy()
    step(v, mk_ctx(cfg, mk_events([(T0, 9, 9, 1)]), T0 + 2_000_000, 1_000_000, frozen=True))
    assert np.array_equal(before, v.rec)
    v.reset()
    assert v.rec.sum() == 0
    step(v, mk_ctx(cfg, empty(), T0, 0, h=30, w=40))
    assert v.rec.shape == (30, 40) and v._img.shape == (30, 40, 3)


# ------------------------------------------------------------------ realistic data / timing
def scene_frames(n):
    from bench_perf import make_frames, make_moderate
    return make_frames(n), make_moderate(n)


def run_sequence(frames, views, cfg, panel_shape, n_warm=5):
    sensor = EventSensor(cfg)
    out = np.zeros(panel_shape + (3,), np.uint8)
    t_upd, t_ren, n_ev = [], [], []
    prev = None
    for k, f in enumerate(frames):
        t_us = T0 + k * DT
        ev = sensor.process_frame(f, t_us)
        ctx = FrameContext(cfg=cfg, gray=f, events=ev, t_us=t_us, dt_us=0 if prev is None else t_us - prev,
                           ring=None, sensor=sensor)
        prev = t_us
        for v in views:
            a = time.perf_counter()
            v.update(ctx, True)
            b = time.perf_counter()
            v.render(ctx, out)
            c = time.perf_counter()
            if k >= n_warm:
                t_upd.append(((v.key), b - a))
                t_ren.append(((v.key), c - b))
        if k >= n_warm:
            n_ev.append(len(ev))
    return out, t_upd, t_ren, n_ev


def test_timing_and_previews():
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    cfg = SimConfig()
    heavy, moderate = scene_frames(40)
    names = {"e": "events_decay", "t": "time_surface", "i": "reconstruction"}
    # heavy = pathological ~450k events/frame; realistic scenes are ~10x cheaper
    limits_ms = {"update": 6.0, "render": 8.0}
    # previews from the moderate scene (one view at a time -> own panel image)
    for cls in (EventsDecayView, TimeSurfaceView, ReconstructionView):
        v = cls(cfg)
        out, _, _, _ = run_sequence(moderate[:32], [v], cfg, (960, 1280))
        cv2.imwrite(os.path.join(PREVIEW_DIR, names[v.key] + ".png"), out)
    # timing: heavy scene (~50k events/frame wanted), 1280x960 panel
    views = [EventsDecayView(cfg), TimeSurfaceView(cfg), ReconstructionView(cfg)]
    for fr, label in ((moderate, "moderate"), (heavy, "heavy")):
        _, tu, tr, ne = run_sequence(fr, views, cfg, (960, 1280))
        print(f"      scene {label}: mean {np.mean(ne):,.0f} events/frame")
        for v in views:
            u = np.array([t for k, t in tu if k == v.key]) * 1e3
            r = np.array([t for k, t in tr if k == v.key]) * 1e3
            print(f"      {v.name:<26} update {u.mean():5.2f} ms (max {u.max():5.2f})  "
                  f"render {r.mean():5.2f} ms (max {r.max():5.2f})")
            if label == "heavy":
                assert u.mean() < limits_ms["update"] and r.mean() < limits_ms["render"]
    for n in names.values():
        assert os.path.getsize(os.path.join(PREVIEW_DIR, n + ".png")) > 1000


# ------------------------------------------------------------------ runner
def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
            ok += 1
        except Exception:
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{ok}/{len(tests)} passed")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
