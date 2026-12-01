"""Headless tests of evsim.views.pixel_scope. Run: python tests/test_pixel_scope.py"""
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
from evsim.sensor import EventSensor  # noqa: E402
from evsim.views.base import FrameContext  # noqa: E402
from evsim.views.pixel_scope import PixelScopeView  # noqa: E402

T0 = 1_000_000
DT = 16_667
W, H = 64, 48
BASE = float(np.log(100.0))
PREVIEW = (r"C:\Users\gottwald\AppData\Local\Temp\claude\493f72ed546a75f4\39fedda5-48fc-46c6-a129-9c0cdb3cfda3"
           r"\scratchpad\previews\pixel_scope.png")

_results = []


def test(fn):
    try:
        fn()
        print("PASS", fn.__name__)
        _results.append(True)
    except Exception:
        print("FAIL", fn.__name__)
        traceback.print_exc()
        _results.append(False)
    return fn


def pixel_profile(k):
    """L offset of the watched pixel at frame k: up 0.55, down 0.45, up 0.3."""
    return float(np.interp(k, [0, 10, 20, 30, 40, 50, 60, 70, 80, 120],
                           [0, 0, 0.55, 0.55, 0.10, 0.10, 0.40, 0.40, 0.40, 0.40]))


class Rig:
    def __init__(self, cfg=None, w=W, h=H, selected=(10, 7)):
        self.cfg = cfg or SimConfig.ideal()
        self.sensor = EventSensor(self.cfg)
        self.view = PixelScopeView(self.cfg)
        self.w, self.h = w, h
        self.selected = selected
        self.k = 0
        self.all_events = []
        gray = np.zeros((h, w), np.uint8)
        self.gray = gray

    def L_frame(self, k):
        L = np.full((self.h, self.w), BASE, np.float32)
        sx, sy = self.selected if self.selected else (self.w // 2, self.h // 2)
        L[sy, sx] += pixel_profile(k)
        L[sy + 1, sx + 1] += 0.5 * pixel_profile(k + 7)   # neighbour with other events
        return L

    def step(self, frozen=False, L=None):
        t = T0 + self.k * DT
        if L is None:
            L = self.L_frame(self.k)
        ev = self.sensor.process_log(L, t)
        if frozen:
            ev = ev[:0]
        self.all_events.append(ev)
        ctx = FrameContext(self.cfg, self.gray, ev, t, DT, None, self.sensor, frozen=frozen,
                           selected_pixel=self.selected, new_data=not frozen)
        self.view.update(ctx, True)
        self.k += 1
        return ctx


def test_history_and_events():
    r = Rig()
    for _ in range(90):
        ctx = r.step()
    v = r.view
    assert v._n == 90, v._n
    ts, Ls, Rs = v._samples()
    assert np.all(np.diff(ts) == DT)
    sx, sy = r.selected
    assert abs(Ls[-1] - (BASE + pixel_profile(89))) < 1e-5
    ev_all = np.concatenate(r.all_events)
    mine = ev_all[(ev_all["x"] == sx) & (ev_all["y"] == sy)]
    assert len(mine) > 0 and len(ev_all) > len(mine)   # neighbour also fired
    ets, eps = v._events()
    assert len(ets) == len(mine) and np.array_equal(ets, mine["t"]) and np.array_equal(eps, mine["p"])
    n_on, n_off = int((eps > 0).sum()), int((eps < 0).sum())
    assert (n_on, n_off) == (3 + 0, 1) or n_on >= 2 and n_off >= 1, (n_on, n_off)


def test_ref_matches_event_count():
    r = Rig()
    for _ in range(90):
        r.step()
    v = r.view
    ts, Ls, Rs = v._samples()
    ets, eps = v._events()
    C = r.cfg.c_on
    expect = Rs[0] + C * (int((eps > 0).sum()) - int((eps < 0).sum()))
    assert abs(Rs[-1] - expect) < 1e-4, (Rs[-1], expect)
    # ref only ever moves in steps of C
    d = np.diff(Rs)
    steps = np.round(d / C)
    assert np.allclose(d, steps * C, atol=1e-4)


def test_selection_change_clears():
    r = Rig()
    for _ in range(30):
        r.step()
    assert r.view._n == 30 and r.view._en > 0
    r.selected = (20, 20)
    r.step()
    assert r.view._n == 1, r.view._n
    assert r.view._pix == (20, 20)
    r.view.reset()
    assert r.view._n == 0 and r.view._en == 0


def test_frozen_no_append():
    r = Rig()
    for _ in range(10):
        r.step()
    n = r.view._n
    for _ in range(5):
        r.step(frozen=True)
    assert r.view._n == n
    r.step()
    assert r.view._n == n + 1


def test_uninitialised_sensor_and_none_selection():
    cfg = SimConfig.ideal()
    s = EventSensor(cfg)
    v = PixelScopeView(cfg)
    ctx = FrameContext(cfg, np.zeros((H, W), np.uint8), np.empty(0, EVENT_DTYPE), T0, 0, None, s)
    v.update(ctx, False)
    assert v._n == 0
    out = np.zeros((480, 640, 3), np.uint8)
    v.render(ctx, out)
    assert out.any()                       # "waiting" text
    r = Rig(selected=None)
    for _ in range(5):
        r.step()
    assert r.view._pix == (W // 2, H // 2)
    r2 = Rig(selected=(999, -5))
    r2.step(L=np.full((H, W), BASE, np.float32))
    assert r2.view._pix == (W - 1, 0)


def test_render_fills_panel():
    r = Rig()
    out = np.zeros((960, 1280, 3), np.uint8)
    r.view.render(None, out)               # empty history: must not touch ctx
    assert out.any()
    for _ in range(120):
        ctx = r.step()
    for _ in range(3):
        for adj in (-1, 1, 1, 1):
            r.view.adjust(adj)
            out[:] = 77                    # garbage: render must overwrite everything
            r.view.render(ctx, out)
            out2 = np.full_like(out, 200)
            r.view.render(ctx, out2)
            assert np.array_equal(out, out2), "panel not fully overwritten"
    assert r.view.param_text() == "10 s"
    r.view.adjust(-1)
    r.view.adjust(-1)
    r.view.adjust(-1)
    assert r.view.param_text() == "1 s"
    out2 = np.zeros((300, 400, 3), np.uint8)       # tiny panel
    r.view.render(ctx, out2)
    r.view.reset()
    r.view.render(ctx, out)


def test_timing():
    cfg = SimConfig.ideal()
    r = Rig(cfg, w=640, h=480, selected=(300, 200))
    r.gray = (np.random.default_rng(0).random((480, 640)) * 255).astype(np.uint8)
    for _ in range(3):
        r.step(L=np.full((480, 640), BASE, np.float32))
    rng = np.random.default_rng(1)
    n = 500_000
    ev = np.empty(n, EVENT_DTYPE)
    ev["t"] = np.sort(rng.integers(T0, T0 + DT, n))
    ev["x"] = rng.integers(0, 640, n)
    ev["y"] = rng.integers(0, 480, n)
    ev["p"] = rng.choice(np.array([-1, 1], np.int8), n)
    ctx = FrameContext(cfg, r.gray, ev, T0 + 10 * DT, DT, None, r.sensor, selected_pixel=(300, 200))
    r.view.update(ctx, True)
    ts = []
    for i in range(20):
        ctx.t_us += DT
        t = time.perf_counter()
        r.view.update(ctx, i % 2 == 0)
        ts.append(time.perf_counter() - t)
    upd = 1e3 * np.median(ts)
    # full history
    r2 = Rig(cfg, w=64, h=48)
    for _ in range(600):
        c2 = r2.step()
    r2.view.adjust(1)
    out = np.zeros((960, 1280, 3), np.uint8)
    r2.view.render(c2, out)
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        r2.view.render(c2, out)
        ts.append(time.perf_counter() - t)
    ren = 1e3 * np.median(ts)
    print("  update (500k events): %.2f ms   render (1280x960, 10 s window): %.2f ms" % (upd, ren))
    assert upd < 5.0 and ren < 8.0


def test_preview_png():
    cfg = SimConfig.ideal(lowpass_enabled=True)
    rng = np.random.default_rng(3)
    w, h = 640, 480
    base = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 8)
    base = (60 + 140 * (base - base.min()) / (base.max() - base.min())).astype(np.uint8)
    sel = (320, 240)
    sensor = EventSensor(cfg)
    view = PixelScopeView(cfg)
    ctx = None
    frames = 150
    for k in range(frames):
        t = T0 + k * DT
        g = base.copy()
        # bright / dark patch passing over the selected pixel in a few steps
        level = 0
        if 30 <= k < 55:
            level = 90
        elif 55 <= k < 80:
            level = -55
        elif 100 <= k < 125:
            level = 60
        cv2.circle(g, sel, 22, int(np.clip(130 + level, 0, 255)), -1)
        cv2.circle(g, sel, 22, 0, 2)
        g = cv2.GaussianBlur(g, (0, 0), 1.2)
        from evsim.sensor import linlog
        ev = sensor.process_log(linlog(g), t)
        ctx = FrameContext(cfg, g, ev, t, DT, None, sensor, selected_pixel=sel)
        view.update(ctx, True)
    out = np.zeros((960, 1280, 3), np.uint8)
    view.render(ctx, out)
    os.makedirs(os.path.dirname(PREVIEW), exist_ok=True)
    assert cv2.imwrite(PREVIEW, out)
    _, eps = view._events()
    print("  preview: %s  (events in view: %d)" % (PREVIEW, len(eps)))
    assert len(eps) >= 3


if __name__ == "__main__":
    for f in (test_history_and_events, test_ref_matches_event_count, test_selection_change_clears,
              test_frozen_no_append, test_uninitialised_sensor_and_none_selection,
              test_render_fills_panel, test_timing, test_preview_png):
        test(f)
    print("%d/%d passed" % (sum(_results), len(_results)))
    sys.exit(0 if all(_results) else 1)
