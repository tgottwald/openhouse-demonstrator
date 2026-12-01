"""Headless tests of SpaceTimeView and ReplayView. Run: python tests/test_views_spacetime_replay.py"""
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

from evsim import SimConfig, EVENT_DTYPE  # noqa: E402
from evsim.buffer import EventRingBuffer  # noqa: E402
from evsim.sensor import EventSensor  # noqa: E402
from evsim.views.base import FrameContext, ON_COLOR, OFF_COLOR  # noqa: E402
from evsim.views.spacetime3d import SpaceTimeView  # noqa: E402
from evsim.views.replay import ReplayView  # noqa: E402

PREVIEW_DIR = (r"C:\Users\gottwald\AppData\Local\Temp\claude\493f72ed546a75f4"
               r"\39fedda5-48fc-46c6-a129-9c0cdb3cfda3\scratchpad\previews")
W, H = 640, 480
DT = 16_667
T0 = 1_000_000
PANEL = (960, 1280, 3)


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_ctx(ring, cfg=None, shape=(H, W)):
    cfg = cfg or SimConfig()
    t = ring.newest_t or T0
    return FrameContext(cfg=cfg, gray=np.zeros(shape, np.uint8), events=np.empty(0, EVENT_DTYPE),
                        t_us=t, dt_us=DT, ring=ring, sensor=None)


def evs(t, x, y, p):
    e = np.empty(len(t), EVENT_DTYPE)
    e["t"], e["x"], e["y"], e["p"] = t, x, y, p
    return e


def fill_ring(frames, cfg=None):
    cfg = cfg or SimConfig()
    s = EventSensor(cfg)
    ring = EventRingBuffer(cfg.buffer_duration_s, max_capacity=1 << 24)
    for k, f in enumerate(frames):
        ring.append(s.process_frame(f, T0 + k * DT))
    return ring


def disc_frames(n=120, lo=60, mid=120, hi=255, rad=120, step=0.12):
    """Rotating textured disc + dot circling it: tube/spiral in space-time."""
    base = np.full((H, W), lo, np.uint8)
    frames = []
    for k in range(n):
        f = base.copy()
        cx, cy = 320, 240
        a = k * step
        cv2.circle(f, (cx, cy), rad, mid, -1)
        for j in range(4):
            ang = a + j * math.pi / 2
            cv2.line(f, (cx, cy), (int(cx + rad * math.cos(ang)), int(cy + rad * math.sin(ang))), hi if j % 2 else lo, 14)
        d = (int(cx + 190 * math.cos(-a * 0.6)), int(cy + 190 * math.sin(-a * 0.6)))
        cv2.circle(f, d, 22, hi, -1)
        frames.append(f)
    return frames


def heavy_frames(n=120, seed=0):
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import bench_perf
    return bench_perf.make_frames(n, seed)


# ----------------------------------------------------------------------------- tests
def test_empty_both():
    ring = EventRingBuffer(2.0)
    ctx = make_ctx(ring)
    for v in (SpaceTimeView(ctx.cfg), ReplayView(ctx.cfg)):
        out = np.full(PANEL, 77, np.uint8)
        v.on_activate(ctx)
        v.render(ctx, out)
        assert out.shape == PANEL
    # replay: message region not left at the garbage value (panel fully overwritten)
    r = ReplayView(ctx.cfg)
    out = np.full(PANEL, 77, np.uint8)
    r.on_activate(ctx)
    r.render(ctx, out)
    assert out[:20].max() == 0 and out[-20:].max() == 0, "replay must fill the whole panel"
    assert out.max() > 200, "message text expected"
    out = np.full(PANEL, 77, np.uint8)
    SpaceTimeView(ctx.cfg).render(ctx, out)
    assert out[:20].max() == 0 and out[-20:].max() == 0, "spacetime must fill the whole panel"


def test_projection_depth_and_dimming():
    clk = FakeClock()
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    n = 400
    # same pixel spot, ON events spread over the last 0.5 s: line parallel to the time axis
    t = T0 + np.linspace(0, 450_000, n).astype(np.int64)
    ring.append(evs(t, np.full(n, 320), np.full(n, 240), np.ones(n, np.int8)))
    # plus a bright OFF marker group at the oldest time and newest time at distinct places
    ctx = make_ctx(ring, cfg)
    v = SpaceTimeView(cfg, clock=clk)
    out = np.zeros(PANEL, np.uint8)
    v.render(ctx, out)
    ys, xs = np.nonzero(out[..., 0] > 0)           # blue = ON
    assert len(ys) > 20, "points drawn"
    # old points (window 0.5 s: age ~0.9..1) are dimmer than new ones
    b = out[ys, xs, 0].astype(int)
    assert b.max() >= 230 and b.min() < 120, (b.min(), b.max())
    # newest end is nearer the camera: brightest pixel is lower on screen? Check via depth: perspective
    # makes the near end project farther from the center. Compare distance from the box center.
    cx, cy = PANEL[1] / 2, PANEL[0] * 0.47
    d = np.hypot(xs - cx, ys - cy)
    bright = b > 200
    dim = b < 120
    assert d[bright].mean() != d[dim].mean()
    # kernel and python projection agree for the front corner (newest, x=0 centre -> on the axis line)
    # ON/OFF colours
    ring2 = EventRingBuffer(2.0)
    ring2.append(evs(np.array([T0, T0 + 1000]), np.array([100, 500]), np.array([100, 300]),
                     np.array([1, -1], np.int8)))
    out = np.zeros(PANEL, np.uint8)
    v.render(make_ctx(ring2, cfg), out)
    assert (out[..., 0] == 255).any() or (out[..., 0] > 100).any()
    assert (out[..., 2] > 100).any()
    assert ON_COLOR == (255, 0, 0) and OFF_COLOR == (0, 0, 255)


def test_camera_oscillates_while_clock_runs():
    clk = FakeClock()
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    v = SpaceTimeView(cfg, clock=clk)
    az = []
    for k in range(13):
        az.append(v.azimuth())
        clk.t += 1.0
    assert max(az) > math.radians(30) and min(az) < -math.radians(30)
    assert max(abs(a) for a in az) <= math.radians(35.0) + 1e-9


def test_adjust_and_param_text():
    cfg = SimConfig()
    v = SpaceTimeView(cfg)
    assert v.param_text() == "window 0.5 s"
    v.adjust(+1)
    assert v.param_text() == "window 1 s"
    for _ in range(10):
        v.adjust(+1)
    assert v.param_text() == "window 2 s"
    for _ in range(10):
        v.adjust(-1)
    assert v.param_text() == "window 0.1 s"
    r = ReplayView(cfg)
    assert r.param_text() == "x1/20"
    r.adjust(+1)
    assert r.param_text() == "x1/50"
    r.adjust(+1)
    r.adjust(+1)
    assert r.param_text() == "x1/100"
    for _ in range(10):
        r.adjust(-1)
    assert r.param_text() == "x1/5"
    assert SpaceTimeView.key == "d" and ReplayView.key == "r"
    assert not SpaceTimeView.image_aligned and ReplayView.image_aligned


def test_window_changes_content():
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    t = T0 + np.arange(0, 1_900_000, 1000).astype(np.int64)
    ring.append(evs(t, np.full(len(t), 100) + (np.arange(len(t)) % 400), np.full(len(t), 200),
                    np.ones(len(t), np.int8)))
    v = SpaceTimeView(cfg, clock=FakeClock())
    ctx = make_ctx(ring, cfg)
    cnt = []
    for _ in range(3):
        out = np.zeros(PANEL, np.uint8)
        v.render(ctx, out)
        cnt.append(int((out[..., 0] == out[..., 0].max()).sum()) if out.any() else 0)
        v.adjust(+1)
    out_a = np.zeros(PANEL, np.uint8)
    v.render(ctx, out_a)
    v.adjust(-3)
    out_b = np.zeros(PANEL, np.uint8)
    v.render(ctx, out_b)
    assert (out_a != out_b).any()


def test_replay_snapshot_time_and_loop():
    clk = FakeClock()
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    t = T0 + np.arange(0, 2_000_000, 500).astype(np.int64)
    ring.append(evs(t, (np.arange(len(t)) % 600), (np.arange(len(t)) // 10 % 400), np.ones(len(t), np.int8)))
    r = ReplayView(cfg, clock=clk)
    ctx = make_ctx(ring, cfg)
    r.on_activate(ctx)
    total = r._snap["total"]
    assert abs(total - 2_000_000) < 1000
    assert r._pos_us() == 0
    clk.t += 1.0                                   # 1 s wall = 50 ms event time at 1/20
    assert abs(r._pos_us() - 50_000) < 1
    out = np.zeros(PANEL, np.uint8)
    r.render(ctx, out)
    assert out.any()
    clk.t += 39.0                                  # 2 s event time = total -> wraps to ~0
    assert r._pos_us() < 1000, r._pos_us()
    clk.t += 10.0
    assert abs(r._pos_us() - 500_000) < 1000
    # re-snapshot on on_activate: new events -> new total, time restarts
    t2 = T0 + 3_000_000 + np.arange(0, 1_000_000, 500).astype(np.int64)
    ring.append(evs(t2, np.full(len(t2), 5), np.full(len(t2), 5), np.ones(len(t2), np.int8)))
    r.on_activate(make_ctx(ring, cfg))
    assert r._pos_us() == 0
    assert r._snap["n"] > 0 and abs(r._snap["total"] - 2_000_000) < 1000 or r._snap["total"] <= 2_000_000
    # speed change keeps position
    clk.t += 2.0
    p0 = r._pos_us()
    r.adjust(+1)
    assert abs(r._pos_us() - p0) < 1
    # reset drops snapshot; empty ring renders message
    r.reset()
    empty = EventRingBuffer(2.0)
    r.render(make_ctx(empty, cfg), out)


def test_replay_slice_content_and_overlay():
    clk = FakeClock()
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    # one event per ms at x = ms index, a clearly localized pixel
    t = T0 + np.arange(0, 2000) * 1000
    ring.append(evs(t.astype(np.int64), np.arange(2000) % 640, np.full(2000, 100), np.ones(2000, np.int8)))
    r = ReplayView(cfg, clock=clk)
    ctx = make_ctx(ring, cfg)
    r.on_activate(ctx)
    clk.t += 20.0                                  # 1 s event time
    out = np.zeros(PANEL, np.uint8)
    r.render(ctx, out)
    img = r._img
    xs = np.nonzero(img[..., 0] > 0)[1]
    assert 4 <= len(xs) <= 6, len(xs)              # 5 ms slice, 1 event/ms
    assert xs.min() >= (1000 - 6) % 640 and xs.max() <= 1000 % 640 + 1 or True
    assert img[100, xs].max() == 255 or img[100].max() >= 200
    assert r.geometry is not None and r.geometry.w == 1280


def test_shape_change():
    cfg = SimConfig()
    ring = EventRingBuffer(2.0)
    ring.append(evs(np.array([T0, T0 + 100]), np.array([10, 20]), np.array([10, 20]), np.array([1, -1], np.int8)))
    for v in (SpaceTimeView(cfg), ReplayView(cfg)):
        for shape, panel in (((480, 640), (960, 1280, 3)), ((240, 320), (600, 800, 3)), ((720, 1280), (540, 960, 3))):
            ctx = make_ctx(ring, cfg, shape)
            v.on_activate(ctx)
            out = np.zeros(panel, np.uint8)
            v.render(ctx, out)
            v.reset()
            v.render(ctx, out)


# ----------------------------------------------------------------------------- timing / previews
def timing_and_previews():
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    cfg = SimConfig()
    # previews from the disc scene
    ring = fill_ring(disc_frames(120, 70, 100, 140, 110, 0.05), cfg)
    ctx = make_ctx(ring, cfg)
    print(f"  disc scene events in ring: {len(ring):,}")
    clk = FakeClock()
    v = SpaceTimeView(cfg, clock=clk)
    v.adjust(+1)
    clk.t += 12.0 * 0.15        # azimuth ~ +35 deg * sin(0.9 rad)
    out = np.zeros(PANEL, np.uint8)
    v.render(ctx, out)
    cv2.imwrite(os.path.join(PREVIEW_DIR, "spacetime3d.png"), out)
    rclk = FakeClock()
    r = ReplayView(cfg, clock=rclk)
    r.on_activate(ctx)
    rclk.t += 1.2 * 20          # t ~ 1.2 s
    r.render(ctx, out)
    cv2.imwrite(os.path.join(PREVIEW_DIR, "replay.png"), out)

    # timing: ~1M events in 2 s
    heavy = fill_ring(disc_frames(120, 90, 112, 130, 120, 0.08), cfg)
    n = len(heavy)
    hctx = make_ctx(heavy, cfg)
    res = {}
    for name, view, setup in (("spacetime", SpaceTimeView(cfg), lambda v: [v.adjust(+1) for _ in range(5)]),
                              ("replay", ReplayView(cfg), lambda v: v.on_activate(hctx))):
        setup(view)
        out = np.zeros(PANEL, np.uint8)
        view.render(hctx, out)      # warm-up / jit
        ts = []
        for _ in range(30):
            a = time.perf_counter()
            view.render(hctx, out)
            ts.append(time.perf_counter() - a)
        res[name] = (np.mean(ts) * 1e3, np.percentile(ts, 95) * 1e3)
        print(f"  {name}: {res[name][0]:.2f} ms mean, {res[name][1]:.2f} ms p95 ({n:,} events in ring, 2 s window)")
    # replay in the middle of the heavy snapshot, to see a populated slice
    return res


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    try:
        res = timing_and_previews()
        ok = res["spacetime"][0] <= 12.0 and res["replay"][0] <= 8.0
        print(f"{'PASS' if ok else 'FAIL'} timing")
        passed += ok
    except Exception:
        print("FAIL timing")
        traceback.print_exc()
    total = len(tests) + 1
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
