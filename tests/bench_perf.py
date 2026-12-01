"""Headless performance benchmark: 640x480 heavy-motion synthetic sequence.

Run from project root:  python tests/bench_perf.py
Measures sensor.process_frame, EventRingBuffer.append, Renderer.compose (no window) per frame.
"""
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

N_FRAMES = 120
DT_US = 16_667
T0 = 1_000_000
W, H = 640, 480
SCREEN = (1920, 1080)


def make_frames(n=N_FRAMES, seed=0):
    """Random high-contrast texture panning several px/frame + moving bars/discs + moving gradient."""
    rng = np.random.default_rng(seed)
    import cv2
    blocks = rng.integers(0, 256, (H // 8 + 2, W // 8 + 2), dtype=np.uint8)
    tex = cv2.resize(blocks, ((W // 8 + 2) * 8, (H // 8 + 2) * 8), interpolation=cv2.INTER_NEAREST)
    tex = np.where(rng.random(tex.shape) < 0.1, rng.integers(0, 256, tex.shape), tex).astype(np.uint8)
    th, tw = tex.shape
    xx = np.arange(W, dtype=np.float32)[None, :]
    frames = []
    for k in range(n):
        dx, dy = 5 * k, 3 * k
        f = tex[(np.arange(H) + dy) % th][:, (np.arange(W) + dx) % tw].copy()
        # moving gradient (low-contrast smooth ramp, pans 4 px/frame)
        grad = (127 + 100 * np.sin((xx + 4 * k) / 60.0)).astype(np.float32)
        f = np.clip(0.7 * f + 0.3 * grad, 0, 255).astype(np.uint8)
        # moving bars and discs
        for j in range(4):
            x0 = (j * 160 + 9 * k) % W
            f[:, x0:x0 + 12] = 255 if j % 2 == 0 else 0
        for j in range(3):
            cx = (100 + j * 200 + 7 * k) % W
            cy = (80 + j * 150 + 5 * k) % H
            cv2.circle(f, (cx, cy), 30, 255 if j % 2 == 0 else 5, -1)
        frames.append(np.ascontiguousarray(f))
    return frames


def make_moderate(n=N_FRAMES, seed=1):
    """Smooth natural-ish background + soft shapes (static) + ~150x200 textured object moving 4-8 px/frame."""
    import cv2
    rng = np.random.default_rng(seed)
    bg = rng.random((H, W)).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    bg = (bg - bg.min()) / (bg.max() - bg.min()) * 140 + 60
    bg = bg.astype(np.uint8)
    for (cx, cy, r, v) in [(100, 100, 50, 200), (500, 380, 70, 40), (320, 60, 35, 230)]:
        cv2.circle(bg, (cx, cy), r, v, -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    oh, ow = 150, 200
    obj = rng.integers(0, 256, (oh // 6, ow // 6), dtype=np.uint8)
    obj = cv2.resize(obj, (ow, oh), interpolation=cv2.INTER_LINEAR)
    obj = cv2.GaussianBlur(obj, (0, 0), 1.5)
    frames = []
    x, y, vx, vy = 50.0, 100.0, 6.0, 4.0
    for k in range(n):
        f = bg.copy()
        xi, yi = int(x), int(y)
        f[yi:yi + oh, xi:xi + ow] = obj
        frames.append(f)
        x += vx
        y += vy
        if x < 0 or x > W - ow - 1:
            vx = -vx
            x += 2 * vx
        if y < 0 or y > H - oh - 1:
            vy = -vy
            y += 2 * vy
    return frames


def make_static_noise(n=N_FRAMES, seed=2):
    """Static mid-gray scene + per-frame Gaussian pixel noise (sigma 2 DN), like a real webcam."""
    rng = np.random.default_rng(seed)
    return [np.clip(128 + rng.normal(0, 2.0, (H, W)), 0, 255).astype(np.uint8) for _ in range(n)]


def fmt(a):
    a = np.asarray(a) * 1e3
    return f"{a.mean():6.1f}/{np.percentile(a, 95):6.1f}"


def run_config(name, cfg, frames, quiet=False):
    from evsim.sensor import EventSensor
    from evsim.buffer import EventRingBuffer
    from evsim.render import Renderer

    sensor = EventSensor(cfg)
    buf = EventRingBuffer(cfg.buffer_duration_s, max_capacity=1 << 24)
    rend = Renderer(cfg, SCREEN)
    ts, tb, tr, ne = [], [], [], []
    pc = time.perf_counter
    for k, f in enumerate(frames):
        t_us = T0 + k * DT_US
        a = pc()
        ev = sensor.process_frame(f, t_us)
        b = pc()
        buf.append(ev)
        c = pc()
        rend.compose(f, ev, "bench status", "SIMULATED (bench)")
        d = pc()
        if k == 0:
            continue  # init frame (returns 0 events)
        ts.append(b - a)
        tb.append(c - b)
        tr.append(d - c)
        ne.append(len(ev))
    ts, tb, tr = np.array(ts), np.array(tb), np.array(tr)
    tot = ts + tb + tr
    m, p = tot.mean(), np.percentile(tot, 95)
    if not quiet:
        ok = lambda x, lim: "Y" if x < lim else "N"  # noqa: E731
        print(f"{name:<24}{fmt(ts):>15}{fmt(tb):>15}{fmt(tr):>15}{fmt(tot):>15}{np.mean(ne):>11,.0f}"
              f"{1.0 / m:>8.1f}   {ok(m, 16.7e-3)}/{ok(p, 16.7e-3)}  {ok(m, 33.3e-3)}/{ok(p, 33.3e-3)}"
              f"   drop={sensor.last_dropped}")
    return m


def table_header(title):
    print(f"\n=== {title} ===")
    print(f"{'scene':<24}{'sensor':>15}{'append':>15}{'compose':>15}{'TOTAL':>15}{'ev/frame':>11}{'maxfps':>8}"
          f"   60fps(m/p95) 30fps(m/p95)")
    print(f"{'':<24}{'mean/p95 ms':>15}{'mean/p95 ms':>15}{'mean/p95 ms':>15}{'mean/p95 ms':>15}")


def jit_smoke():
    print("\n=== JIT / import smoke timing (in-process) ===")
    t = time.perf_counter()
    import evsim.sensor  # noqa: F401
    import evsim.buffer  # noqa: F401
    import evsim.render  # noqa: F401
    print(f"import sensor+buffer+render: {(time.perf_counter() - t) * 1e3:8.1f} ms")


def first_call_timing(frames):
    from evsim import SimConfig
    from evsim.sensor import EventSensor
    cfg = SimConfig()
    s = EventSensor(cfg)
    t = time.perf_counter()
    s.process_frame(frames[0], T0)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    s.process_frame(frames[1], T0 + DT_US)
    t2 = time.perf_counter() - t
    t = time.perf_counter()
    s.process_frame(frames[2], T0 + 2 * DT_US)
    t3 = time.perf_counter() - t
    print(f"time to first process_frame (init call):        {t1 * 1e3:9.1f} ms")
    print(f"second call (compiles event kernel if not cached): {t2 * 1e3:9.1f} ms")
    print(f"third call (steady state):                      {t3 * 1e3:9.1f} ms")


SUB = (
    "import time,sys;t=time.perf_counter();"
    "sys.path.insert(0,%r);"
    "import numpy as np;from evsim import SimConfig;from evsim.sensor import EventSensor;"
    "i=time.perf_counter();s=EventSensor(SimConfig());"
    "a=np.random.default_rng(0).integers(0,255,(480,640),dtype=np.uint8);b=np.roll(a,5,1);"
    "s.process_frame(a,1000000);s.process_frame(b,1016667);"
    "print('fresh interpreter: import %%.0f ms, first 2 process_frame calls %%.0f ms'%%((i-t)*1e3,(time.perf_counter()-i)*1e3))"
) % ROOT


def main():
    try:
        from evsim import SimConfig
        jit_smoke()
        import evsim.sensor, evsim.buffer, evsim.render  # noqa: F401
    except Exception as e:  # pragma: no cover
        print("cannot import implementation modules:", repr(e))
        return 1

    print("generating frames...")
    frames = make_frames()
    print(f"{len(frames)} frames {W}x{H} uint8, dt={DT_US} us (60 fps)")

    first_call_timing(frames)
    print("\n(second run in a fresh interpreter, shows effect of numba on-disk cache if any:)")
    r = subprocess.run([sys.executable, "-c", SUB], capture_output=True, text=True, cwd=ROOT)
    print((r.stdout or r.stderr).strip())

    scenes = [("worst case (texture)", frames),
              ("moderate (object)", make_moderate()),
              ("static + noise", make_static_noise())]
    for cfg in (SimConfig(), SimConfig.ideal()):
        run_config("warm-up", cfg, frames[:12], quiet=True)
    for title, mk in (("SimConfig() defaults (all noise ON, prefilter ON)", SimConfig),
                      ("SimConfig.ideal() (noise OFF, no prefilter)", SimConfig.ideal)):
        table_header(title)
        for sname, fr in scenes:
            run_config(sname, mk(), fr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
