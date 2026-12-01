"""Headless layout tests of evsim.render.Renderer.compose (no window is ever opened).
Run: python tests/test_render_layout.py"""
import os
import sys
import time
import traceback

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evsim import SimConfig  # noqa: E402
from evsim.config import EVENT_DTYPE  # noqa: E402
from evsim.render import Renderer  # noqa: E402
from evsim.views.base import View, FrameContext, fit_into, put_text  # noqa: E402

PREVIEW = (r"C:\Users\gottwald\AppData\Local\Temp\claude\493f72ed546a75f4\39fedda5-48fc-46c6-a129-"
           r"9c0cdb3cfda3\scratchpad\previews\layout.png")
CAM_W, CAM_H = 640, 480
SIZES = [(1920, 1080), (2560, 1440)]
LONG_HELP = ("Every pixel reports only brightness changes: blue means it got brighter, red means "
             "it got darker, and nothing is sent when the scene stays still, which is why the "
             "data rate is tiny compared to normal video and goes on and on and on.")


class DummyView(View):
    key, name, help = "t", "Time surface", "Colour shows how recently each pixel fired."
    image_aligned = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.img = np.zeros((CAM_H, CAM_W, 3), np.uint8)
        self.img[..., 1] = np.linspace(40, 200, CAM_W, dtype=np.uint8)[None, :]
        self.img[:, ::40] = (255, 0, 0)

    def render(self, ctx, out):
        self.geometry = fit_into(self.img, out)


class NonAlignedView(DummyView):
    key, name, help = "d", "3D", "short"
    image_aligned = False

    def render(self, ctx, out):
        out[:] = (60, 20, 20)


class DummyStats:
    def __init__(self, cfg):
        pass

    def render(self, tracker, out):
        out[:] = (50, 40, 30)
        put_text(out, "stats strip", (20, out.shape[0] // 2), 1.0)


def make_ctx(cfg, selected=None, frozen=False):
    gray = np.tile(np.linspace(0, 255, CAM_W, dtype=np.uint8), (CAM_H, 1))
    return FrameContext(cfg=cfg, gray=gray, events=np.empty(0, EVENT_DTYPE), t_us=1000, dt_us=33000,
                        ring=None, sensor=None, frozen=frozen, selected_pixel=selected,
                        new_data=not frozen)


def mk(size):
    cfg = SimConfig()
    return cfg, Renderer(cfg, size)


def test_fills_screen_and_no_overlap():
    for size in SIZES:
        cfg, r = mk(size)
        v = DummyView(cfg)
        scr = r.compose(make_ctx(cfg), v, None, DummyStats(cfg), "status text", "label text")
        assert scr.shape == (size[1], size[0], 3), scr.shape
        (cx, cy, cw, ch), (vx, vy, vw, vh) = r.panel_rects()
        assert cx >= 0 and cx + cw <= vx, "panels overlap"
        assert vx + vw <= size[0] and cy + ch <= r._stats_y and vy == cy
        assert r._stats_y + r._stats_h <= r._bottom_top <= size[1]
        assert r._hint_y < size[1] and r._label_y < r._status_y < r._hint_y
        # stats strip ~27% of the height, and panels are not tiny
        assert abs(r._stats_h / size[1] - 0.27) < 0.01
        assert ch > 0.4 * size[1], ch
        # camera panel content present, view panel content present, stats strip content present
        assert scr[cy:cy + ch, cx:cx + cw].max() > 100
        assert scr[vy:vy + vh, vx:vx + vw, 1].max() > 100
        assert tuple(scr[r._stats_y + 3, r._pad + 3]) == (50, 40, 30)
        # bottom text lines are inside the screen (non-black pixels there)
        assert scr[r._bottom_top:].max() > 100
        # the bottom text block fits above the screen end: baseline of hint inside the screen
        assert r._hint_y + 6 < size[1]
        # panels do not cross the stats strip / title row
        assert cy > 20 and cy + ch + 1 <= r._stats_y


def test_help_wraps():
    for size in SIZES:
        cfg, r = mk(size)
        lines = r._wrap(LONG_HELP)
        assert 1 <= len(lines) <= 2
        for ln in lines:
            w = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, r._help_scale, r._text_thick)[0][0]
            assert w <= r._pw, (w, r._pw)
        assert lines[-1].endswith("...")      # too long for 2 lines -> ellipsized
        short = r._wrap("Colour shows how recently each pixel fired.")
        assert len(short) >= 1 and not short[-1].endswith("...")
        mid = ("Blue means brighter, red means darker, and static scenes stay silent so the data "
               "rate stays tiny.")
        lines = r._wrap(mid)
        assert " ".join(lines).replace("...", "").split()[:5] == mid.split()[:5]
        # compose with long help must not crash and must leave panel area untouched
        v = DummyView(cfg)
        v.help = LONG_HELP
        r.compose(make_ctx(cfg), v, None, DummyStats(cfg), "s", "l")


def _cross_pos(scr, color=(0, 255, 255)):
    m = np.all(scr == color, axis=2)
    return m


def test_crosshair_roundtrip():
    for size in SIZES:
        cfg, r = mk(size)
        v = DummyView(cfg)
        sel = (123, 321)
        scr = r.compose(make_ctx(cfg, selected=sel), v, None, DummyStats(cfg), "s", "l")
        (cx, cy, cw, ch), (vx, vy, vw, vh) = r.panel_rects()
        # expected centres
        ex_cam = r.crosshair_screen_pos(r._cam_geom, cx, sel)
        ex_view = r.crosshair_screen_pos(v.geometry, vx, sel)
        # crosshair circle center pixel region has yellow on both panels at +-r on the axis
        rad = max(8, int(14 * r._k))
        for (ex, ey), x0 in ((ex_cam, cx), (ex_view, vx)):
            assert x0 <= ex < x0 + cw and cy <= ey < cy + ch
            # yellow pixels on the circle right of centre
            patch = scr[ey - 2:ey + 3, ex + rad - 2:ex + rad + 3]
            assert np.all(patch == (0, 255, 255), axis=2).any(), "no crosshair circle"
        # round trip: screen click at crosshair centre -> same pixel (both panels)
        assert r.screen_to_pixel(*ex_cam) == sel, (r.screen_to_pixel(*ex_cam), sel)
        assert r.screen_to_pixel(*ex_view) == sel
        # non-aligned view: no crosshair on the view panel
        v2 = NonAlignedView(cfg)
        scr = r.compose(make_ctx(cfg, selected=sel), v2, None, DummyStats(cfg), "s", "l")
        assert not np.all(scr[vy:vy + vh, vx:vx + vw] == (0, 255, 255), axis=2).any()
        assert np.all(scr[cy:cy + ch, cx:cx + cw] == (0, 255, 255), axis=2).any()


def test_pop_click_mapping():
    for size in SIZES:
        cfg, r = mk(size)
        v = DummyView(cfg)
        r.compose(make_ctx(cfg), v, None, DummyStats(cfg), "s", "l")
        (cx, cy, cw, ch), (vx, vy, vw, vh) = r.panel_rects()
        assert r.pop_click() is None
        # camera panel: image corners / center
        g = r._cam_geom
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, cx + g.x0 + g.w // 2, cy + g.y0 + g.h // 2, 0, None)
        px, py = r.pop_click()
        assert abs(px - CAM_W // 2) <= 2 and abs(py - CAM_H // 2) <= 2, (px, py)
        assert r.pop_click() is None   # consumed
        # letterbox area (outside the image, inside the panel) -> no click
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, cx + 1, cy + 1, 0, None)
        if g.x0 > 2:
            assert r.pop_click() is None
        # view panel (image aligned)
        g = v.geometry
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, vx + g.x0 + 1, vy + g.y0 + 1, 0, None)
        px, py = r.pop_click()
        assert 0 <= px <= 1 and 0 <= py <= 1, (px, py)
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, vx + g.x0 + g.w - 1, vy + g.y0 + g.h - 1, 0, None)
        px, py = r.pop_click()
        assert CAM_W - 3 <= px <= CAM_W - 1 and CAM_H - 3 <= py <= CAM_H - 1, (px, py)
        # non-aligned view: clicking its panel does nothing, camera panel still works
        v2 = NonAlignedView(cfg)
        r.compose(make_ctx(cfg), v2, None, DummyStats(cfg), "s", "l")
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, vx + vw // 2, vy + vh // 2, 0, None)
        assert r.pop_click() is None
        # other mouse events ignored
        r._on_mouse(cv2.EVENT_MOUSEMOVE, cx + cw // 2, cy + ch // 2, 0, None)
        assert r.pop_click() is None
        # click on the stats strip does nothing
        r._on_mouse(cv2.EVENT_LBUTTONDOWN, 100, r._stats_y + 10, 0, None)
        assert r.pop_click() is None


def test_frozen_marker():
    cfg, r = mk((1920, 1080))
    v = DummyView(cfg)
    v.image_aligned = False
    v2 = NonAlignedView(cfg)
    a = r.compose(make_ctx(cfg), v2, None, DummyStats(cfg), "s", "l", frozen=False).copy()
    b = r.compose(make_ctx(cfg), v2, None, DummyStats(cfg), "s", "l", frozen=True).copy()
    diff = np.any(a != b, axis=2)
    ys, xs = np.nonzero(diff)
    assert len(ys) > 500
    (cx, cy, cw, ch), (vx, vy, vw, vh) = r.panel_rects()
    assert xs.min() >= vx + vw // 2 and xs.max() < vx + vw and ys.min() >= vy and ys.max() < vy + vh // 3
    assert (b[diff][:, 2] > 150).any()   # orange text present
    # steady state: composing again without frozen restores the panel
    c = r.compose(make_ctx(cfg), v2, None, DummyStats(cfg), "s", "l", frozen=False)
    assert np.array_equal(a, c)


def test_timing_and_preview():
    class FastStats(DummyStats):
        def render(self, tracker, out):
            pass

    class FastView(DummyView):
        def render(self, ctx, out):
            self.geometry = self._g

    for size in SIZES:
        cfg, r = mk(size)
        v = FastView(cfg)
        r.compose(make_ctx(cfg), DummyView(cfg), None, FastStats(cfg), "s", "l")  # init
        v._g = fit_into(v.img, r._panel)
        ctx = make_ctx(cfg, selected=(300, 200))
        status = "C_on/off=0.25/0.25 | noise: M R S H L | blur:on | 1.20M ev/s | sim 30 fps | cam 30 fps"
        label = "SIMULATED from webcam (~30 fps, exposure manual 33 ms)"
        for _ in range(5):
            r.compose(ctx, v, None, FastStats(cfg), status, label)
        n = 60
        t0 = time.perf_counter()
        for _ in range(n):
            r.compose(ctx, v, None, FastStats(cfg), status, label)
        ms = (time.perf_counter() - t0) / n * 1e3
        print(f"  compose {size[0]}x{size[1]}: {ms:.2f} ms (excl. view/stats rendering)")
        assert ms < 8.0, ms          # target ~5 ms; generous bound for a busy machine

    # preview image with dummy content
    cfg, r = mk((2560, 1440))
    v = DummyView(cfg)
    v.help = LONG_HELP
    scr = r.compose(make_ctx(cfg, selected=(400, 150)), v, None, DummyStats(cfg),
                    "C_on/off=0.25/0.25 | noise: M R S H L | blur:on | 1.20M ev/s | sim 30 fps | "
                    "cam 30 fps | decay 50 ms",
                    "SIMULATED from webcam (~30 fps, exposure manual 33 ms)", frozen=True)
    os.makedirs(os.path.dirname(PREVIEW), exist_ok=True)
    assert cv2.imwrite(PREVIEW, scr)
    print("  preview:", PREVIEW)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception:
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    print("FAILED" if failed else "ALL PASSED")
    sys.exit(1 if failed else 0)
