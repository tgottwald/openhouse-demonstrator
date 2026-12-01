"""Display: [camera | current view] on top, stats strip below, text lines at the bottom.

compose() is allocation-free after the first call for a given frame size: the camera frame
is scaled straight into the persistent screen canvas, the current view renders into a
preallocated panel buffer that is copied in, the stats strip likewise.  Text is drawn at
screen resolution so it stays crisp.  Left mouse clicks are mapped back to camera pixels
(``pop_click``).
"""
import numpy as np
import cv2
import numba

from .config import SimConfig
from .views.base import fit_into, put_text, FONT, DIM_TEXT_COLOR

TITLE_CAMERA = "Camera (normal video frames)"
KEY_HINT = ("views: e events  t time surface  d 3D  i image  p pixel scope  r replay  |  "
            "m next  [ ] adjust  click: pick pixel  h reset record  w webcam  f display")
STATS_FRACTION = 0.27

_FONT = FONT
_DARK = (0, 0, 0)
_CROSS_COLOR = (0, 255, 255)   # BGR yellow


def get_screen_size() -> tuple:
    """Primary monitor size in physical pixels (sets DPI awareness first). Fallback 1920x1080."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        w = int(user32.GetSystemMetrics(0))
        h = int(user32.GetSystemMetrics(1))
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1920, 1080


@numba.njit(cache=True)
def draw_events(img, x, y, p):
    """Paint events into img (H, W, 3) BGR uint8 in order; the latest event at a pixel wins.
    ON = blue (255,0,0), OFF = red (0,0,255). Out-of-range coordinates are ignored."""
    h = img.shape[0]
    w = img.shape[1]
    for i in range(x.shape[0]):
        xi = int(x[i])
        yi = int(y[i])
        if xi < w and yi < h:
            if p[i] > 0:
                img[yi, xi, 0] = 255
                img[yi, xi, 1] = 0
                img[yi, xi, 2] = 0
            else:
                img[yi, xi, 0] = 0
                img[yi, xi, 1] = 0
                img[yi, xi, 2] = 255


class Renderer:
    def __init__(self, cfg: SimConfig, screen_size=None, monitor=None):
        """``monitor`` (evsim.displays.Monitor): the window goes fullscreen there and the
        canvas gets its size; otherwise ``screen_size`` (default: primary monitor)."""
        self.cfg = cfg
        self.monitor = monitor
        if monitor is not None:
            screen_size = (monitor.w, monitor.h)
        elif screen_size is None:
            screen_size = get_screen_size()
        self._window_open = False
        self._click = None
        self.camera_name = ""   # shown in the camera panel title (set by the main loop)
        self._set_screen_size(*screen_size)

    def _set_screen_size(self, w, h):
        self.screen_w, self.screen_h = int(w), int(h)
        self.screen = np.zeros((self.screen_h, self.screen_w, 3), dtype=np.uint8)
        self._geom_key = None
        self._frame_hw = None
        self._cam_geom = None
        self._view_geom = None
        self._help_cache = (None, None)
        # font sizes scale with screen height (readable from 2-3 m)
        k = self.screen_h / 1080.0
        self._k = k
        self._title_scale = 0.9 * k
        self._title_thick = max(1, int(round(2 * k)))
        self._text_scale = 0.72 * k
        self._text_thick = max(1, int(round(1.5 * k)))
        self._hint_scale = 0.62 * k
        self._hint_thick = max(1, int(round(1.2 * k)))
        self._help_scale = 0.72 * k
        self._frozen_scale = 2.0 * k
        self._frozen_thick = max(2, int(round(5 * k)))
        self._pad = max(6, self.screen_h // 100)
        self._compute_layout()

    # ---- geometry ------------------------------------------------------
    @staticmethod
    def _line_h(scale, thick):
        (_, th), tb = cv2.getTextSize("Ag", _FONT, scale, thick)
        return th + tb + 4, th

    def _compute_layout(self):
        sw, sh, pad = self.screen_w, self.screen_h, self._pad
        t_lh, t_th = self._line_h(self._title_scale, self._title_thick)
        x_lh, x_th = self._line_h(self._text_scale, self._text_thick)
        h_lh, h_th = self._line_h(self._hint_scale, self._hint_thick)
        p_lh, p_th = self._line_h(self._help_scale, self._text_thick)
        self._title_y = pad + t_th
        py = pad + t_lh + pad // 2
        self._help_lh, self._help_th = p_lh, p_th
        help_h = 2 * p_lh + pad // 2
        bottom_h = x_lh * 2 + h_lh + pad
        stats_h = int(STATS_FRACTION * sh)
        ph = sh - py - help_h - stats_h - bottom_h
        pw = (sw - 3 * pad) // 2
        self._pw, self._ph = pw, max(16, ph)
        self._cam_x, self._view_x, self._py = pad, 2 * pad + pw, py
        self._help_top = py + self._ph
        self._help_y0 = self._help_top + pad // 4
        self._stats_y = self._help_top + help_h
        self._stats_h = stats_h
        self._stats_w = sw - 2 * pad
        self._bottom_top = self._stats_y + stats_h
        y = self._bottom_top + pad // 2
        self._label_y = y + x_th
        self._status_y = y + x_lh + x_th
        self._hint_y = y + 2 * x_lh + h_th
        self._dyn_end = y + 2 * x_lh          # label/status rows end here; the hint sits below
        self._static_key = None
        self._panel = np.zeros((self._ph, pw, 3), dtype=np.uint8)
        self._strip = np.zeros((stats_h, self._stats_w, 3), dtype=np.uint8)
        self._cam_panel = self.screen[self._py:self._py + self._ph,
                                      self._cam_x:self._cam_x + self._pw]
        self.screen.fill(0)

    def _setup(self, h, w):
        self._gray_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        self._geom_key = (h, w)
        self._frame_hw = (h, w)
        self._static_key = None

    def panel_rects(self):
        """((x, y, w, h) camera panel, (x, y, w, h) view panel) in screen pixels."""
        return ((self._cam_x, self._py, self._pw, self._ph),
                (self._view_x, self._py, self._pw, self._ph))

    def _wrap(self, text):
        """Word-wrap ``text`` to the panel width, at most 2 lines (last one ellipsized)."""
        if self._help_cache[0] == text:
            return self._help_cache[1]
        maxw = self._pw - 2 * self._pad
        th = self._text_thick

        def fits(s):
            return cv2.getTextSize(s, _FONT, self._help_scale, th)[0][0] <= maxw

        words = text.split()
        lines, cur, i = [], "", 0
        while i < len(words):
            trial = (cur + " " + words[i]).strip()
            if fits(trial) or not cur:
                cur = trial
                i += 1
            elif len(lines) < 1:
                lines.append(cur)
                cur = ""
            else:
                break
        if cur:
            lines.append(cur)
        if i < len(words):  # did not fit in 2 lines: ellipsize the last line
            last = lines[-1] + " " + " ".join(words[i:])
            while last and not fits(last + "..."):
                last = last[:-1]
            lines[-1] = last.rstrip() + "..."
        self._help_cache = (text, lines)
        return lines

    # ---- compose -------------------------------------------------------
    def compose(self, ctx, view, tracker, stats_panel, status, label, frozen=False):
        h, w = ctx.gray.shape[:2]
        if self._geom_key != (h, w):
            self._setup(h, w)
        scr, pad = self.screen, self._pad

        # static text (titles, help, key hint) is only redrawn when it changes - putText is the
        # most expensive part of compose; margins stay black from _compute_layout().
        skey = (view.name, view.key, view.help, self.camera_name)
        if skey != self._static_key:
            self._static_key = skey
            scr[:self._py] = 0
            scr[self._help_top:self._stats_y] = 0
            scr[self._dyn_end:] = 0
            title = f"{TITLE_CAMERA} - {self.camera_name}" if self.camera_name else TITLE_CAMERA
            put_text(scr, title, (self._cam_x, self._title_y), self._title_scale,
                     thickness=self._title_thick)
            put_text(scr, f"{view.name}  [{view.key}]", (self._view_x, self._title_y),
                     self._title_scale, thickness=self._title_thick)
            for i, ln in enumerate(self._wrap(view.help or "")):
                put_text(scr, ln, (self._view_x, self._help_y0 + i * self._help_lh + self._help_th),
                         self._help_scale, color=DIM_TEXT_COLOR, thickness=self._text_thick)
            put_text(scr, KEY_HINT, (pad, self._hint_y), self._hint_scale, color=DIM_TEXT_COLOR,
                     thickness=self._hint_thick)
        scr[self._bottom_top:self._dyn_end] = 0

        # left: camera, scaled straight into the screen canvas
        cv2.cvtColor(ctx.gray, cv2.COLOR_GRAY2BGR, dst=self._gray_bgr)
        self._cam_geom = fit_into(self._gray_bgr, self._cam_panel)

        # right: current view
        view.render(ctx, self._panel)
        scr[self._py:self._py + self._ph, self._view_x:self._view_x + self._pw] = self._panel
        self._view_geom = view.geometry if view.image_aligned else None

        # stats strip
        stats_panel.render(tracker, self._strip)
        scr[self._stats_y:self._stats_y + self._stats_h, pad:pad + self._stats_w] = self._strip

        # crosshairs
        sel = ctx.selected_pixel
        if sel is not None:
            self._crosshair(self._cam_geom, self._cam_x, sel)
            if self._view_geom is not None:
                self._crosshair(self._view_geom, self._view_x, sel)

        # bottom lines
        if label:
            put_text(scr, label, (pad, self._label_y), self._text_scale,
                     thickness=self._text_thick)
        if status:
            put_text(scr, status, (pad, self._status_y), self._text_scale,
                     thickness=self._text_thick)

        if frozen:
            msg = "FROZEN"
            (mw, mh), _ = cv2.getTextSize(msg, _FONT, self._frozen_scale, self._frozen_thick)
            org = (self._view_x + self._pw - mw - 2 * pad, self._py + mh + 2 * pad)
            cv2.putText(scr, msg, org, _FONT, self._frozen_scale, _DARK,
                        self._frozen_thick + 4, cv2.LINE_AA)
            cv2.putText(scr, msg, org, _FONT, self._frozen_scale, (0, 200, 255),
                        self._frozen_thick, cv2.LINE_AA)
        return scr

    def crosshair_screen_pos(self, geom, panel_x, pixel):
        """Screen position of camera pixel ``pixel`` for a panel with geometry ``geom``."""
        px, py = geom.image_to_panel(pixel[0], pixel[1])
        return panel_x + px, self._py + py

    def _crosshair(self, geom, panel_x, pixel):
        cx, cy = self.crosshair_screen_pos(geom, panel_x, pixel)
        x_lo, x_hi = panel_x, panel_x + self._pw - 1
        y_lo, y_hi = self._py, self._py + self._ph - 1
        if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
            return
        r = max(8, int(14 * self._k))
        t = max(1, int(round(2 * self._k)))
        scr = self.screen
        for col, th in ((_DARK, t + 2), (_CROSS_COLOR, t)):
            cv2.line(scr, (max(x_lo, cx - 2 * r), cy), (min(x_hi, cx + 2 * r), cy), col, th)
            cv2.line(scr, (cx, max(y_lo, cy - 2 * r)), (cx, min(y_hi, cy + 2 * r)), col, th)
        cv2.circle(scr, (cx, cy), r, _CROSS_COLOR, t, cv2.LINE_AA)

    # ---- mouse ---------------------------------------------------------
    def screen_to_pixel(self, sx, sy):
        """Map a screen position to a camera pixel (x, y), or None (outside any image)."""
        if self._frame_hw is None:
            return None
        h, w = self._frame_hw
        cands = []
        if self._cam_geom is not None:
            cands.append((self._cam_geom, self._cam_x))
        if self._view_geom is not None:
            cands.append((self._view_geom, self._view_x))
        for geom, px0 in cands:
            if px0 <= sx < px0 + self._pw and self._py <= sy < self._py + self._ph:
                r = geom.panel_to_image(sx - px0 + 0.5, sy - self._py + 0.5)
                if r is not None:
                    return min(max(r[0], 0), w - 1), min(max(r[1], 0), h - 1)
        return None

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            p = self.screen_to_pixel(x, y)
            if p is not None:
                self._click = p

    def pop_click(self):
        """Last left-click as camera pixel (x, y), or None; consumed by the call."""
        c, self._click = self._click, None
        return c

    # ---- window --------------------------------------------------------
    def open_window(self):
        name = self.cfg.window_name
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        self._place_window()
        cv2.setMouseCallback(name, self._on_mouse)
        self._window_open = True

    def _place_window(self):
        """Put the window onto self.monitor (fullscreen goes to the monitor it is on)."""
        name, mon = self.cfg.window_name, self.monitor
        if mon is not None:
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.moveWindow(name, mon.x + 50, mon.y + 50)
            cv2.resizeWindow(name, max(320, mon.w // 2), max(240, mon.h // 2))
        if self.cfg.fullscreen:
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def move_to_monitor(self, monitor):
        """Show the demo fullscreen on another monitor (canvas follows its resolution)."""
        self.monitor = monitor
        self._set_screen_size(monitor.w, monitor.h)
        if self._window_open:
            self._place_window()
            self._click = None

    def show(self, canvas):
        cv2.imshow(self.cfg.window_name, canvas)

    def poll_key(self, delay_ms: int = 1) -> int:
        return cv2.waitKey(delay_ms) & 0xFF

    def window_closed(self) -> bool:
        """True once the user closed the window (e.g. Alt+F4 or the X button)."""
        if not self._window_open:
            return False
        try:
            return cv2.getWindowProperty(self.cfg.window_name, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def close(self):
        if self._window_open:
            try:
                cv2.destroyWindow(self.cfg.window_name)
            except cv2.error:
                pass
            self._window_open = False
