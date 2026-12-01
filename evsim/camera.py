"""Webcam capture (DirectShow on Windows) with best-effort manual camera control.

``Camera.read()`` returns the gray frame together with a timestamp taken
immediately after ``grab()`` returns (closest we get to the exposure time),
using the shared microsecond clock of ``evsim.clock``.

DirectShow property conventions used here:
  * CAP_PROP_AUTO_EXPOSURE: 0.25 = manual, 0.75 = auto.
  * CAP_PROP_EXPOSURE: log2 seconds (-7 ~ 7.8 ms, -5 ~ 31 ms).
Many drivers silently ignore some of these, hence every call is wrapped and the
requested / set() / actual values are printed in a table after opening.

Restoring the original settings
-------------------------------
UVC webcams keep image settings (exposure, white balance, ...) in the driver after
the program ends, so other apps would see a dark, manually exposed camera.  On
``open()`` the current values are snapshotted *before* anything is changed and
written to a small JSON state file; ``release()`` puts back every property whose
value differs from the snapshot (also ones changed in the driver dialog) and deletes
the state file.  If the program was killed hard, the state file survives and the
next ``open()`` (or ``python event_camera_demo.py --restore-camera``) uses it as the
original values.  The file holds one entry per physical camera (keyed by its DirectShow
device path), so switching between cameras never loses another camera's originals.

Many DSHOW drivers report -1 for CAP_PROP_AUTO_EXPOSURE (mode not readable).  In
that case, if we switched to manual exposure, auto exposure is switched back on at
release - the factory default of practically every webcam.
"""
import dataclasses
import json
import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .clock import now_us
from .config import SimConfig
from .devices import CameraInfo, list_cameras

_FPS_WINDOW = 30  # number of frame timestamps used for measured_fps

# Persistent image-control properties that are snapshotted and restored.  Stream
# format properties (FOURCC, size, fps) are per-session and need no restoring.
_RESTORE_PROPS = (
    "AUTO_EXPOSURE", "EXPOSURE", "AUTOFOCUS", "FOCUS", "AUTO_WB", "WB_TEMPERATURE",
    "GAIN", "BRIGHTNESS", "CONTRAST", "SATURATION", "SHARPNESS", "GAMMA", "HUE",
    "BACKLIGHT", "ZOOM", "PAN", "TILT", "IRIS",
)
# auto flag -> (value property it controls, value meaning "auto on")
_AUTO_FLAGS = {
    "AUTO_EXPOSURE": ("EXPOSURE", 0.75),   # DSHOW: 0.75 auto, 0.25 manual
    "AUTOFOCUS": ("FOCUS", 1.0),
    "AUTO_WB": ("WB_TEMPERATURE", 1.0),
}
_UNREADABLE = -1.0

STATE_FILE = Path(__file__).resolve().parent.parent / ".camera_original_settings.json"


def _prop_id(name: str) -> int:
    return getattr(cv2, "CAP_PROP_" + name)


def _exp_ms(e: float) -> str:
    """DSHOW exposure (log2 seconds) as readable text, e.g. -5 -> '31.2 ms'."""
    return f"{1000.0 * 2.0 ** e:.1f} ms"


def _auto_is_on(flag: str, value: float) -> bool:
    on = _AUTO_FLAGS[flag][1]
    return value >= 0.5 if on == 0.75 else value != 0


def _read_state_file() -> dict:
    """{device key: saved entry} from STATE_FILE ({} if missing or unreadable)."""
    try:
        data = json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}
    if isinstance(data.get("devices"), dict):
        return dict(data["devices"])
    if "original" in data:  # single-camera format of earlier versions
        return {f"index:{data.get('camera_index', 0)}": data}
    return {}


def _write_state_file(devs: dict) -> None:
    try:
        if devs:
            STATE_FILE.write_text(json.dumps({"devices": devs}, indent=2))
        else:
            STATE_FILE.unlink(missing_ok=True)
    except OSError as e:
        print(f"[camera] could not write {STATE_FILE}: {e}")


def _fourcc_str(v: float) -> str:
    try:
        code = int(v)
        s = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
        return s if s.isprintable() and code != 0 else str(code)
    except Exception:
        return str(v)


class Camera:
    def __init__(self, cfg: SimConfig):
        """Store the configuration only; nothing is opened until ``open()``."""
        self.cfg = cfg
        self.cap = None
        self.reported_fps = 0.0
        self.frame_size = (cfg.cam_width, cfg.cam_height)  # (w, h); actual after open()
        self._stamps = deque(maxlen=_FPS_WINDOW)
        self._warned = False
        self._original = None          # {prop name: value} snapshot taken before any set()
        self._forced_manual_ae = False  # we switched exposure to manual
        self._lock = threading.RLock()  # release() may be called from a console-close thread
        self.max_fps = 0.0              # real frame-rate capability (measured by calibration)
        self.exposure_mode = "default"  # human-readable, for the on-screen label
        self._on_tick = None            # GUI event pump during calibration
        self.device = None              # CameraInfo of the open camera
        self.cameras = []               # all cameras found at the last open()

    # ------------------------------------------------------------------ properties
    @property
    def is_open(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def name(self) -> str:
        return self.device.name if self.device else f"camera {self.cfg.camera_index}"

    @property
    def measured_fps(self) -> float:
        """Frame rate over the last ~30 frame timestamps; 0.0 until two frames were read."""
        n = len(self._stamps)
        if n < 2:
            return 0.0
        span_us = self._stamps[-1] - self._stamps[0]
        return (n - 1) * 1e6 / span_us if span_us > 0 else 0.0

    # ------------------------------------------------------------------ open / configure
    def _open_device(self):
        """cv2.VideoCapture on the configured index, or None (message printed)."""
        idx = self.cfg.camera_index
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        except Exception as e:
            print(f"[camera] VideoCapture failed: {e}")
            return None
        if cap is None or not cap.isOpened():
            print(f"[camera] could not open camera {idx} ({self.name})")
            if cap is not None:
                cap.release()
            return None
        return cap

    def _restart_stream(self) -> bool:
        """Restart the stream with a fresh exposure state.

        Some webcams (seen on an integrated laptop camera) keep the slow frame rate their
        auto exposure picked in dim light (~12 fps) for the whole stream, even after
        switching to manual.  Setting an explicit exposure, handing control back to auto
        and reopening clears that; manual mode is then applied to the fresh stream.
        """
        cap = self.cap
        if cap is not None:
            try:
                cap.set(cv2.CAP_PROP_EXPOSURE, self.cfg.cam_exposure)
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            except Exception:
                pass
            cap.release()
        self.cap = self._open_device()
        return self.cap is not None

    def _apply_settings(self, verbose: bool = True) -> None:
        """Stream format and image controls from the config (best effort)."""
        cfg, cap = self.cfg, self.cap
        rows = []  # (name, requested, set() returned, actual)

        def setp(name, prop, value, fmt=None):
            fmt = fmt or (lambda v: f"{v:g}")
            ret = "-"
            try:
                ret = str(bool(cap.set(prop, value)))
            except Exception as e:
                ret = f"err({type(e).__name__})"
            try:
                actual = cap.get(prop)
            except Exception:
                actual = float("nan")
            rows.append((name, fmt(value), ret, fmt(actual)))

        if cfg.cam_manual_exposure:
            # Before the format: the stream (re)starts with manual exposure already set.
            self._forced_manual_ae = True
            self._save_state()
            exp0 = cfg.cam_calib_exposure_min if cfg.cam_auto_calibrate else cfg.cam_exposure
            setp("auto_exposure (0.25=manual)", cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            setp("exposure (log2 s)", cv2.CAP_PROP_EXPOSURE, exp0)
            self.exposure_mode = f"manual {_exp_ms(exp0)}"
        # MJPG: many USB webcams only offer 640x480@60 as MJPG over DSHOW.  Cameras
        # without MJPG simply stay on YUY2.
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        setp("FOURCC", cv2.CAP_PROP_FOURCC, fourcc, _fourcc_str)
        setp("width", cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_width)
        setp("height", cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_height)
        setp("fps", cv2.CAP_PROP_FPS, cfg.cam_fps)
        if cfg.cam_disable_autofocus:
            setp("autofocus", cv2.CAP_PROP_AUTOFOCUS, 0)
        if cfg.cam_disable_auto_wb:
            setp("auto_wb", cv2.CAP_PROP_AUTO_WB, 0)

        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        except Exception:
            w = h = 0
            self.reported_fps = 0.0
        if w > 0 and h > 0:
            self.frame_size = (w, h)
        if not verbose:
            return
        print("[camera] property                      requested   set()    actual")
        for name, req, ret, act in rows:
            print(f"[camera] {name:<28} {req:>10} {ret:>8} {act:>9}")
        print(f"[camera] frame size {self.frame_size[0]}x{self.frame_size[1]}, "
              f"driver-reported fps {self.reported_fps:g} (real rate is measured below)")
        print("[camera] Press 's' to open the driver settings dialog - set power-line "
              "frequency (anti-flicker) to 50 Hz (Germany).")

    def _resolve_device(self) -> CameraInfo:
        self.cameras = list_cameras()
        idx = self.cfg.camera_index
        return next((c for c in self.cameras if c.index == idx), CameraInfo(idx, f"camera {idx}"))

    def open(self, on_tick=None) -> bool:
        """Open camera ``cfg.camera_index`` and apply the settings from the config.

        Returns True if frames can be read.  Prints a requested-vs-actual table and,
        with ``cam_auto_calibrate``, the exposure calibration (``on_tick`` as in
        ``calibrate_exposure``).
        """
        self.release()
        cfg = self.cfg
        self.device = self._resolve_device()
        print(f"[camera] opening camera {self.device.index}: {self.device.name}")
        self.cap = self._open_device()
        if self.cap is None:
            return False
        self._stamps.clear()
        self._take_snapshot()
        if cfg.cam_manual_exposure and not self._restart_stream():
            return False
        self._apply_settings()

        # A read test, so a dead camera is reported here and the real size is known.
        ok, gray, _ = self.read()
        if not ok:
            print("[camera] opened, but no frame could be read")
            return False
        self.frame_size = (gray.shape[1], gray.shape[0])
        self._stamps.clear()  # warm-up frame does not count for fps
        if cfg.cam_manual_exposure and cfg.cam_auto_calibrate:
            self.calibrate_exposure(on_tick=on_tick)
        return True

    def switch_to(self, index: int, on_tick=None) -> bool:
        """Close the current camera (restoring its settings) and open camera ``index``.

        If that fails, the previous camera is opened again and False is returned.
        """
        old = self.cfg.camera_index
        self.release()
        self.cfg.camera_index = index
        if self.open(on_tick=on_tick):
            return True
        print(f"[camera] switching to camera {index} failed - back to camera {old}")
        self.release()
        self.cfg.camera_index = old
        self.open(on_tick=on_tick)
        return False

    def next_camera_index(self) -> int:
        """Index of the camera after the current one (wraps), from a fresh device list."""
        cams = list_cameras()
        if not cams:
            return self.cfg.camera_index
        idxs = sorted(c.index for c in cams)
        cur = self.cfg.camera_index
        return next((i for i in idxs if i > cur), idxs[0])

    # ------------------------------------------------------------------ exposure calibration
    def _measure(self, n_skip: int = 4, n_avg: int = 3):
        """Drop ``n_skip`` frames (setting takes effect), return (mean, clipped fraction)."""
        means, clipped = [], []
        for i in range(n_skip + n_avg):
            ok, g, _ = self.read()
            self._tick()
            if not ok:
                return None
            if i >= n_skip:
                means.append(float(g.mean()))
                clipped.append(float(np.count_nonzero(g >= 250)) / g.size)
        return sum(means) / len(means), max(clipped)

    def _measure_fps(self, n: int = 12) -> float:
        t0 = time.perf_counter()
        for _ in range(n):
            if not self.read()[0]:
                return 0.0
        return n / (time.perf_counter() - t0)

    def _tick(self) -> None:
        if self._on_tick is not None:
            self._on_tick()

    def calibrate_exposure(self, restart: bool = False, on_tick=None) -> str:
        """Choose the shortest manual exposure that gives a usable image within one
        frame time; fall back to auto exposure if the scene is too dark for that.

        Short exposure = little motion blur and full frame rate, and manual mode
        avoids the global event bursts auto exposure causes.  ``restart=True`` (used
        by the 'c' hotkey) first restarts the stream so a frame rate lowered by
        auto exposure is not inherited.  ``on_tick`` is called after every frame
        read (the GUI passes its event pump, so the window stays responsive during
        the few seconds this takes).  Returns the mode text.
        """
        self._on_tick = on_tick
        try:
            return self._calibrate_exposure(restart)
        finally:
            self._on_tick = None

    def _calibrate_exposure(self, restart: bool) -> str:
        cfg = self.cfg
        if self.cap is None:
            return self.exposure_mode
        if restart:
            if not self._restart_stream():
                return self.exposure_mode
            self._apply_settings(verbose=False)
        cap = self.cap
        AE, EXP = cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE
        print("[calib] calibrating exposure - keep the scene as it will be during the demo ...")
        self._forced_manual_ae = True
        self._save_state()
        cap.set(AE, 0.25)

        lo, hi = int(cfg.cam_calib_exposure_min), int(cfg.cam_calib_exposure_max)
        # Real frame-rate capability, measured at the shortest exposure (not limited by it).
        cap.set(EXP, lo)
        self._measure(n_skip=10, n_avg=1)
        self.max_fps = self._measure_fps()
        if self.max_fps > 0:
            hi = min(hi, math.floor(math.log2(1.0 / self.max_fps)))  # exposure must fit a frame

        rows, chosen, best = [], None, None
        for e in range(lo, hi + 1):
            cap.set(EXP, e)
            res = self._measure()
            if res is None:
                break
            mean, clip = res
            rows.append((e, mean, clip))
            if clip > cfg.cam_calib_max_clipped:
                chosen = best[0] if best else e  # brighter only clips more
                break
            best = (e, mean)
            if mean >= cfg.cam_calib_target_mean:
                chosen = e
                break
        if chosen is None and best is not None and best[1] >= cfg.cam_calib_min_mean:
            chosen = best[0]  # not at target, but usable

        print(f"[calib] max frame rate {self.max_fps:.1f} fps -> longest exposure that fits "
              f"one frame: {_exp_ms(hi)}")
        for e, mean, clip in rows:
            mark = "  <- chosen" if e == chosen else ""
            print(f"[calib]   exposure {e:>3} ({_exp_ms(e):>8}): mean {mean:5.1f}, "
                  f"clipped {clip * 100:4.1f}%{mark}")

        if chosen is not None:
            cap.set(EXP, chosen)
            self.exposure_mode = f"manual {_exp_ms(chosen)}"
            print(f"[calib] using manual exposure {chosen} ({_exp_ms(chosen)})")
        else:
            # Too dark: many webcams also drop their analog gain in manual mode.
            orig_exp = (self._original or {}).get("EXPOSURE", _UNREADABLE)
            if orig_exp != _UNREADABLE:
                cap.set(EXP, orig_exp)
            cap.set(AE, 0.75)
            t_end = time.perf_counter() + 1.5  # let auto exposure converge
            while time.perf_counter() < t_end and self.read()[0]:
                self._tick()
            self.exposure_mode = "AUTO (too dark for manual)"
            best_txt = f"best manual mean {best[1]:.0f}" if best else "no usable frame"
            print(f"[calib] WARNING: scene too dark for a manual exposure within one frame "
                  f"({best_txt}, need >= {cfg.cam_calib_min_mean:.0f}). Using AUTO exposure: "
                  "lighting changes will cause whole-image event bursts and the frame rate "
                  "may drop. More light on the scene fixes this - press 'c' to recalibrate.")
        self._stamps.clear()
        self._warned = False
        return self.exposure_mode

    # ------------------------------------------------------------------ capture
    def read(self):
        """Grab one frame. Returns ``(ok, gray_uint8 (H, W) or None, t_us)``.

        ``t_us`` is taken right after ``grab()`` (before the slower decode in
        ``retrieve()``) so it is as close to the capture instant as possible.
        """
        cap = self.cap
        if cap is None or not cap.isOpened():
            return False, None, now_us()
        try:
            grabbed = cap.grab()
            t_us = now_us()
            if not grabbed:
                return False, None, t_us
            ok, frame = cap.retrieve()
        except Exception:
            return False, None, now_us()
        if not ok or frame is None:
            return False, None, t_us
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.dtype != np.uint8:
            gray = frame.astype(np.uint8)
        else:
            gray = frame
        self._stamps.append(t_us)
        self._warn_if_slow()
        return True, gray, t_us

    def _warn_if_slow(self) -> None:
        """Once, after a full window of frames, hint at the usual cause of a low frame rate."""
        if getattr(self, "_warned", False) or len(self._stamps) < _FPS_WINDOW:
            return
        self._warned = True
        measured = self.measured_fps
        # Compare against what the camera can really do (calibration measures it), not
        # against the requested rate - e.g. many laptop cameras top out at 30 fps.
        target = self.max_fps if self.max_fps > 0 else float(self.cfg.cam_fps)
        if measured > 0 and measured < 0.75 * target:
            print(f"[camera] NOTE: measured fps {measured:.1f} is well below the camera's "
                  f"{target:.0f} fps (driver reports {self.reported_fps:g}). Often caused by auto "
                  "exposure being on or a too-long exposure in dim light; try a brighter "
                  "scene, a lower cam_exposure (e.g. -7 ~ 7.8 ms), or check manual "
                  "exposure in the settings dialog ('s').")

    def open_settings_dialog(self) -> None:
        """Open the driver's own property dialog (best effort, may be a no-op)."""
        if self.cap is None:
            return
        try:
            self.cap.set(cv2.CAP_PROP_SETTINGS, 1)
        except Exception as e:
            print(f"[camera] could not open settings dialog: {e}")

    # ------------------------------------------------------------------ snapshot / restore
    def _take_snapshot(self) -> None:
        """Record the current settings before we change anything.

        A state file left behind by a run that was killed takes precedence: the
        camera then still carries *our* settings, not the user's originals.
        """
        stale = self._load_state()
        if stale is not None:
            self._original, self._forced_manual_ae = stale
            print(f"[camera] previous run did not restore the settings of {self.name} - "
                  f"using the originals saved in {STATE_FILE.name}")
            return
        snap = {}
        for name in _RESTORE_PROPS:
            try:
                snap[name] = float(self.cap.get(_prop_id(name)))
            except Exception:
                pass
        self._original = snap
        self._forced_manual_ae = False
        self._save_state()

    def _device_key(self) -> str:
        return self.device.key if self.device else f"index:{self.cfg.camera_index}"

    def _save_state(self) -> None:
        devs = _read_state_file()
        devs[self._device_key()] = {
            "camera_index": self.cfg.camera_index,
            "name": self.name,
            "forced_manual_auto_exposure": self._forced_manual_ae,
            "original": self._original,
        }
        _write_state_file(devs)

    def _load_state(self):
        devs = _read_state_file()
        data = devs.get(self._device_key()) or devs.get(f"index:{self.cfg.camera_index}")
        if data is None:
            return None
        orig = {k: float(v) for k, v in data.get("original", {}).items()}
        return orig, bool(data.get("forced_manual_auto_exposure", False))

    def restore_settings(self) -> bool:
        """Put back the snapshotted settings. Returns True if nothing failed."""
        with self._lock:
            cap, orig = self.cap, self._original
            if cap is None or orig is None:
                return True

            def get(name):
                try:
                    return float(cap.get(_prop_id(name)))
                except Exception:
                    return None

            restored, failed = [], []

            def put(name, value):
                try:
                    ok = bool(cap.set(_prop_id(name), value))
                except Exception:
                    ok = False
                (restored if ok else failed).append(f"{name}={value:g}")

            # Plain properties: only touch the ones that actually changed (unsupported
            # ones read -1 both times and are left alone).
            controlled = {val for val, _ in _AUTO_FLAGS.values()}
            plain = {n: v for n, v in orig.items()
                     if n not in _AUTO_FLAGS and n not in controlled and get(n) not in (None, v)}

            flags_off, values, flags_on = [], [], []
            for flag, (val, on_value) in _AUTO_FLAGS.items():
                o_flag, o_val = orig.get(flag, _UNREADABLE), orig.get(val, _UNREADABLE)
                if o_flag == _UNREADABLE:
                    # Mode not readable. Only act if we switched it to manual ourselves:
                    # restore the value, then turn auto back on (webcam factory default).
                    if flag == "AUTO_EXPOSURE" and self._forced_manual_ae:
                        if o_val != _UNREADABLE:
                            values.append((val, o_val))
                        flags_on.append((flag, on_value))
                elif _auto_is_on(flag, o_flag):
                    # Auto was on: setting the value would switch some drivers to
                    # manual, so put the value back first and re-enable auto last.
                    if o_val != _UNREADABLE and get(val) not in (None, o_val):
                        values.append((val, o_val))
                    if get(flag) != o_flag or values and values[-1][0] == val:
                        flags_on.append((flag, o_flag))
                else:
                    # Auto was off: switch to manual first so the value sticks.
                    if get(flag) not in (None, o_flag):
                        flags_off.append((flag, o_flag))
                    if o_val != _UNREADABLE and get(val) not in (None, o_val):
                        values.append((val, o_val))

            for n, v in flags_off + values + list(plain.items()) + flags_on:
                put(n, v)

            if restored:
                print("[camera] restored original settings: " + ", ".join(restored))
            if failed:
                print("[camera] WARNING: could not restore: " + ", ".join(failed)
                      + f" (originals kept in {STATE_FILE.name})")
                return False
            devs = _read_state_file()
            devs.pop(self._device_key(), None)
            devs.pop(f"index:{self.cfg.camera_index}", None)
            _write_state_file(devs)
            self._original = None
            self._forced_manual_ae = False
            return True

    def release(self) -> None:
        """Restore the original settings and release the device.

        Safe to call repeatedly, from another thread, or when never opened.
        """
        with self._lock:
            try:
                self.restore_settings()
            except Exception as e:
                print(f"[camera] restoring settings failed: {e}")
            cap, self.cap = self.cap, None
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._stamps.clear()
            self._warned = False


def restore_from_state_file(cfg: SimConfig) -> None:
    """Restore settings left behind by a run that was killed (``--restore-camera``)."""
    devs = _read_state_file()
    if not devs:
        print("[camera] nothing to restore - no saved settings found.")
        return
    cams = list_cameras()
    for key, entry in devs.items():
        info = next((c for c in cams if c.key == key), None)
        if info is None and key.startswith("index:"):
            idx = int(key.split(":", 1)[1])
            info = next((c for c in cams if c.index == idx), CameraInfo(idx, f"camera {idx}"))
        if info is None:
            print(f"[camera] {entry.get('name', key)} is not connected - its saved settings "
                  "are kept; connect it and run --restore-camera again.")
            continue
        cam = Camera(dataclasses.replace(cfg, camera_index=info.index))
        cam.device = info
        cap = cv2.VideoCapture(info.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"[camera] could not open camera {info.index} ({info.name})")
            continue
        cam.cap = cap
        state = cam._load_state()
        if state is None:
            cap.release()
            continue
        cam._original, cam._forced_manual_ae = state
        print(f"[camera] restoring {info.name} ...")
        cam.release()
