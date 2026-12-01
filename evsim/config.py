"""Shared parameters and the event record type.

All modules read the same SimConfig instance. The main loop mutates it at runtime
(thresholds, noise toggles); EventSensor reads it on every process call.
"""
from dataclasses import dataclass, fields

import numpy as np

# One event: t = microseconds since program start, x/y = pixel, p = +1 (ON) / -1 (OFF).
EVENT_DTYPE = np.dtype([("t", np.int64), ("x", np.uint16), ("y", np.uint16), ("p", np.int8)])


def empty_events(n: int = 0) -> np.ndarray:
    return np.empty(n, dtype=EVENT_DTYPE)


NOISE_FLAGS = (
    "mismatch_enabled",
    "refractory_enabled",
    "shot_noise_enabled",
    "hot_pixels_enabled",
    "lowpass_enabled",
)


@dataclass
class SimConfig:
    # ---- camera ----
    camera_index: int = 0               # used if the preferred camera is not connected
    # Start with the first camera whose name contains this (case-insensitive) if it is
    # connected - the external C920 needs ~8x shorter exposure than the laptop camera
    # (less motion blur).  "" = always use camera_index.  --camera overrides both.
    camera_preferred: str = "C920"
    cam_width: int = 640
    cam_height: int = 480
    cam_fps: int = 60                   # requested; the real maximum is measured at startup
    cam_manual_exposure: bool = True
    cam_exposure: float = -7.0          # DSHOW: log2 seconds, -7 ~ 1/128 s (used if no auto-calibration)
    cam_disable_autofocus: bool = True
    cam_disable_auto_wb: bool = True
    # Exposure auto-calibration (startup and hotkey 'c'): pick the SHORTEST manual
    # exposure that is bright enough and still fits into one frame time; if none is,
    # fall back to the camera's auto exposure (works, but lighting changes cause
    # global event bursts and the frame rate may drop).
    cam_auto_calibrate: bool = True
    cam_calib_target_mean: float = 70.0   # wanted mean gray level (0..255)
    cam_calib_min_mean: float = 35.0      # below this, manual exposure counts as too dark
    cam_calib_max_clipped: float = 0.05   # max fraction of saturated (>= 250) pixels
    cam_calib_exposure_min: int = -11     # sweep range, log2 seconds (-11 ~ 0.5 ms)
    cam_calib_exposure_max: int = -3      # hard upper limit (-3 = 125 ms)

    # ---- sensor core ----
    c_on: float = 0.2                   # ON threshold in log units
    c_off: float = 0.2                  # OFF threshold in log units
    c_min: float = 0.05                 # hotkey limits / step
    c_max: float = 1.0
    c_step: float = 0.05
    linlog_knee_dn: float = 20.0        # linear below this gray level (0..255), log above
    prefilter_blur: bool = True         # cheap 3x3 Gaussian on the uint8 frame (process_frame only)
    initial_event_capacity: int = 1 << 21  # per-slice event buffer, grows x2 after an overflow

    # ---- non-idealities (each toggleable at runtime) ----
    mismatch_enabled: bool = True
    mismatch_sigma: float = 0.03        # C_pix = C * (1 + N(0, sigma)), fixed per pixel
    refractory_enabled: bool = True
    refractory_us: int = 1000
    shot_noise_enabled: bool = True
    # per pixel at full brightness (255 DN). Real DVS background activity is ~0.01-0.1 Hz;
    # 0.1 here gave ~200k ev/s on a still scene, drowning the "still = black" message.
    shot_noise_rate_hz: float = 0.01
    shot_noise_dark_factor: float = 10.0  # rate at 0 DN = rate_hz * dark_factor (linear in between)
    hot_pixels_enabled: bool = True
    hot_pixel_count: int = 8
    hot_pixel_rate_hz: float = 100.0
    lowpass_enabled: bool = True
    lowpass_cutoff_hz_max: float = 200.0  # cutoff at 255 DN, proportional to linear intensity
    lowpass_cutoff_hz_min: float = 1.0    # floor so black pixels still respond
    seed: int = 0

    # ---- event storage ----
    buffer_duration_s: float = 2.0

    # ---- display ----
    window_name: str = "Event Camera Demo"
    display_index: int = 0              # 0 = primary monitor, 1.. = others left to right
    fullscreen: bool = True

    # helpers ---------------------------------------------------------------
    @classmethod
    def ideal(cls, **overrides) -> "SimConfig":
        """Config with every non-ideality and the prefilter OFF (used by tests)."""
        cfg = cls(**overrides)
        for f in NOISE_FLAGS:
            if f not in overrides:
                setattr(cfg, f, False)
        if "prefilter_blur" not in overrides:
            cfg.prefilter_blur = False
        return cfg

    def any_noise(self) -> bool:
        return any(getattr(self, f) for f in NOISE_FLAGS)

    def set_all_noise(self, on: bool) -> None:
        for f in NOISE_FLAGS:
            setattr(self, f, on)

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
