"""Webcam event-camera (DVS) simulator - open-house demonstrator.

Shows the camera image next to one of several event-camera visualizations (views), a live
statistics strip underneath, and a status/key-hint line at the bottom.

Run:  python event_camera_demo.py                  (C920 if connected, see camera_preferred)
      python event_camera_demo.py --camera 1        (start with camera index 1)
      python event_camera_demo.py --camera c920      (or by part of its name)
      python event_camera_demo.py --list-cameras     (show the cameras found)
      python event_camera_demo.py --display 1        (fullscreen on monitor 1; 0 = primary)
      python event_camera_demo.py --list-displays    (show the monitors found)
      python event_camera_demo.py --restore-camera   (only restore webcam settings
                                                     left behind by a killed run)
While running, 'w' switches to the next webcam and 'f' moves the window to the next monitor.
"""
import argparse
import time

import numpy as np

from evsim import SimConfig
from evsim.config import EVENT_DTYPE
from evsim.views import make_views
from evsim.views.base import FrameContext
from evsim.stats import StatsTracker, StatsPanel
from evsim.render import Renderer
from evsim.displays import list_monitors, get_monitor
from evsim.camera import Camera, restore_from_state_file
from evsim.devices import list_cameras, find_camera
from evsim.exit_guard import ExitGuard
from evsim.sensor import EventSensor
from evsim.buffer import EventRingBuffer

LEGEND = """Keys:
  q / ESC   quit
  + / -     raise / lower both contrast thresholds
  n         all noise models on/off
  1 mismatch   2 refractory   3 shot noise   4 hot pixels   5 photoreceptor low-pass
  b         prefilter blur on/off
  space     freeze / unfreeze
  c         recalibrate camera exposure (after lighting changes)
  s         camera driver settings dialog
  w         switch to the next webcam (e.g. laptop <-> external)
  f         move the window to the next monitor
Views:
  e events (decay)  t time surface  d 3D space-time  i image reconstruction
  p pixel scope     r replay
  m / Tab   next view
  [ / ]     adjust the current view's parameter
  mouse     left click picks a pixel (crosshair) and opens the pixel scope
  h         reset the stats peak/record"""

POWERLINE_HINT = ("Press 's' to open the driver settings dialog - set power-line frequency "
                  "(anti-flicker) to 50 Hz (Germany).")

NOISE_KEYS = {
    ord("1"): ("mismatch_enabled", "pixel mismatch"),
    ord("2"): ("refractory_enabled", "refractory period"),
    ord("3"): ("shot_noise_enabled", "shot noise"),
    ord("4"): ("hot_pixels_enabled", "hot pixels"),
    ord("5"): ("lowpass_enabled", "photoreceptor low-pass"),
}


def _flag(on, letter):
    return letter.upper() if on else letter.lower()


def make_status(cfg, ev_rate, sim_fps, cam_fps):
    noise = " ".join((
        _flag(cfg.mismatch_enabled, "m"),
        _flag(cfg.refractory_enabled, "r"),
        _flag(cfg.shot_noise_enabled, "s"),
        _flag(cfg.hot_pixels_enabled, "h"),
        _flag(cfg.lowpass_enabled, "l"),
    ))
    if ev_rate >= 1e6:
        rate = f"{ev_rate / 1e6:.2f}M"
    elif ev_rate >= 1e3:
        rate = f"{ev_rate / 1e3:.0f}k"
    else:
        rate = f"{ev_rate:.0f}"
    return (f"C_on/off={cfg.c_on:.2f}/{cfg.c_off:.2f} | noise: {noise} (lowercase=off) | "
            f"blur:{'on' if cfg.prefilter_blur else 'off'} | {rate} ev/s | "
            f"sim {sim_fps:.0f} fps | cam {cam_fps:.0f} fps")


def _clamp_c(cfg, delta):
    for name in ("c_on", "c_off"):
        v = getattr(cfg, name) + delta
        setattr(cfg, name, round(min(cfg.c_max, max(cfg.c_min, v)), 4))


def _parse_args():
    ap = argparse.ArgumentParser(description="Webcam event-camera (DVS) simulator")
    ap.add_argument("--camera", metavar="INDEX|NAME",
                    help="camera to start with: index (0, 1, ...) or part of its name")
    ap.add_argument("--list-cameras", action="store_true", help="list the cameras and exit")
    ap.add_argument("--display", type=int, metavar="N",
                    help="monitor for the fullscreen window: 0 = primary, 1.. = others")
    ap.add_argument("--list-displays", action="store_true", help="list the monitors and exit")
    ap.add_argument("--restore-camera", action="store_true",
                    help="only restore webcam settings left behind by a killed run")
    return ap.parse_args()


def select_camera(cfg, spec=None, cams=None) -> bool:
    """Set ``cfg.camera_index``: ``spec`` (--camera) if given, else the preferred camera
    if connected, else keep the configured index.  False if ``spec`` matches nothing."""
    if spec is None and not cfg.camera_preferred:
        return True
    cams = list_cameras() if cams is None else cams
    if spec is not None:
        found = find_camera(spec, cams)
        if found is None:
            print(f"Error: no camera matches '{spec}'. Found:")
            for c in cams:
                print(f"  {c.index}: {c.name}")
            return False
        cfg.camera_index = found.index
        return True
    found = find_camera(cfg.camera_preferred, cams)
    if found is not None:
        cfg.camera_index = found.index
    else:
        print(f"[camera] preferred camera '{cfg.camera_preferred}' not connected - "
              f"using camera {cfg.camera_index}")
    return True


def main():
    args = _parse_args()
    cfg = SimConfig()
    if args.restore_camera:
        restore_from_state_file(cfg)  # after a hard kill: put back the saved settings
        return
    if args.list_cameras:
        cams = list_cameras()
        for c in cams:
            print(f"  {c.index}: {c.name}")
        if not cams:
            print("  no cameras found")
        return
    if args.list_displays:
        for m in list_monitors():
            print(f"  {m.describe()}")
        return
    if not select_camera(cfg, args.camera):
        return
    if args.display is not None:
        cfg.display_index = args.display
    monitor = get_monitor(cfg.display_index)  # also sets DPI awareness (before any window)
    cam = Camera(cfg)
    # Restores the original camera settings on every exit path (see evsim/exit_guard.py).
    guard = ExitGuard(cam.release).install()
    if not cam.open():
        print("Error: could not open webcam.")
        guard.run_cleanup()
        return
    others = [c for c in cam.cameras if c.index != cfg.camera_index]
    if others:
        print("Other cameras ('w' switches): "
              + ", ".join(f"{c.index}: {c.name}" for c in others))
    sensor = EventSensor(cfg)
    ring = EventRingBuffer(cfg.buffer_duration_s, max_capacity=1 << 24)  # <= ~220 MB
    renderer = Renderer(cfg, monitor=monitor)
    renderer.camera_name = cam.name
    renderer.open_window()
    monitors = list_monitors()
    if len(monitors) > 1:
        print(f"Window on display {monitor.describe()} - 'f' moves it. Displays: "
              + "; ".join(m.describe() for m in monitors))
    print(LEGEND)
    print(POWERLINE_HINT)

    views = make_views(cfg)
    by_key = {v.key: v for v in views}
    current = by_key.get("e", views[0])
    tracker = StatsTracker(cfg)
    stats_panel = StatsPanel(cfg)

    frozen = False
    gray = None
    events = None
    ev_rate = 0.0           # EMA of events/s
    t_prev_us = None        # previous frame timestamp (None: first frame after (re)start)
    t_cur_us = 0
    selected = None        # (x, y) camera pixel picked by mouse click
    ctx = None
    n_iter = 0
    t_fps0 = time.perf_counter()
    sim_fps = 0.0
    empty = np.empty(0, dtype=EVENT_DTYPE)

    def reset_views():
        for v in views:
            v.reset()

    def activate(v):
        nonlocal current
        current = v
        if ctx is not None:
            v.on_activate(ctx)

    try:
        while not guard.stop_requested.is_set():
            ok, g, t_us = cam.read()
            if not ok:
                print("Error: could not read frame from webcam.")
                break

            dt_us = 0
            if not frozen:
                gray = g
                events = sensor.process_frame(gray, t_us)
                ring.append(events)
                if t_prev_us is not None and t_us > t_prev_us:
                    dt_us = int(t_us - t_prev_us)
                    inst = len(events) / (dt_us * 1e-6)
                    ev_rate = inst if ev_rate == 0.0 else ev_rate + 0.1 * (inst - ev_rate)
                t_prev_us = t_us
                t_cur_us = t_us

            n_iter += 1
            now = time.perf_counter()
            if now - t_fps0 >= 1.0:
                sim_fps = n_iter / (now - t_fps0)
                n_iter = 0
                t_fps0 = now

            if gray is not None:
                ctx = FrameContext(
                    cfg=cfg, gray=gray, events=empty if frozen else events, t_us=t_cur_us,
                    dt_us=0 if frozen else dt_us, ring=ring, sensor=sensor, frozen=frozen,
                    selected_pixel=selected, new_data=not frozen)
                for v in views:
                    v.update(ctx, active=(v is current))
                tracker.update(ctx, cam.measured_fps, sim_fps)
                status = make_status(cfg, ev_rate, sim_fps, cam.measured_fps)
                param = current.param_text()
                if param:
                    status += f" | {param}"
                label = (f"SIMULATED from webcam (~{cam.measured_fps:.0f} fps, "
                         f"exposure {cam.exposure_mode})")
                canvas = renderer.compose(ctx, current, tracker, stats_panel, status, label,
                                          frozen=frozen)
                renderer.show(canvas)

            key = renderer.poll_key(1)
            if renderer.window_closed():
                break
            click = renderer.pop_click()
            if click is not None:
                selected = click
                if ctx is not None:
                    ctx.selected_pixel = selected
                pv = by_key.get("p")
                if pv is not None:
                    activate(pv)
                print(f"selected pixel: {selected}")
            if key == 255:
                continue
            if key in (27, ord("q")):
                break
            elif key in (ord("+"), ord("="), 43):
                _clamp_c(cfg, cfg.c_step)
                print(f"thresholds: C_on={cfg.c_on:.2f} C_off={cfg.c_off:.2f}")
            elif key in (ord("-"), ord("_")):
                _clamp_c(cfg, -cfg.c_step)
                print(f"thresholds: C_on={cfg.c_on:.2f} C_off={cfg.c_off:.2f}")
            elif key == ord("n"):
                new = not cfg.any_noise()
                cfg.set_all_noise(new)
                print(f"all noise models: {'on' if new else 'off'}")
            elif key in NOISE_KEYS:
                attr, name = NOISE_KEYS[key]
                setattr(cfg, attr, not getattr(cfg, attr))
                print(f"{name}: {'on' if getattr(cfg, attr) else 'off'}")
            elif key == ord("m") or key == 9:
                activate(views[(views.index(current) + 1) % len(views)])
            elif chr(key) in by_key:
                activate(by_key[chr(key)])
            elif key == ord("["):
                current.adjust(-1)
            elif key == ord("]"):
                current.adjust(1)
            elif key == ord("h"):
                tracker.reset_peak()
            elif key == ord("b"):
                cfg.prefilter_blur = not cfg.prefilter_blur
                print(f"prefilter blur: {'on' if cfg.prefilter_blur else 'off'}")
            elif key == ord(" "):
                frozen = not frozen
                if not frozen:
                    sensor.reset()  # avoid one huge burst after the long gap
                    t_prev_us = None
                    reset_views()
                print("frozen" if frozen else "running")
            elif key == ord("c"):
                if ctx is not None:
                    canvas = renderer.compose(ctx, current, tracker, stats_panel,
                                              "calibrating exposure - takes a few seconds ...",
                                              label, frozen=frozen)
                    renderer.show(canvas)
                # pump window events while calibrating (keys pressed meanwhile are dropped)
                cam.calibrate_exposure(restart=True, on_tick=lambda: renderer.poll_key(1))
                sensor.reset()  # brightness jumped: start from the new image, no burst
                t_prev_us = None
                reset_views()
            elif key == ord("w"):
                nxt = cam.next_camera_index()
                if nxt == cfg.camera_index:
                    print("[camera] no other camera found")
                    continue
                if ctx is not None:
                    canvas = renderer.compose(ctx, current, tracker, stats_panel,
                                              "switching webcam - takes a few seconds ...",
                                              label, frozen=frozen)
                    renderer.show(canvas)
                    renderer.poll_key(1)
                cam.switch_to(nxt, on_tick=lambda: renderer.poll_key(1))
                renderer.camera_name = cam.name
                # new camera = new scene (maybe a new frame size): start everything fresh
                sensor.reset()
                ring.clear()
                tracker.reset()
                reset_views()
                frozen = False
                gray = ctx = selected = t_prev_us = None
                ev_rate = 0.0
            elif key == ord("f"):
                monitors = list_monitors()  # fresh: a projector may have been plugged in
                if len(monitors) < 2:
                    print("[display] only one monitor found")
                    continue
                cur = renderer.monitor.index if renderer.monitor else 0
                nxt = monitors[(cur + 1) % len(monitors)]
                cfg.display_index = nxt.index
                renderer.move_to_monitor(nxt)
                print(f"[display] window moved to display {nxt.describe()}")
            elif key == ord("s"):
                cam.open_settings_dialog()
                print(POWERLINE_HINT)
    finally:
        renderer.close()
        guard.run_cleanup()  # restores camera settings, releases the device


if __name__ == "__main__":
    main()
