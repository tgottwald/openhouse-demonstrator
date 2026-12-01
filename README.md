# Event Camera Demonstrator

An open-house demo that simulates an **event camera** (Dynamic Vision Sensor, DVS) with an
ordinary webcam. Instead of whole frames, each pixel reports only *changes* in brightness:
ON events (brighter, blue) and OFF events (darker, red), each with its own timestamp. A
still scene stays black; motion lights up.

The window shows the normal camera image next to one of six event visualizations, with
live statistics underneath (event rate, bandwidth compared with video, active pixels).

## Run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) on Windows (DirectShow webcam).

```powershell
uv sync
uv run python event_camera_demo.py
```

| Option | Effect |
|---|---|
| `--camera 1` / `--camera c920` | start with a camera, by index or part of its name |
| `--display 1` | go fullscreen on monitor 1 (0 = primary) |
| `--list-cameras`, `--list-displays` | show what was found |
| `--restore-camera` | restore webcam settings after a crashed run |

On startup the exposure is calibrated automatically. Good lighting gives a short exposure,
which means less motion blur and the full frame rate. When the demo exits, the webcam's
original settings are restored.

## Keys

| Key | Action |
|---|---|
| `e` `t` `d` `i` `p` `r` | views: events, time surface, 3D space-time, image reconstruction, pixel scope, slow-motion replay |
| `m` / Tab, `[` `]` | next view, adjust the view's parameter |
| mouse click | pick a pixel and open the pixel scope |
| `+` `-` | contrast threshold up / down |
| `n`, `1`–`5` | all noise models on/off, single noise models |
| space | freeze |
| `c` | recalibrate exposure (after the lighting changes) |
| `w` | switch webcam |
| `f` | move to the next monitor |
| `s` | driver settings dialog (set anti-flicker to 50 Hz) |
| `h` | reset the event-rate record |
| `q` / Esc | quit |

## Project layout

- `event_camera_demo.py`: entry point and main loop
- `evsim/sensor.py`: DVS pixel model: log intensity, per-pixel thresholds, refractory period, noise, photoreceptor low-pass (numba)
- `evsim/camera.py`, `devices.py`: webcam control, exposure calibration, restoring settings
- `evsim/views/`: the visualizations; `stats.py`: statistics panel; `render.py`, `displays.py`: screen layout and monitors
- `tests/`: run each file directly, e.g. `uv run python tests/test_sensor.py`

Event timestamps are interpolated between webcam frames (about 30 fps). A real event
camera resolves individual microseconds.
