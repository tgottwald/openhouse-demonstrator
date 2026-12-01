"""Black-box tests of evsim.sensor against SPEC.md. Run: python tests/test_sensor.py (or pytest)."""
import os
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evsim import SimConfig, EVENT_DTYPE  # noqa: E402
from evsim.sensor import EventSensor, linlog, inv_linlog  # noqa: E402

T0 = 1_000_000
DT = 33_333
BASE = np.float32(np.log(100.0))


# ----------------------------------------------------------------------------- helpers
def const(h, w, v=BASE):
    return np.full((h, w), v, dtype=np.float32)


def started(cfg, h=8, w=8, v=BASE):
    """Sensor already initialised with a uniform frame at T0 (returns 0 events)."""
    s = EventSensor(cfg)
    ev = s.process_log(const(h, w, v), T0)
    assert len(ev) == 0, "first call must return an empty batch"
    return s


def tk(k, dt=DT):
    return T0 + k * dt


def counts(ev, h, w, p=None):
    m = np.zeros((h, w), dtype=np.int64)
    sel = ev if p is None else ev[ev["p"] == p]
    np.add.at(m, (sel["y"].astype(int), sel["x"].astype(int)), 1)
    return m


def check_batch(ev, t_prev, t_now, h, w):
    assert isinstance(ev, np.ndarray) and ev.ndim == 1
    assert ev.dtype == EVENT_DTYPE, ev.dtype
    assert ev["t"].dtype == np.int64
    if len(ev) == 0:
        return
    t = ev["t"]
    assert t.min() >= t_prev and t.max() <= t_now, (t.min(), t.max(), t_prev, t_now)
    assert np.all(np.diff(t) >= 0), "events not sorted by t"
    assert ev["x"].max() < w and ev["y"].max() < h
    assert set(np.unique(ev["p"]).tolist()) <= {-1, 1}


# ----------------------------------------------------------------------------- core model
def test_static_scene_no_events():
    s = started(SimConfig.ideal())
    for k in range(1, 40):
        ev = s.process_log(const(8, 8), tk(k))
        assert len(ev) == 0, f"static scene produced {len(ev)} events at frame {k}"


def test_first_call_returns_empty_and_dtype():
    s = EventSensor(SimConfig.ideal())
    assert s.ref is None
    ev = s.process_log(const(8, 8), T0)
    assert len(ev) == 0 and ev.dtype == EVENT_DTYPE
    assert s.ref is not None and s.ref.shape == (8, 8) and s.ref.dtype == np.float32


def test_slow_ramp_accumulates():
    # +0.05 log/frame for 10 frames (total +0.5), C = 0.2.
    # The OLD frame-difference code compared consecutive frames only (0.05 < 0.2) and emitted 0 events here.
    cfg = SimConfig.ideal(c_on=0.2, c_off=0.2)
    s = started(cfg)
    ref0 = s.ref.copy()
    allev = []
    for k in range(1, 11):
        L = (BASE + np.float32(0.05 * k)) * np.ones((8, 8), np.float32)
        ev = s.process_log(L, tk(k))
        check_batch(ev, tk(k - 1), tk(k), 8, 8)
        allev.append(ev)
    ev = np.concatenate(allev)
    assert len(ev) == 2 * 64, len(ev)
    assert np.all(ev["p"] == 1)
    assert np.all(counts(ev, 8, 8) == 2)
    assert np.allclose(s.ref, ref0 + 0.4, atol=1e-5), s.ref[0, 0] - ref0[0, 0]


def test_step_on_three_events_and_timestamps():
    cfg = SimConfig.ideal(c_on=0.2, c_off=0.2)
    s = started(cfg)
    ref0 = s.ref.copy()
    ev = s.process_log(const(8, 8, BASE + np.float32(0.65)), tk(1))
    check_batch(ev, T0, tk(1), 8, 8)
    assert len(ev) == 3 * 64
    assert np.all(ev["p"] == 1)
    assert np.all(counts(ev, 8, 8) == 3)
    assert np.allclose(s.ref, ref0 + 0.6, atol=1e-5)
    for (x, y) in [(0, 0), (3, 5), (7, 7)]:
        sel = ev[(ev["x"] == x) & (ev["y"] == y)]
        t = np.sort(sel["t"])
        expect = [T0 + int(round(a * DT)) for a in (0.2 / 0.65, 0.4 / 0.65, 0.6 / 0.65)]
        assert np.all(np.abs(t - np.array(expect)) <= 1), (t.tolist(), expect)


def test_step_off_symmetry():
    cfg = SimConfig.ideal(c_on=0.2, c_off=0.2)
    s = started(cfg)
    ref0 = s.ref.copy()
    ev = s.process_log(const(8, 8, BASE - np.float32(0.65)), tk(1))
    check_batch(ev, T0, tk(1), 8, 8)
    assert len(ev) == 3 * 64
    assert np.all(ev["p"] == -1)
    assert np.all(counts(ev, 8, 8) == 3)
    assert np.allclose(s.ref, ref0 - 0.6, atol=1e-5)
    sel = np.sort(ev[(ev["x"] == 2) & (ev["y"] == 2)]["t"])
    expect = [T0 + int(round(a * DT)) for a in (0.2 / 0.65, 0.4 / 0.65, 0.6 / 0.65)]
    assert np.all(np.abs(sel - np.array(expect)) <= 1), (sel.tolist(), expect)


def test_below_threshold_step_no_event_then_pending_accumulates():
    s = started(SimConfig.ideal())
    ev = s.process_log(const(8, 8, BASE + np.float32(0.15)), tk(1))
    assert len(ev) == 0
    ev = s.process_log(const(8, 8, BASE + np.float32(0.25)), tk(2))
    assert len(ev) == 64 and np.all(ev["p"] == 1)


def test_event_dtype_bounds_and_sorted_random_motion():
    rng = np.random.default_rng(1)
    h = w = 64
    s = started(SimConfig.ideal(), h, w)
    lo, hi = np.log(20.0), np.log(220.0)
    total = 0
    for k in range(1, 8):
        L = rng.uniform(lo, hi, (h, w)).astype(np.float32)
        ev = s.process_log(L, tk(k))
        assert ev.dtype == EVENT_DTYPE and ev["t"].dtype == np.int64
        check_batch(ev, tk(k - 1), tk(k), h, w)
        total += len(ev)
        # many distinct timestamps => sortedness is a real test
        if k == 1:
            assert len(np.unique(ev["t"])) > 100
    assert total > 1000


def test_per_pixel_independence():
    cfg = SimConfig.ideal()
    s = started(cfg, 16, 16)
    L = const(16, 16)
    L[5, 3] += 0.25     # y=5, x=3  -> 1 ON
    L[2, 10] -= 0.25    # y=2, x=10 -> 1 OFF
    ev = s.process_log(L, tk(1))
    assert len(ev) == 2
    on = ev[ev["p"] == 1]
    off = ev[ev["p"] == -1]
    assert len(on) == 1 and (int(on["x"][0]), int(on["y"][0])) == (3, 5)
    assert len(off) == 1 and (int(off["x"][0]), int(off["y"][0])) == (10, 2)


def test_non_increasing_timestamp_does_not_crash():
    s = started(SimConfig.ideal())
    ev = s.process_log(const(8, 8, BASE + np.float32(0.3)), T0)  # dt = 0 -> treated as 1 us
    assert ev.dtype == EVENT_DTYPE
    assert len(ev) == 0 or (ev["t"].min() >= T0 - 1 and ev["t"].max() <= T0 + 1)


def test_threshold_change_at_runtime():
    cfg = SimConfig.ideal(c_on=0.2, c_off=0.2)
    s = started(cfg)
    cfg.c_on = 0.4
    ev = s.process_log(const(8, 8, BASE + np.float32(0.65)), tk(1))
    assert np.all(counts(ev, 8, 8, +1) == 1) and len(ev) == 64
    cfg.c_off = 0.3
    ev = s.process_log(const(8, 8, BASE + np.float32(0.0)), tk(2))
    # ref = base+0.4, L = base: delta -0.4 -> 1 OFF at C_off=0.3
    assert np.all(counts(ev, 8, 8, -1) == 1) and len(ev) == 64


# ----------------------------------------------------------------------------- refractory
def _refr_cfg(on=True):
    return SimConfig.ideal(refractory_enabled=on, refractory_us=100_000)


def test_refractory_limits_then_pending_fires_later():
    cfg = _refr_cfg(True)
    s = started(cfg)
    ref0 = s.ref.copy()
    ev = s.process_log(const(8, 8, BASE + np.float32(0.65)), tk(1))
    assert np.all(counts(ev, 8, 8) == 1) and len(ev) == 64, len(ev)
    assert np.all(ev["p"] == 1)
    assert np.allclose(s.ref, ref0 + 0.2, atol=1e-5)
    total = len(ev)
    Lstep = const(8, 8, BASE + np.float32(0.65))
    for k in range(2, 20):
        ev = s.process_log(Lstep, tk(k))
        check_batch(ev, tk(k - 1), tk(k), 8, 8)
        total += len(ev)
    assert total == 3 * 64, total
    assert np.allclose(s.ref, ref0 + 0.6, atol=1e-5)


def test_refractory_off_gives_three_immediately():
    s = started(_refr_cfg(False))
    ev = s.process_log(const(8, 8, BASE + np.float32(0.65)), tk(1))
    assert len(ev) == 3 * 64


# ----------------------------------------------------------------------------- mismatch
def _step_events(cfg, delta=1.0, h=32, w=32):
    s = started(cfg, h, w)
    return s.process_log(const(h, w, BASE + np.float32(delta)), tk(1))


def test_mismatch_enabled_varies_per_pixel():
    cfg = SimConfig.ideal(mismatch_enabled=True, mismatch_sigma=0.1, seed=3)
    ev = _step_events(cfg)
    c = counts(ev, 32, 32)
    assert len(np.unique(c)) > 1, "mismatch should vary event counts across pixels"
    first = np.full((32, 32), -1, np.int64)
    sel = ev[::-1]  # earliest wins when assigned last
    first[sel["y"].astype(int), sel["x"].astype(int)] = sel["t"]
    assert len(np.unique(first)) > 5, "first-event timing should vary across pixels"


def test_mismatch_disabled_identical():
    ev = _step_events(SimConfig.ideal(mismatch_enabled=False, mismatch_sigma=0.1))
    c = counts(ev, 32, 32)
    assert len(np.unique(c)) == 1
    assert len(np.unique(ev["t"])) <= 5 * 3  # same <=5 timestamps (+-1 rounding) for all pixels


def test_mismatch_toggle_at_runtime():
    cfg = SimConfig.ideal(mismatch_enabled=True, mismatch_sigma=0.1, seed=3)
    s = started(cfg, 32, 32)
    cfg.mismatch_enabled = False
    ev = s.process_log(const(32, 32, BASE + np.float32(1.0)), tk(1))
    assert len(np.unique(counts(ev, 32, 32))) == 1


def test_determinism_same_seed():
    def run(seed):
        cfg = SimConfig(seed=seed, shot_noise_rate_hz=5.0, hot_pixel_rate_hz=500.0)
        cfg.prefilter_blur = False
        s = started(cfg, 32, 32)
        rng = np.random.default_rng(0)
        outs = []
        for k in range(1, 6):
            L = (BASE + rng.uniform(-0.5, 0.5, (32, 32))).astype(np.float32)
            outs.append(s.process_log(L, tk(k)))
        return np.concatenate(outs)
    a, b, c = run(7), run(7), run(8)
    assert a.shape == b.shape and np.array_equal(a, b), "same seed must reproduce identical output"
    assert a.shape != c.shape or not np.array_equal(a, c), "different seed should differ"


# ----------------------------------------------------------------------------- noise
def _static_events(cfg, h=64, w=64, slices=30, v=BASE):
    s = started(cfg, h, w, v)
    allev = []
    for k in range(1, slices + 1):
        ev = s.process_log(const(h, w, v), tk(k))
        check_batch(ev, tk(k - 1), tk(k), h, w)
        allev.append(ev)
    return s, np.concatenate(allev)


def test_noise_off_exactly_zero():
    cfg = SimConfig.ideal(shot_noise_rate_hz=50.0, hot_pixel_rate_hz=1000.0)
    _, ev = _static_events(cfg)
    assert len(ev) == 0


def test_shot_noise_when_enabled():
    cfg = SimConfig.ideal(shot_noise_enabled=True, shot_noise_rate_hz=50.0, seed=1)
    s, ev = _static_events(cfg, slices=10)
    assert len(ev) > 100, len(ev)
    assert np.allclose(s.ref, BASE), "shot noise must not change ref"
    assert set(np.unique(ev["p"]).tolist()) == {-1, 1}


def test_shot_noise_rate_higher_in_dark():
    kw = dict(shot_noise_enabled=True, shot_noise_rate_hz=5.0, seed=2)
    dark = float(linlog(np.array([10.0]))[0])
    bright = float(linlog(np.array([240.0]))[0])
    _, ed = _static_events(SimConfig.ideal(**kw), v=np.float32(dark), slices=10)
    _, eb = _static_events(SimConfig.ideal(**kw), v=np.float32(bright), slices=10)
    assert len(eb) > 0
    assert len(ed) > 2 * len(eb), (len(ed), len(eb))  # expected ratio ~6


def test_hot_pixels_concentrated():
    cfg = SimConfig.ideal(hot_pixels_enabled=True, hot_pixel_count=8, hot_pixel_rate_hz=1000.0, seed=4)
    _, ev = _static_events(cfg, slices=30)
    assert len(ev) > 100
    pix = set(zip(ev["x"].tolist(), ev["y"].tolist()))
    assert 1 <= len(pix) <= 8, len(pix)


# ----------------------------------------------------------------------------- low-pass
def _lp_first_slice(cfg, dn0, dn1, dt):
    L0 = const(16, 16, linlog(np.array([float(dn0)]))[0])
    L1 = const(16, 16, linlog(np.array([float(dn1)]))[0])
    s = EventSensor(cfg)
    s.process_log(L0, T0)
    ev = s.process_log(L1, T0 + dt)
    return s, ev, L1


def test_lowpass_dark_attenuates_bright_unaffected():
    dt = 5_000
    _, e_ideal, _ = _lp_first_slice(SimConfig.ideal(), 2, 17, dt)
    s, e_lp, L1 = _lp_first_slice(SimConfig.ideal(lowpass_enabled=True), 2, 17, dt)
    assert len(e_lp) < len(e_ideal), (len(e_lp), len(e_ideal))
    assert float(s.L_filt[0, 0]) < float(L1[0, 0]) - 0.1, "L_filt should lag the input in the dark"

    _, b_ideal, _ = _lp_first_slice(SimConfig.ideal(), 100, 200, dt)
    _, b_lp, _ = _lp_first_slice(SimConfig.ideal(lowpass_enabled=True), 100, 200, dt)
    assert abs(len(b_lp) - len(b_ideal)) <= 256, (len(b_lp), len(b_ideal))  # <= 1 event per pixel
    assert len(b_lp) >= 0.6 * len(b_ideal)


def test_lowpass_disabled_equals_ideal():
    rng = np.random.default_rng(5)
    cfgA = SimConfig.ideal()
    cfgB = SimConfig.ideal(lowpass_enabled=True)
    cfgB.lowpass_enabled = False
    sa, sb = started(cfgA, 16, 16), started(cfgB, 16, 16)
    for k in range(1, 6):
        L = (BASE + rng.uniform(-0.6, 0.6, (16, 16))).astype(np.float32)
        ea, eb = sa.process_log(L, tk(k)), sb.process_log(L, tk(k))
        assert np.array_equal(ea, eb)
    assert np.array_equal(sa.L_filt, sb.L_filt)


# ----------------------------------------------------------------------------- linlog
def test_linlog_basic_values():
    k = 20.0
    assert abs(float(linlog(np.array([255.0]))[0]) - np.log(255.0)) < 1e-6
    assert abs(float(linlog(np.array([0.0]))[0]) - (np.log(k) - 1.0)) < 1e-6
    assert linlog(np.zeros((3, 4), np.uint8)).dtype == np.float32
    assert linlog(np.zeros((3, 4), np.uint8)).shape == (3, 4)
    assert abs(float(linlog(np.array([20.0]))[0]) - np.log(20.0)) < 1e-6


def test_linlog_continuity_and_slope_at_knee():
    d = 0.05
    lo = linlog(np.array([20.0 - d, 20.0], dtype=np.float64)).astype(np.float64)
    hi = linlog(np.array([20.0, 20.0 + d], dtype=np.float64)).astype(np.float64)
    slope_l = (lo[1] - lo[0]) / d
    slope_r = (hi[1] - hi[0]) / d
    assert abs(slope_l - 0.05) / 0.05 < 0.01, slope_l
    assert abs(slope_r - slope_l) / slope_l < 0.01, (slope_l, slope_r)
    a, b = linlog(np.array([19.999, 20.001])).astype(np.float64)
    assert abs((b - a) - 0.002 / 20.0) < 1e-5


def test_linlog_monotonic_and_lut_equals_float():
    u8 = np.arange(256, dtype=np.uint8)
    Lu = linlog(u8)
    assert np.all(np.diff(Lu) > 0)
    Lf = linlog(np.arange(256, dtype=np.float32))
    assert np.allclose(Lu, Lf, atol=1e-6)
    Lk = linlog(u8, 30.0)
    assert np.allclose(Lk[30:], np.log(np.arange(30, 256)), atol=1e-5)
    assert abs(Lk[0] - (np.log(30.0) - 1.0)) < 1e-5


def test_inv_linlog_roundtrip():
    x = np.concatenate([np.arange(0, 256, dtype=np.float32), np.linspace(0, 255, 997, dtype=np.float32)])
    for knee in (20.0, 35.0):
        y = inv_linlog(linlog(x, knee), knee)
        assert np.allclose(y, x, rtol=1e-4, atol=1e-3), np.abs(y - x).max()
        assert y.min() >= 0
    assert inv_linlog(np.array([-5.0], np.float32))[0] >= 0


# ----------------------------------------------------------------------------- process_frame
def test_process_frame_uint8_prefilter_on_off():
    for blur in (False, True):
        cfg = SimConfig.ideal(prefilter_blur=blur)
        s = EventSensor(cfg)
        a = np.full((32, 32), 50, np.uint8)
        b = np.full((32, 32), 150, np.uint8)
        ev = s.process_frame(a, T0)
        assert len(ev) == 0 and ev.dtype == EVENT_DTYPE
        ev = s.process_frame(b, T0 + DT)
        assert ev.dtype == EVENT_DTYPE and len(ev) > 0, f"blur={blur}"
        check_batch(ev, T0, T0 + DT, 32, 32)
        assert set(np.unique(ev["p"]).tolist()) == {1}


def test_process_frame_prefilter_smooths():
    img = np.zeros((32, 32), np.uint8)
    img[::2, ::2] = 255
    so = EventSensor(SimConfig.ideal(prefilter_blur=False))
    sn = EventSensor(SimConfig.ideal(prefilter_blur=True))
    so.process_frame(img, T0)
    sn.process_frame(img, T0)
    assert not np.allclose(so.ref, sn.ref), "prefilter should change the initial log image"


# ----------------------------------------------------------------------------- reset / shape
def test_reset_and_shape_change():
    s = started(SimConfig.ideal())
    ev = s.process_log(const(8, 8, BASE + np.float32(0.5)), tk(1))
    assert len(ev) > 0
    s.reset()
    ev = s.process_log(const(8, 8, BASE + np.float32(2.0)), tk(2))
    assert len(ev) == 0
    ev = s.process_log(const(8, 8, BASE + np.float32(2.0)), tk(3))
    assert len(ev) == 0
    ev = s.process_log(const(16, 12, BASE), tk(4))   # shape change -> re-init
    assert len(ev) == 0 and s.ref.shape == (16, 12)
    ev = s.process_log(const(16, 12, BASE + np.float32(0.3)), tk(5))
    assert len(ev) == 16 * 12
    assert ev["x"].max() == 11 and ev["y"].max() == 15


# ----------------------------------------------------------------------------- overflow
def test_buffer_overflow_drops_and_grows():
    cfg = SimConfig.ideal(initial_event_capacity=16)
    h = w = 32
    s = started(cfg, h, w)
    cap0 = s.capacity
    assert cap0 == 16
    full = 3 * h * w
    up, down = const(h, w, BASE + np.float32(0.65)), const(h, w, BASE)
    ev = s.process_log(up, tk(1))
    assert s.last_dropped > 0
    assert len(ev) <= cap0
    assert len(ev) + s.last_dropped == full, (len(ev), s.last_dropped)
    assert s.capacity > cap0
    caps = [s.capacity]
    ok = False
    k = 1
    for k in range(2, 40):
        ev = s.process_log(down if k % 2 == 0 else up, tk(k))   # ref is updated even when dropping
        caps.append(s.capacity)
        check_batch(ev, tk(k - 1), tk(k), h, w)
        if s.last_dropped == 0:
            assert len(ev) == full, len(ev)
            ok = True
            break
    assert ok, "capacity never grew enough to hold a full slice"
    assert caps == sorted(caps)
    # stays stable afterwards
    ev = s.process_log(up if (k + 1) % 2 else down, tk(k + 1))
    assert s.last_dropped == 0 and len(ev) == full


# ----------------------------------------------------------------------------- runner
def _main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    tests.sort(key=lambda nf: nf[1].__code__.co_firstlineno)
    fails = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception:
            fails += 1
            print(f"FAIL  {n}")
            traceback.print_exc(limit=4)
    print(f"\n{len(tests) - fails}/{len(tests)} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_main())
