"""Black-box tests of evsim.buffer.EventRingBuffer against SPEC.md. Run: python tests/test_buffer.py"""
import os
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evsim import EVENT_DTYPE, empty_events  # noqa: E402
from evsim.buffer import EventRingBuffer  # noqa: E402


def mk(ts, start_id=0):
    """Event batch with the given (non-decreasing) timestamps; x encodes a running id for identification."""
    ts = np.asarray(ts, dtype=np.int64)
    ev = np.empty(len(ts), dtype=EVENT_DTYPE)
    ev["t"] = ts
    ids = np.arange(start_id, start_id + len(ts))
    ev["x"] = ids % 65536
    ev["y"] = (ids // 65536) % 65536
    ev["p"] = np.where(ids % 2 == 0, 1, -1)
    return ev


def brute_window(all_ev, newest, dur_us, a, b):
    keep = all_ev[all_ev["t"] >= newest - dur_us]
    return keep[(keep["t"] >= a) & (keep["t"] < b)]


def test_append_and_window():
    buf = EventRingBuffer(duration_s=10.0, initial_capacity=64)
    ev = mk(np.arange(100) * 1000)
    buf.append(ev[:50])
    buf.append(ev[50:])
    assert len(buf) == 100
    w = buf.window(10_000, 20_000)
    assert w.dtype == EVENT_DTYPE
    assert np.array_equal(w, ev[10:20])
    assert np.array_equal(buf.window(-10, 10**9), ev)


def test_window_half_open():
    buf = EventRingBuffer(duration_s=10.0, initial_capacity=16)
    ev = mk([100, 200, 300])
    buf.append(ev)
    assert buf.window(100, 300)["t"].tolist() == [100, 200]
    assert buf.window(100, 301)["t"].tolist() == [100, 200, 300]
    assert buf.window(101, 300)["t"].tolist() == [200]
    assert len(buf.window(200, 200)) == 0
    assert len(buf.window(301, 1000)) == 0
    assert len(buf.window(0, 100)) == 0


def test_window_with_duplicate_timestamps():
    buf = EventRingBuffer(duration_s=10.0, initial_capacity=16)
    ev = mk([100, 100, 200, 200, 200, 300])
    buf.append(ev)
    assert np.array_equal(buf.window(200, 300), ev[2:5])
    assert np.array_equal(buf.window(100, 200), ev[0:2])
    buf.append(mk([300, 300], 6))   # equal to newest_t is allowed
    assert len(buf) == 8


def test_latest():
    buf = EventRingBuffer(duration_s=10.0, initial_capacity=16)
    ev = mk([100, 200, 300])
    buf.append(ev)
    assert buf.latest(200)["t"].tolist() == [200, 300]       # 100 < t <= 300
    assert buf.latest(199)["t"].tolist() == [200, 300]
    assert buf.latest(201)["t"].tolist() == [100, 200, 300]
    assert buf.latest(1)["t"].tolist() == [300]
    assert buf.latest(10_000).tolist() == ev.tolist()
    assert buf.latest(200).dtype == EVENT_DTYPE


def test_eviction_older_than_duration():
    buf = EventRingBuffer(duration_s=0.001, initial_capacity=64)   # 1000 us
    assert buf.duration_us == 1000
    t = np.arange(0, 5001, 100)
    ev = mk(t)
    for i in range(0, len(ev), 7):
        buf.append(ev[i:i + 7])
    assert buf.newest_t == 5000
    assert buf.oldest_t == 4000, buf.oldest_t   # t < newest - duration evicted; t == newest - duration kept
    assert len(buf) == 11
    assert buf.window(0, 3999).size == 0
    assert buf.window(0, 10**9)["t"].tolist() == list(range(4000, 5001, 100))


def test_wraparound_matches_bruteforce():
    rng = np.random.default_rng(0)
    dur_us = 1000
    buf = EventRingBuffer(duration_s=dur_us * 1e-6, initial_capacity=16)
    all_ev = empty_events(0)
    t = 0
    nid = 0
    for it in range(400):
        n = int(rng.integers(1, 4))
        ts = t + np.sort(rng.integers(0, 600, n))
        t = int(ts[-1])
        ev = mk(ts, nid)
        nid += n
        buf.append(ev)
        all_ev = np.concatenate([all_ev, ev])
        newest = buf.newest_t
        assert newest == t
        for _ in range(3):
            a = int(rng.integers(newest - 1500, newest + 50))
            b = a + int(rng.integers(0, 1500))
            got = buf.window(a, b)
            ref = brute_window(all_ev, newest, dur_us, a, b)
            assert np.array_equal(got, ref), (it, a, b, len(got), len(ref))
        assert np.array_equal(buf.latest(400), all_ev[(all_ev["t"] > newest - 400) & (all_ev["t"] <= newest)])
    assert buf.capacity <= 32, "retained set is small (~6-14), so at most one growth step expected"


def test_growth_preserves_order():
    buf = EventRingBuffer(duration_s=100.0, initial_capacity=16, max_capacity=1 << 20)
    ev = mk(np.arange(1000) * 10)
    for i in range(0, 1000, 13):
        buf.append(ev[i:i + 13])
    assert len(buf) == 1000
    assert buf.capacity >= 1000
    assert buf.overwritten == 0
    assert np.array_equal(buf.window(0, 10**9), ev)
    assert np.array_equal(buf.window(2500, 3000), ev[250:300])


def test_growth_after_wrap_preserves_order():
    # fill + evict so that the physical head is mid-array, then force growth
    buf = EventRingBuffer(duration_s=0.001, initial_capacity=16, max_capacity=1 << 20)   # 1000 us
    all_ev = empty_events(0)
    t, nid = 0, 0
    for _ in range(30):                     # ~10 events retained, head wanders
        ev = mk([t, t + 100], nid)
        nid += 2
        t += 200
        buf.append(ev)
        all_ev = np.concatenate([all_ev, ev])
    ev = mk(np.full(40, t), nid)            # 40 simultaneous events: retained set > 16 -> grow
    nid += 40
    buf.append(ev)
    all_ev = np.concatenate([all_ev, ev])
    assert buf.capacity >= 32
    assert np.array_equal(buf.window(0, 10**9), brute_window(all_ev, t, 1000, 0, 10**9))


def test_max_capacity_overwrite():
    buf = EventRingBuffer(duration_s=100.0, initial_capacity=16, max_capacity=32)
    ev = mk(np.arange(100) * 10)
    for i in range(0, 100, 10):
        buf.append(ev[i:i + 10])
    assert len(buf) == 32
    assert buf.capacity == 32
    assert buf.overwritten == 68, buf.overwritten
    assert np.array_equal(buf.window(0, 10**9), ev[-32:])
    assert buf.oldest_t == int(ev["t"][-32]) and buf.newest_t == int(ev["t"][-1])


def test_single_batch_larger_than_max_capacity_keeps_newest():
    buf = EventRingBuffer(duration_s=100.0, initial_capacity=16, max_capacity=32)
    ev = mk(np.arange(100) * 10)
    buf.append(ev)
    assert len(buf) == 32
    assert np.array_equal(buf.window(0, 10**9), ev[-32:])
    assert buf.capacity <= 32


def test_empty_buffer_queries():
    buf = EventRingBuffer(duration_s=1.0, initial_capacity=16)
    assert len(buf) == 0
    assert buf.newest_t is None and buf.oldest_t is None
    for out in (buf.window(0, 10**9), buf.latest(1000), buf.window(5, 5)):
        assert isinstance(out, np.ndarray) and out.dtype == EVENT_DTYPE and out.shape == (0,)
    assert buf.overwritten == 0


def test_empty_batch_is_noop():
    buf = EventRingBuffer(duration_s=1.0, initial_capacity=16)
    buf.append(empty_events(0))
    assert len(buf) == 0 and buf.newest_t is None
    buf.append(mk([10, 20, 30]))
    buf.append(empty_events(0))
    assert len(buf) == 3 and buf.newest_t == 30 and buf.oldest_t == 10


def test_out_of_order_batch_raises():
    buf = EventRingBuffer(duration_s=1.0, initial_capacity=16)
    buf.append(mk([100, 200, 300]))
    try:
        buf.append(mk([250, 400], 3))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for batch older than newest_t")
    assert len(buf) == 3 and buf.newest_t == 300, "failed append must not modify the buffer"
    buf.append(mk([300, 400], 3))   # equal to newest_t is fine
    assert len(buf) == 5


def test_len_newest_oldest_clear():
    buf = EventRingBuffer(duration_s=1.0, initial_capacity=16)
    buf.append(mk([5, 6, 7]))
    assert len(buf) == 3 and buf.oldest_t == 5 and buf.newest_t == 7
    assert isinstance(buf.newest_t, (int, np.integer))
    buf.clear()
    assert len(buf) == 0 and buf.newest_t is None and buf.oldest_t is None
    assert buf.window(0, 100).size == 0
    buf.append(mk([1, 2], 10))     # usable after clear, even with t older than before
    assert len(buf) == 2


def test_window_returns_copy():
    buf = EventRingBuffer(duration_s=1.0, initial_capacity=16)
    buf.append(mk([10, 20, 30]))
    w = buf.window(0, 100)
    w["x"][:] = 999
    assert buf.window(0, 100)["x"].tolist() == [0, 1, 2]


def test_default_construction():
    buf = EventRingBuffer()
    assert buf.duration_us == 2_000_000
    assert buf.capacity >= 1
    assert len(buf) == 0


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
