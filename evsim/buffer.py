"""Time-bounded ring buffer of events (structured ``EVENT_DTYPE`` records).

The buffer keeps the most recent ``duration_s`` seconds of events so that later
features (time surface, 3D space-time view, replay, ...) can query arbitrary
time windows without the producer having to know about them.

Layout
------
Events are stored in one preallocated structured array used as a circular
queue: ``_head`` is the slot of the oldest event, ``_n`` the number of stored
events.  Chronologically, event *i* lives in slot ``(_head + i) % capacity``,
so the content is at most two contiguous slices ("segments") of the array.
Because batches are appended in non-decreasing time order, both segments (and
their concatenation) are sorted by ``t``, which makes every query a binary
search.

Note on binary search: ``np.searchsorted`` copies a non-contiguous input
(``arr["t"]`` of a structured array is strided), which would cost O(N) per
query.  A small bisect over the strided view (about log2(N) scalar reads) is
used instead; everything that touches many events (copy-in, copy-out,
eviction) is plain vectorised slicing.

Memory: 13 bytes per event (``EVENT_DTYPE`` is packed), ``initial_capacity``
slots are allocated up front and the array doubles when needed, up to
``max_capacity``.
"""
from bisect import bisect_left, bisect_right

import numpy as np

from .config import EVENT_DTYPE, empty_events


_S = EVENT_DTYPE.itemsize  # 13 bytes (packed)


def _copy_events(dst: np.ndarray, dst_i: int, src: np.ndarray) -> None:
    """dst[dst_i:dst_i+len(src)] = src, done as a raw byte copy.

    Numpy field-wise assignment of the packed 13-byte record dtype is ~10x
    slower than copying the same memory through uint8 views.  Both arrays must
    be 1-D and C-contiguous (slices of the ring array are).
    """
    n = len(src)
    if n:
        dst.view(np.uint8)[dst_i * _S:(dst_i + n) * _S] = src.view(np.uint8)


class EventRingBuffer:
    """Circular buffer holding the last ``duration_s`` seconds of events.

    Parameters
    ----------
    duration_s : retention time; events older than ``newest_t - duration`` are evicted
        on every ``append``.
    initial_capacity : number of event slots allocated at construction.
    max_capacity : hard upper limit (default 1<<24 = 16.7M events, ~218 MB at 13 bytes each); beyond it the oldest events are overwritten
        (and counted in ``overwritten``).
    """

    def __init__(self, duration_s: float = 2.0, initial_capacity: int = 1 << 20,
                 max_capacity: int = 1 << 24):
        if duration_s <= 0:
            raise ValueError("duration_s must be > 0")
        if max_capacity < 1:
            raise ValueError("max_capacity must be >= 1")
        self._duration_us = int(round(duration_s * 1e6))
        self._max_capacity = int(max_capacity)
        cap = max(1, min(int(initial_capacity), self._max_capacity))
        self._buf = np.empty(cap, dtype=EVENT_DTYPE)
        self._head = 0          # slot of the oldest event
        self._n = 0             # number of stored events
        self._newest_t = None   # t of the newest event ever appended since clear() (python int)
        self._overwritten = 0

    # ------------------------------------------------------------------ properties
    def __len__(self) -> int:
        return self._n

    @property
    def duration_us(self) -> int:
        return self._duration_us

    @property
    def capacity(self) -> int:
        """Current number of allocated event slots."""
        return len(self._buf)

    @property
    def max_capacity(self) -> int:
        return self._max_capacity

    @property
    def newest_t(self):
        """Timestamp (us) of the newest stored event, or None when empty."""
        return self._newest_t if self._n else None

    @property
    def oldest_t(self):
        """Timestamp (us) of the oldest stored event, or None when empty."""
        if not self._n:
            return None
        return int(self._buf["t"][self._head])

    @property
    def overwritten(self) -> int:
        """Cumulative number of events lost because ``max_capacity`` was reached
        (events evicted by age are NOT counted)."""
        return self._overwritten

    # ------------------------------------------------------------------ helpers
    def _segments(self):
        """Return the stored events as two chronological views (first, second);
        the second one is empty unless the content wraps around the array end."""
        cap = len(self._buf)
        end = self._head + self._n
        if end <= cap:
            return self._buf[self._head:end], self._buf[:0]
        return self._buf[self._head:], self._buf[:end - cap]

    def _index_of(self, t: int, right: bool) -> int:
        """Chronological index of the first stored event with ``t_ev >= t``
        (``right=False``) or ``t_ev > t`` (``right=True``); ``len(self)`` if none."""
        if self._n == 0:
            return 0
        search = bisect_right if right else bisect_left
        a, b = self._segments()
        ta = a["t"]
        i = search(ta, t)
        if i < len(ta) or len(b) == 0:
            return i
        return len(ta) + search(b["t"], t)

    @staticmethod
    def _copy_of(src: np.ndarray) -> np.ndarray:
        out = np.empty(len(src), dtype=EVENT_DTYPE)
        _copy_events(out, 0, src)
        return out

    def _copy_range(self, i0: int, i1: int) -> np.ndarray:
        """Copy of chronological index range [i0, i1) (wraparound-safe)."""
        if i1 <= i0:
            return empty_events(0)
        a, b = self._segments()
        na = len(a)
        if i1 <= na:
            return self._copy_of(a[i0:i1])
        if i0 >= na:
            return self._copy_of(b[i0 - na:i1 - na])
        out = np.empty(i1 - i0, dtype=EVENT_DTYPE)
        _copy_events(out, 0, a[i0:])
        _copy_events(out, na - i0, b[:i1 - na])
        return out

    def _drop_oldest(self, k: int) -> None:
        if k <= 0:
            return
        k = min(k, self._n)
        self._head = (self._head + k) % len(self._buf)
        self._n -= k
        if self._n == 0:
            self._head = 0

    def _grow(self, new_cap: int) -> None:
        """Reallocate to ``new_cap`` slots, copying content into chronological order."""
        new = np.empty(new_cap, dtype=EVENT_DTYPE)
        a, b = self._segments()
        _copy_events(new, 0, a)
        _copy_events(new, len(a), b)
        self._buf = new
        self._head = 0

    # ------------------------------------------------------------------ mutation
    def append(self, events: np.ndarray) -> None:
        """Append a batch (1-D ``EVENT_DTYPE`` array sorted ascending by t).

        Batches must arrive in non-decreasing time order: a batch whose first
        timestamp is older than ``newest_t`` raises ``ValueError``.  The sort
        order *within* a batch is the caller's responsibility (not checked, to
        keep the call O(batch) memory copies only).  An empty batch is a no-op.

        After the append, events with ``t < newest_t - duration_us`` are evicted.
        If the retained events do not fit, the array doubles (up to
        ``max_capacity``); at the limit the oldest events are overwritten and
        counted in ``overwritten``.
        """
        if events.dtype != EVENT_DTYPE or events.ndim != 1:
            raise TypeError("events must be a 1-D array of EVENT_DTYPE")
        m = len(events)
        if m == 0:
            return
        t_first = int(events["t"][0])
        t_last = int(events["t"][m - 1])
        if self._newest_t is not None and t_first < self._newest_t:
            raise ValueError(
                f"out-of-order batch: first t={t_first} < newest_t={self._newest_t}")

        # 1) evict by age, both from the stored events and from the incoming batch
        cutoff = t_last - self._duration_us
        self._drop_oldest(self._index_of(cutoff, right=False))
        if t_first < cutoff:
            events = events[bisect_left(events["t"], cutoff):]
            m = len(events)

        # 2) capacity: grow x2 up to max_capacity, else overwrite the oldest
        need = self._n + m
        cap = len(self._buf)
        if need > cap and cap < self._max_capacity:
            new_cap = cap
            while new_cap < need and new_cap < self._max_capacity:
                new_cap *= 2
            self._grow(min(new_cap, self._max_capacity))
            cap = len(self._buf)
        if need > cap:
            excess = need - cap
            self._overwritten += excess
            from_stored = min(excess, self._n)
            self._drop_oldest(from_stored)
            if excess > from_stored:                 # batch alone is bigger than the buffer
                events = events[excess - from_stored:]
                m = len(events)

        # 3) copy in (at most two contiguous slices)
        start = (self._head + self._n) % cap
        first = min(m, cap - start)
        events = np.ascontiguousarray(events)
        _copy_events(self._buf, start, events[:first])
        if first < m:
            _copy_events(self._buf, 0, events[first:])
        self._n += m
        self._newest_t = t_last

    def clear(self) -> None:
        """Remove all events (capacity is kept, ``overwritten`` is reset)."""
        self._head = 0
        self._n = 0
        self._newest_t = None
        self._overwritten = 0

    # ------------------------------------------------------------------ queries
    def window(self, t_start_us: int, t_end_us: int) -> np.ndarray:
        """Copy of all stored events with ``t_start_us <= t < t_end_us``, in
        chronological order.  Empty array if nothing matches."""
        if self._n == 0 or t_end_us <= t_start_us:
            return empty_events(0)
        i0 = self._index_of(int(t_start_us), right=False)
        i1 = self._index_of(int(t_end_us), right=False)
        return self._copy_range(i0, i1)

    def latest(self, duration_us: int) -> np.ndarray:
        """Copy of the events with ``newest_t - duration_us < t <= newest_t``."""
        if self._n == 0:
            return empty_events(0)
        newest = self._newest_t
        i0 = self._index_of(newest - int(duration_us), right=True)
        return self._copy_range(i0, self._n)
