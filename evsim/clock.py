"""Monotonic microsecond clock shared by all modules (time origin = module import)."""
import time

_T0_NS = time.perf_counter_ns()


def now_us() -> int:
    """Microseconds since program start (int, monotonic, from perf_counter_ns)."""
    return (time.perf_counter_ns() - _T0_NS) // 1000
