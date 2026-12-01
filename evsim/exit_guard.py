"""Make sure cleanup (camera settings restore) runs on every way the demo can end.

Covered:
  * q / ESC, exceptions, Ctrl+C          -> the main loop's ``finally``
  * Ctrl+Break                           -> turned into KeyboardInterrupt
  * closing the console window, logoff,  -> Windows console control handler: asks the
    shutdown                                main loop to stop and waits (max ~4 s, Windows
                                            kills the process after ~5 s) for cleanup
  * normal interpreter exit              -> atexit fallback
Not coverable: hard kills (Task Manager "End task", taskkill /F, power loss).  For
those the camera module keeps the original settings in a state file and restores
them on the next start (or with ``--restore-camera``).
"""
import atexit
import signal
import sys
import threading

_CTRL_CLOSE_EVENT, _CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT = 2, 5, 6


class ExitGuard:
    def __init__(self, cleanup):
        """``cleanup`` must be idempotent and thread-safe (``Camera.release`` is)."""
        self._cleanup = cleanup
        self.stop_requested = threading.Event()
        self._done = threading.Event()
        self._handler_ref = None  # keep the ctypes callback alive

    def install(self) -> "ExitGuard":
        atexit.register(self.run_cleanup)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, self._on_break)
        if sys.platform == "win32":
            self._install_console_handler()
        return self

    def run_cleanup(self) -> None:
        try:
            self._cleanup()
        finally:
            self._done.set()

    def _on_break(self, signum, frame):
        raise KeyboardInterrupt

    def _install_console_handler(self) -> None:
        import ctypes
        from ctypes import wintypes

        HandlerRoutine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def handler(event):
            if event not in (_CTRL_CLOSE_EVENT, _CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT):
                return False  # Ctrl+C / Ctrl+Break: let Python handle it
            self.stop_requested.set()
            # Give the main loop time to leave and clean up on its own thread ...
            if not self._done.wait(3.0):
                self.run_cleanup()  # ... otherwise do it from here (last resort)
            return False

        self._handler_ref = HandlerRoutine(handler)
        if not ctypes.windll.kernel32.SetConsoleCtrlHandler(self._handler_ref, True):
            print("[exit] could not install console close handler")
