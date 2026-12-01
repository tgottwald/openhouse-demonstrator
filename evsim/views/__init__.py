"""Visualization modes. See base.py for the View interface."""


def make_views(cfg):
    """Instantiate all views in hotkey / cycling order: e, t, d, i, p, r.

    Imports are lazy so that importing ``evsim.views`` stays cheap and light-weight.
    """
    from .events_decay import EventsDecayView
    from .time_surface import TimeSurfaceView
    from .spacetime3d import SpaceTimeView
    from .reconstruction import ReconstructionView
    from .pixel_scope import PixelScopeView
    from .replay import ReplayView

    return [EventsDecayView(cfg), TimeSurfaceView(cfg), SpaceTimeView(cfg),
            ReconstructionView(cfg), PixelScopeView(cfg), ReplayView(cfg)]
