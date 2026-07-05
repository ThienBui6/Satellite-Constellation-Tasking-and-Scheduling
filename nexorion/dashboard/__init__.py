"""Interactive Dash dashboard for the Nexorion scheduling engine.

A lightweight, STK-style mission workbench: edit a scenario in real time, watch
the constellation propagate on a 2-D map, scrub/play time across the planning
horizon, and run the hybrid scheduler on demand.

Launch with ``python -m nexorion.dashboard`` or ``nexorion ui``.
"""

from __future__ import annotations

__all__ = ["run"]


def run(*args, **kwargs):
    """Lazy entry point so importing the package doesn't require Dash."""
    from .app import run as _run
    return _run(*args, **kwargs)
