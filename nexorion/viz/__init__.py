"""Visualization helpers (matplotlib).  Imported lazily; optional at runtime."""

from __future__ import annotations

from .plots import (
    matplotlib_available,
    plot_ground_tracks,
    plot_schedule_gantt,
    plot_benchmark,
    plot_method_comparison,
)

__all__ = [
    "matplotlib_available",
    "plot_ground_tracks",
    "plot_schedule_gantt",
    "plot_benchmark",
    "plot_method_comparison",
]
