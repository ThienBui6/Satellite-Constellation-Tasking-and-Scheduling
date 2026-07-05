"""Quantum layer: QAOA solver and warm-start extraction."""

from __future__ import annotations

from .qaoa import QAOAComponentResult, solve_qaoa_component, qaoa_available
from .warmstart import WarmStart, build_warm_start
from .backends import QAOABackend, StatevectorBackend, PrimitiveBackend, make_backend

__all__ = [
    "QAOAComponentResult",
    "solve_qaoa_component",
    "qaoa_available",
    "WarmStart",
    "build_warm_start",
    "QAOABackend",
    "StatevectorBackend",
    "PrimitiveBackend",
    "make_backend",
]
