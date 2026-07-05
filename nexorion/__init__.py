"""Nexorion - Hybrid quantum-classical satellite constellation tasking & scheduling.

A reference implementation of the architecture described in the Nexorion Spacetech
white paper (NEXORION-STRAT-WP-2026-001, Section 3.2):

    multi-satellite / multi-request tasking
        -> QUBO Hamiltonian (slewing, downlink contention, eclipse, priority)
        -> QAOA warm-start  (quantum layer, NISQ-era)
        -> classical MILP refinement
        -> schedule, with graceful fall-back to pure-classical operation.

The package is organised as a set of layers that can be used independently:

    nexorion.orbital     SGP4 propagation, eclipse, access-window generation
    nexorion.model       scenario / constellation / request data model
    nexorion.scheduling  conflict-graph scheduling problem + QUBO builder
    nexorion.quantum     QAOA solver and warm-start extraction
    nexorion.classical   MILP solver and greedy heuristic baseline
    nexorion.hybrid      orchestration, fall-back, real-time re-planning
    nexorion.benchmark   hybrid-vs-classical benchmarking harness
    nexorion.viz         matplotlib visualisations
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
