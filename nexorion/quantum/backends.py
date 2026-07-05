"""Pluggable QAOA execution backends.

The QAOA layer is written against a small backend interface so the *same*
variational loop runs on:

* :class:`StatevectorBackend` - exact statevector simulation (default; fast,
  noise-free; the right choice for a development/CI prototype),
* :class:`PrimitiveBackend` - any Qiskit V2 primitive pair
  (``EstimatorV2`` + ``SamplerV2``).  This is the bridge to real hardware: the
  local ``StatevectorEstimator`` / ``StatevectorSampler`` exercise exactly the
  same PUB API as ``qiskit-ibm-runtime``'s cloud primitives,
* the :func:`make_backend` factory wires up ``aer`` (local shot-based simulation,
  optional noise) and ``ibm_runtime`` (real IBM Quantum / cloud-simulator
  hardware) when those optional packages and credentials are present, degrading
  gracefully with a clear error when they are not.

A backend exposes two operations: build an energy evaluator ``f(theta) -> <H>``
for the variational optimiser, and ``sample(...)`` the optimised circuit to read
out bitstring probabilities.  Bitstring labels follow Qiskit's big-endian
convention (``label[n-1-i]`` is qubit ``i``), matching the warm-start reader.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class QAOABackend(ABC):
    """Interface every QAOA execution backend implements."""

    name: str = "abstract"
    exact: bool = False  # True if energies are exact (no shot noise)

    @abstractmethod
    def energy_evaluator(self, ansatz, cost_op) -> Callable[[np.ndarray], float]:
        """Return ``f(theta) -> <cost_op>`` for the bound ansatz (no energy offset)."""

    @abstractmethod
    def sample(self, ansatz, params: np.ndarray, shots: int) -> dict[str, float]:
        """Return ``{bitstring: probability}`` for the ansatz at ``params``."""


# --------------------------------------------------------------------------- #
# Exact statevector (default)
# --------------------------------------------------------------------------- #
class StatevectorBackend(QAOABackend):
    """Exact statevector simulation via ``qiskit.quantum_info.Statevector``."""

    name = "statevector"
    exact = True

    def _decomposed(self, ansatz):
        return ansatz.decompose(reps=3)

    def energy_evaluator(self, ansatz, cost_op):
        from qiskit.quantum_info import Statevector
        circ = self._decomposed(ansatz)

        def energy(theta: np.ndarray) -> float:
            sv = Statevector(circ.assign_parameters(theta))
            return float(np.real(sv.expectation_value(cost_op)))

        return energy

    def sample(self, ansatz, params, shots):
        from qiskit.quantum_info import Statevector
        circ = self._decomposed(ansatz).assign_parameters(params)
        return Statevector(circ).probabilities_dict()  # exact probabilities


# --------------------------------------------------------------------------- #
# Generic V2-primitive backend (local primitives or cloud runtime)
# --------------------------------------------------------------------------- #
class PrimitiveBackend(QAOABackend):
    """Runs on any Qiskit V2 ``EstimatorV2`` + ``SamplerV2`` pair.

    ``pass_manager`` (optional) transpiles the ansatz to a hardware ISA and the
    cost operator is mapped onto the resulting layout - the path used for real
    devices.  With no pass manager (local primitives) the circuit runs as-is.
    """

    name = "primitive"
    exact = False

    def __init__(self, estimator, sampler, shots: int = 4096, pass_manager=None):
        self.estimator = estimator
        self.sampler = sampler
        self.shots = shots
        self.pass_manager = pass_manager

    def _prepare(self, ansatz, cost_op):
        circ = ansatz.decompose(reps=3)
        if self.pass_manager is not None:
            isa = self.pass_manager.run(circ)
            isa_op = cost_op.apply_layout(isa.layout)
            return isa, isa_op
        return circ, cost_op

    def energy_evaluator(self, ansatz, cost_op):
        circ, op = self._prepare(ansatz, cost_op)

        def energy(theta: np.ndarray) -> float:
            job = self.estimator.run([(circ, op, [np.asarray(theta)])])
            res = job.result()[0]
            return float(np.asarray(res.data.evs).reshape(-1)[0])

        return energy

    def sample(self, ansatz, params, shots):
        circ, _ = self._prepare(ansatz, cost_op=_identity_like(ansatz))
        meas = circ.copy()
        meas.measure_all()
        job = self.sampler.run([(meas, [np.asarray(params)])], shots=shots or self.shots)
        data = job.result()[0].data
        # measure_all() creates a classical register named 'meas'.
        creg = getattr(data, "meas", None) or next(iter(data.values()))
        counts = creg.get_counts()
        total = sum(counts.values()) or 1
        return {k.replace(" ", ""): v / total for k, v in counts.items()}


def _identity_like(ansatz):
    """A trivial cost operator used only so ``_prepare`` can run for sampling."""
    from qiskit.quantum_info import SparsePauliOp
    return SparsePauliOp.from_list([("I" * ansatz.num_qubits, 0.0)])


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def make_backend(name: str = "statevector", shots: int = 4096, seed: int | None = None,
                 **options) -> QAOABackend:
    """Construct a backend by name.

    Names
    -----
    ``statevector`` : exact local simulation (default).
    ``primitive``   : local Qiskit V2 primitives (StatevectorEstimator/Sampler).
    ``aer``         : local Aer simulation (requires ``qiskit-aer``); pass
                      ``noise_model=...`` in options for noisy simulation.
    ``ibm_runtime`` : real IBM Quantum hardware / cloud simulator (requires
                      ``qiskit-ibm-runtime`` and saved credentials).  Options:
                      ``backend`` (name; default least-busy), ``channel``,
                      ``token``, ``instance``, ``optimization_level``.
    """
    name = (name or "statevector").lower()
    if name == "statevector":
        return StatevectorBackend()

    if name == "primitive":
        from qiskit.primitives import StatevectorEstimator, StatevectorSampler
        est = StatevectorEstimator(seed=seed)
        smp = StatevectorSampler(seed=seed)
        return PrimitiveBackend(est, smp, shots=shots)

    if name == "aer":
        return _make_aer_backend(shots=shots, seed=seed, **options)

    if name == "ibm_runtime":
        return _make_ibm_runtime_backend(shots=shots, **options)

    raise ValueError(f"unknown QAOA backend {name!r}")


def _make_aer_backend(shots=4096, seed=None, noise_model=None, **_):
    try:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "the 'aer' backend requires qiskit-aer (pip install qiskit-aer)"
        ) from exc
    opts = {"backend_options": {"seed_simulator": seed}}
    if noise_model is not None:
        opts["backend_options"]["noise_model"] = noise_model
    return PrimitiveBackend(AerEstimator(options=opts), AerSampler(options=opts), shots=shots)


def _make_ibm_runtime_backend(shots=4096, backend=None, channel=None, token=None,
                              instance=None, optimization_level=1, **_):
    try:  # pragma: no cover - requires credentials + network
        from qiskit_ibm_runtime import (
            QiskitRuntimeService, EstimatorV2, SamplerV2,
        )
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    except Exception as exc:
        raise RuntimeError(
            "the 'ibm_runtime' backend requires qiskit-ibm-runtime "
            "(pip install qiskit-ibm-runtime) and IBM Quantum credentials"
        ) from exc

    svc_kwargs = {k: v for k, v in
                  dict(channel=channel, token=token, instance=instance).items()
                  if v is not None}
    service = QiskitRuntimeService(**svc_kwargs)
    dev = service.backend(backend) if backend else service.least_busy(operational=True,
                                                                      simulator=False)
    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=dev)
    estimator = EstimatorV2(mode=dev)
    sampler = SamplerV2(mode=dev)
    return PrimitiveBackend(estimator, sampler, shots=shots, pass_manager=pm)
