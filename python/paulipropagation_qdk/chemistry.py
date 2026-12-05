"""An expectation estimator for QDK/Chemistry that propagates the Hamiltonian.

With ``qdk-chemistry`` installed next to this package, the estimator is created by name::

    from qdk_chemistry.algorithms import create

    estimator = create("expectation_estimator", "pauli_propagation", max_majorana_length=8)
    result, _ = estimator.run(circuit, qubit_hamiltonian, total_shots=0)

The energy has no shot noise: the Hamiltonian is evolved backwards through the circuit as a
truncated sum of Pauli strings, and its value in the all-zero state is read off. It is exact
if the truncations drop nothing.
"""

from __future__ import annotations

# QDK/Chemistry loads its plugins as it is imported, this estimator among them.
import qdk_chemistry  # noqa: F401

from ._chemistry import PauliPropagationEstimator, PauliPropagationPlugin

__all__ = ["PauliPropagationEstimator", "PauliPropagationPlugin"]
