"""Bounds on the process infidelity of two circuits.

Two circuits are the same up to a global phase exactly when they take every ``X`` and ``Z`` on
one qubit to the same operator. The distances between those images bound the process
infidelity ``1 - |Tr(U† V)|² / 4ⁿ`` from both sides (Tremba, Hovland, Hückelheim and Liu,
arXiv:2612.13462).
"""

import math
import sys
from dataclasses import dataclass

from ._native import Circuit, PauliSum, propagate


@dataclass(frozen=True)
class InfidelityBounds:
    """Bounds on the process infidelity of two circuits: ``lower <= infidelity <= upper``."""

    lower: float
    upper: float

    def within(self, tolerance: float) -> bool | None:
        """Whether the infidelity is at most ``tolerance``.

        ``True`` if the upper bound is, ``False`` if the lower bound is above it, and
        ``None`` if the bounds leave it open.
        """
        if self.upper <= tolerance:
            return True
        if self.lower > tolerance:
            return False
        return None


def _rotations(circuit: Circuit, which: str) -> int:
    """The number of rotations of a circuit of Clifford gates and rotations."""
    rotations = 0
    for name, _, angle in circuit.gates:
        if name in ("matrix", "noise"):
            kind = "a gate given as a matrix" if name == "matrix" else "a noise channel"
            raise ValueError(
                f"the {which} circuit has {kind}; "
                "process_infidelity takes Clifford gates and rotations"
            )
        if angle is not None:
            rotations += 1
    return rotations


def _lost(image: PauliSum, rotations: int) -> float:
    """A bound on the distance of a truncated image of a Pauli string from the exact one.

    A truncation removes coordinates, and a gate keeps the norm, so the squares of the
    removed norms add up to what the norm of the image lacks from 1. Only rotations
    truncate, and the distance is at most the sum of the removed norms.

    The norm is known only up to rounding: a rotation changes it by a few units in the
    last place, and so does each term in its sum. A removed norm below that would go
    unseen, so the rounding counts as missing.
    """
    rounding = sys.float_info.epsilon * (9 * rotations + len(image))
    missing = max(0.0, 1.0 - image.norm() ** 2) + rounding
    return math.sqrt(rotations * missing)


def process_infidelity(
    circuit: Circuit,
    other: Circuit,
    *,
    tolerance: float | None = None,
    min_abs_coeff: float = 1e-10,
    threads: int | None = None,
) -> InfidelityBounds:
    """Bounds on the process infidelity ``1 - |Tr(U† V)|² / 4ⁿ`` of two circuits.

    The infidelity is 0 exactly when the circuits are the same up to a global phase. It is
    computed from the images of ``X`` and ``Z`` on each qubit under both circuits, which is
    ``4 n`` propagations, without a matrix of either circuit. Without truncation the upper
    bound is at most ``2 n`` times the lower one.

    Both circuits are on the same qubits and have Clifford gates and rotations only. The
    comparison is of the unitaries on all qubits: circuits that agree only for some states
    of some qubits, such as helper qubits that start in the zero state, are different.

    ``min_abs_coeff`` truncates the propagations as in :func:`propagate`, and ``threads``
    is passed on to them. The bounds allow for what was dropped. That is read from the
    norm of each image, which is known only up to rounding, so with a cutoff the bounds
    are wide even if nothing is dropped: for circuits of ``K`` rotations an infidelity
    below about ``4e-15 n K²`` is not told from 0, or below ``(1 + N / 9K)`` times that
    for images of ``N`` terms.

    With a cutoff of 0 nothing is dropped and nothing is allowed for; the bounds then
    carry only the rounding of the propagations. Terms that cancel leave coefficients
    near 1e-17 behind, which a cutoff of 0 keeps: on circuits of Clifford and T gates the
    images can have many times the terms.

    With a ``tolerance`` the comparison ends at the first qubit operator that shows the
    infidelity to be above it. Unless that is the last one, the upper bound is then 1.

    :raises ValueError: if the circuits are on different numbers of qubits or have noise
        channels or gates given as matrices, or if ``tolerance`` or ``min_abs_coeff`` is
        negative.
    """
    if circuit.num_qubits != other.num_qubits:
        raise ValueError(
            f"the circuits are on {circuit.num_qubits} and {other.num_qubits} qubits"
        )
    if tolerance is not None and not tolerance >= 0.0:
        raise ValueError("tolerance must be at least 0")
    if not min_abs_coeff >= 0.0:
        raise ValueError("min_abs_coeff must be zero or positive")
    rotations = (_rotations(circuit, "first"), _rotations(other, "second"))

    num_qubits = circuit.num_qubits
    lower = 0.0
    total = 0.0
    operators = [(pauli, qubit) for qubit in range(num_qubits) for pauli in "XZ"]
    for index, (pauli, qubit) in enumerate(operators):
        operator = PauliSum(num_qubits)
        operator.add(pauli, [qubit], 1.0)
        images = [
            propagate(c, operator, min_abs_coeff=min_abs_coeff, threads=threads)
            for c in (circuit, other)
        ]
        distance = (images[0] - images[1]).norm()
        lost = 0.0
        if min_abs_coeff > 0.0:
            lost = sum(_lost(image, k) for image, k in zip(images, rotations))
        lower = min(1.0, max(lower, 0.25 * max(0.0, distance - lost) ** 2))
        total += 0.5 * (distance + lost) ** 2
        if tolerance is not None and lower > tolerance and index + 1 < len(operators):
            return InfidelityBounds(lower, 1.0)
    return InfidelityBounds(lower, min(1.0, 0.5 * total))
