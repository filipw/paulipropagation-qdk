"""The expectation estimator for QDK/Chemistry, and the plugin that registers it.

QDK/Chemistry loads this module through its entry point while it is imported itself, so
``paulipropagation_qdk.chemistry`` is the module to import: it imports QDK/Chemistry first.
"""

from __future__ import annotations

import re

import numpy as np
from qdk_chemistry.algorithms.expectation_estimator.expectation_estimator import ExpectationEstimator
from qdk_chemistry.data import (
    Circuit,
    EnergyExpectationResult,
    MajoranaMapping,
    MeasurementData,
    QuantumErrorProfile,
    QubitOperator,
    Settings,
)
from qdk_chemistry.data.qubit_operator.containers.pauli_decomposition import PauliDecompositionContainer
from qdk_chemistry.plugins import PluginRegistrar, QdkChemistryPlugin

from . import Circuit as Gates
from . import PauliSum, circuit_from_qir, propagate

__all__ = ["PauliPropagationEstimator", "PauliPropagationPlugin"]

# The encodings whose Majorana operators are known from the name alone. The truncation has
# the operators of Jordan-Wigner with mode j on qubit j built in, so they are not listed.
_ENCODINGS = {
    "jordan-wigner": None,
    "bravyi-kitaev": MajoranaMapping.bravyi_kitaev,
    "bravyi-kitaev-tree": MajoranaMapping.bravyi_kitaev_tree,
    "parity": MajoranaMapping.parity,
}


class PauliPropagationSettings(Settings):
    """The truncations of the propagation. A negative cap is no cap."""

    def __init__(self) -> None:
        super().__init__()
        self._set_default(
            "max_majorana_length",
            "int",
            -1,
            "Drop Pauli strings that are the product of more Majorana operators of the "
            "encoding of the Hamiltonian than this.",
        )
        self._set_default(
            "max_weight", "int", -1, "Drop Pauli strings with more non-identity operators than this."
        )
        self._set_default(
            "min_abs_coeff", "double", 1e-10, "Drop terms whose coefficient is smaller than this in absolute value."
        )
        self._set_default(
            "max_terms", "int", -1, "Keep at most this many terms after a gate, those with the largest coefficients."
        )
        self._set_default(
            "term_expectations",
            "bool",
            False,
            "Propagate every term of the Hamiltonian by itself and return the expectation value of each. "
            "The thresholds then act on each term with the coefficient one.",
        )


def _labels(mapping: MajoranaMapping) -> list[str]:
    """The Majorana operators of a mapping as labels with qubit 0 first."""
    paulis = "IXYZ"
    labels = []
    for operator in mapping.table:
        chars = ["I"] * mapping.num_qubits
        for qubit, pauli in operator:
            chars[qubit] = paulis[pauli]
        labels.append("".join(chars))
    return labels


def _interleaved(labels: list[str]) -> list[str]:
    """The operators after the qubits of the two spins are interleaved, as
    ``QubitOperator.to_interleaved`` moves them: qubit ``q`` of the first half goes to
    ``2 q`` and qubit ``q`` of the second half to ``2 q + 1``."""
    half = len(labels[0]) // 2
    moved = []
    for label in labels:
        chars = [""] * len(label)
        for qubit, pauli in enumerate(label):
            chars[2 * qubit if qubit < half else 2 * (qubit - half) + 1] = pauli
        moved.append("".join(chars))
    return moved


class PauliPropagationEstimator(ExpectationEstimator):
    """Expectation values by Pauli propagation, without sampling."""

    def __init__(self) -> None:
        super().__init__()
        self._settings = PauliPropagationSettings()

    def name(self) -> str:
        """The name of the estimator in the registry."""
        return "pauli_propagation"

    def _run_impl(
        self,
        circuit: Circuit,
        qubit_hamiltonian: QubitOperator,
        total_shots: int = 0,
        noise_model: QuantumErrorProfile | None = None,
    ) -> tuple[EnergyExpectationResult, MeasurementData]:
        """The expectation value of the Hamiltonian in the state that the circuit prepares.

        Args:
            circuit: A unitary circuit of Clifford gates, T gates and rotations.
            qubit_hamiltonian: The Hamiltonian as Pauli strings and coefficients.
            total_shots: Not used: nothing is sampled.
            noise_model: Depolarizing errors after gates, which are propagated as channels.
                The energy is that of the state the noisy gates prepare: nothing is measured,
                and errors of the measurement are refused. The truncation by Majorana length
                is not available with noise.

        Returns:
            The energy, and measurement data without counts. The variance is zero because
            nothing is sampled; it says nothing about the error of a truncation. With
            ``term_expectations`` the expectation values of all terms are one array, in the
            order of the Pauli strings of the Hamiltonian.

        """
        del total_shots
        settings = self._settings
        if not isinstance(qubit_hamiltonian.get_container(), PauliDecompositionContainer):
            raise ValueError(
                "the estimator needs the Hamiltonian as Pauli strings and coefficients; "
                f"it is in the {qubit_hamiltonian.get_container_type()!r} representation"
            )
        labels = [text[::-1] for text in qubit_hamiltonian.pauli_strings]  # qubit 0 comes last
        coefficients = np.asarray(qubit_hamiltonian.coefficients)
        if np.any(np.abs(coefficients.imag) > 1e-12 * max(1.0, float(np.max(np.abs(coefficients), initial=0.0)))):
            raise ValueError("the Hamiltonian has complex coefficients and is not Hermitian")
        coefficients = coefficients.real
        num_qubits = qubit_hamiltonian.num_qubits
        encodings = (circuit.encoding, qubit_hamiltonian.encoding)
        if None not in encodings and encodings[0] != encodings[1]:
            raise ValueError(
                f"the circuit is in the {encodings[0]} encoding and the Hamiltonian in the {encodings[1]} encoding"
            )

        qir = str(circuit.get_qir())
        noise = None
        if noise_model is not None:
            with_errors = {
                str(gate).lower() for gate, rates in noise_model.errors.items() if any(rate != 0 for rate in rates.values())
            }
            if "measure" in with_errors:
                raise ValueError("the noise model has errors of the measurement, and the estimator measures nothing")
            if "ccx" in with_errors and re.search(r"call void @__quantum__qis__ccx__body\(", qir):
                # The simulators of the QDK do the same; the sparse-state simulator of
                # QDK/Chemistry puts the errors of ccx after the gate.
                raise ValueError(
                    "the noise model has errors on ccx and the circuit has a Toffoli gate: the estimator reads "
                    "the gate as h, t and cz gates with the errors of these, and has no place for errors on ccx"
                )
            noise = noise_model.to_qdk_noise_config()
        gates = circuit_from_qir(qir, noise=noise)
        if gates.num_qubits > num_qubits:
            # A qubit that was measured or reset is compiled onto a fresh one, and nothing
            # says which qubits of a wider circuit are those of the Hamiltonian.
            raise ValueError(
                f"the circuit has {gates.num_qubits} qubits and the Hamiltonian {num_qubits}: the estimator "
                "needs a circuit on the qubits of the Hamiltonian, which measures or resets none of them "
                "before its end"
            )
        qubits = list(range(num_qubits))

        options: dict = {"min_abs_coeff": settings.get("min_abs_coeff")}
        if settings.get("max_weight") >= 0:
            # No string has more operators than the register has qubits.
            options["max_weight"] = min(settings.get("max_weight"), num_qubits)
        if settings.get("max_terms") >= 0:
            options["max_terms"] = settings.get("max_terms")
        if settings.get("max_majorana_length") >= 0:
            # No string is the product of more than all the Majorana operators.
            cap = min(settings.get("max_majorana_length"), 2 * num_qubits)
            majoranas = self._majoranas(qubit_hamiltonian, labels, noisy=gates.num_noise_channels > 0)
            lengths = self._rule(cap, majoranas)
            if not self._keeps(num_qubits, labels, lengths):
                raise ValueError(
                    f"the Hamiltonian has terms of more than {cap} Majorana operators of the "
                    f"{qubit_hamiltonian.encoding} encoding: max_majorana_length={cap} is too small for it, "
                    "or the Hamiltonian is not in this encoding with this order of the modes"
                )
            options.update(lengths)
        if gates.num_noise_channels == 0:
            # Every rotation then acts on the Hamiltonian in the basis it is given in.
            gates = gates.cliffords_first()

        def value(terms: list[tuple[str, float]]) -> float:
            observable = PauliSum(num_qubits)
            for label, coefficient in terms:
                observable.add(label, qubits, coefficient)
            return float(propagate(gates, observable, **options).overlap_with_zero())

        if settings.get("term_expectations"):
            each = np.array([value([(label, 1.0)]) for label in labels])
            energy = float(np.dot(each, coefficients))
            per_term = [each]
        else:
            energy = value(list(zip(labels, coefficients)))
            per_term = []
        result = EnergyExpectationResult(
            energy_expectation_value=energy,
            energy_variance=0.0,
            expvals_each_term=per_term,
            variances_each_term=[np.zeros_like(each) for each in per_term],
        )
        return result, MeasurementData(hamiltonians=[qubit_hamiltonian])

    @staticmethod
    def _rule(cap: int, majoranas: list[str] | None) -> dict:
        """The options of a cap on the length in the encoding with these operators."""
        rule: dict = {"max_majorana_length": cap}
        if majoranas is not None:
            rule["majoranas"] = majoranas
        return rule

    @staticmethod
    def _keeps(num_qubits: int, labels: list[str], rule: dict) -> bool:
        """Whether the rule keeps every one of the Pauli strings."""
        terms = PauliSum(num_qubits)
        for label in set(labels):
            terms.add(label, list(range(num_qubits)), 1.0)
        # A rotation by no angle changes no term, and the rule is asked after it.
        probe = Gates(num_qubits)
        probe.rz(0.0, 0)
        kept = {label for label, _ in propagate(probe, terms, min_abs_coeff=0.5, **rule).terms()}
        return kept.issuperset(labels)

    @classmethod
    def _majoranas(cls, qubit_hamiltonian: QubitOperator, labels: list[str], *, noisy: bool) -> list[str] | None:
        """The Majorana operators of the encoding of the Hamiltonian, or ``None`` for
        Jordan-Wigner with mode ``j`` on qubit ``j``.

        A Hamiltonian of electrons has terms of at most four Majorana operators in its own
        encoding, which tells the two readings of an interleaved order apart.
        """
        if noisy:
            raise ValueError("max_majorana_length is not available with a noise model")
        if qubit_hamiltonian.tapering is not None:
            raise ValueError("max_majorana_length is not available for a tapered Hamiltonian")
        num_qubits = qubit_hamiltonian.num_qubits
        encoding = qubit_hamiltonian.encoding
        if encoding not in _ENCODINGS:
            known = ", ".join(_ENCODINGS)
            raise ValueError(
                f"max_majorana_length needs the encoding of the Hamiltonian to be one of {known}; it is {encoding!r}"
            )
        order = qubit_hamiltonian.fermion_mode_order
        order = "blocked" if order is None else str(order)
        if order not in ("blocked", "interleaved") or (order == "interleaved" and num_qubits % 2):
            raise ValueError(f"max_majorana_length does not know the order {order!r} of the modes of the Hamiltonian")
        mapping = _ENCODINGS[encoding]
        in_place = None if mapping is None else _labels(mapping(num_qubits))
        if order == "blocked":
            return in_place
        # Interleaved says that the encoding was applied to interleaved modes, with the
        # operators of the encoding on the qubits as they are, or that the qubits of a
        # blocked Hamiltonian were moved, and its operators with them.
        blocked = _labels((mapping or MajoranaMapping.jordan_wigner)(num_qubits))
        moved = _interleaved(blocked)
        if moved == blocked:
            return in_place
        fitting = [
            operators for operators in (in_place, moved) if cls._keeps(num_qubits, labels, cls._rule(4, operators))
        ]
        if len(fitting) == 2:
            raise ValueError(
                f"the Hamiltonian is in the {encoding} encoding with interleaved modes, which says either that "
                "the encoding was applied to interleaved modes or that the qubits of a blocked Hamiltonian were "
                "moved (QubitOperator.to_interleaved). Its terms have at most four Majorana operators either "
                "way, so max_majorana_length cannot tell which operators to count"
            )
        if not fitting:
            raise ValueError(
                f"the Hamiltonian has terms of more than four Majorana operators of the {encoding} encoding "
                "in both readings of its interleaved modes: it is not in this encoding with this order"
            )
        return fitting[0]


class PauliPropagationPlugin(QdkChemistryPlugin):
    """Registers the estimator with QDK/Chemistry."""

    def register(self, registrar: PluginRegistrar) -> None:
        """Adds ``pauli_propagation`` to the expectation estimators."""
        registrar.register_algorithm(lambda: PauliPropagationEstimator())
