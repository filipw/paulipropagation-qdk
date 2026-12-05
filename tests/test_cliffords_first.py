"""`Circuit.cliffords_first` on circuits that the QDK compiles, against its state vector.

The matrices of the rewritten circuits are checked in `crates/core/tests/rewrite.rs`.
"""

import itertools
import math
import random

import numpy as np
import pytest
from qdk_helpers import circuit_source, compile_to_qir, pauli_expectation, random_body, state_vector

import paulipropagation_qdk as pp


def is_rotation(gate) -> bool:
    return gate[2] is not None


def test_an_exponential_of_a_pauli_string_becomes_one_rotation():
    body = [
        "X(qs[0]);",
        "X(qs[2]);",
        "Exp([PauliX, PauliZ, PauliY], 0.3, [qs[0], qs[1], qs[2]]);",
        "Exp([PauliY, PauliZ, PauliZ, PauliX], -0.2, [qs[0], qs[1], qs[2], qs[3]]);",
        "Exp([PauliZ, PauliZ], 0.5, [qs[1], qs[3]]);",
        "Rxx(0.7, qs[0], qs[3]);",
    ]
    circuit = pp.circuit_from_qir(compile_to_qir(circuit_source(body), 4))
    assert len(circuit) > 20
    # Exp(P, theta) is exp(i theta P), a rotation by -2 theta.
    assert circuit.cliffords_first().gates == [
        ("x", [0], None),
        ("x", [2], None),
        ("XZY", [0, 1, 2], -0.6),
        ("YZZX", [0, 1, 2, 3], 0.4),
        ("ZZ", [1, 3], -1.0),
        ("XX", [0, 3], 0.7),
    ]


@pytest.mark.parametrize("seed", range(6))
def test_the_rewritten_circuit_has_the_values_of_the_state_vector(seed):
    rng = random.Random(1000 + seed)
    n = 4
    source = circuit_source(random_body(rng, n, 40))
    circuit = pp.circuit_from_qir(compile_to_qir(source, n))
    rewritten = circuit.cliffords_first()

    gates = rewritten.gates
    first = next((i for i, gate in enumerate(gates) if is_rotation(gate)), len(gates))
    assert all(is_rotation(gate) for gate in gates[first:])
    assert rewritten.num_qubits == circuit.num_qubits
    assert rewritten.num_rotations <= circuit.num_rotations

    state = state_vector(source, n)
    for paulis in itertools.product("IXYZ", repeat=n):
        qubits = [q for q in range(n) if paulis[q] != "I"]
        if not qubits:
            continue
        text = "".join(paulis[q] for q in qubits)
        observable = pp.PauliSum(circuit.num_qubits)
        observable.add(text, qubits)
        expected = pauli_expectation(state, text, qubits)
        assert pp.expectation(rewritten, observable, min_abs_coeff=0.0) == pytest.approx(expected, abs=1e-9)


def test_the_gates_of_a_circuit():
    circuit = pp.Circuit(3)
    circuit.h(0)
    circuit.s_adj(1)
    circuit.sx(2)
    circuit.sx_adj(2)
    circuit.cx(0, 1)
    circuit.cy(1, 2)
    circuit.cz(2, 0)
    circuit.swap(0, 2)
    circuit.t(1)
    circuit.rotation("XIZ", [2, 1, 0], 0.5)
    circuit.depolarizing(0.1, 1)
    circuit.amplitude_damping(0.1, 2)
    circuit.unitary([0], [[1, 0], [0, 1j]])
    circuit.transfer_map([1], np.eye(4).tolist())
    assert circuit.num_noise_channels == 2
    assert circuit.gates == [
        ("h", [0], None),
        ("s_adj", [1], None),
        ("sx", [2], None),
        ("sx_adj", [2], None),
        ("cx", [0, 1], None),
        ("cy", [1, 2], None),
        ("cz", [2, 0], None),
        ("swap", [0, 2], None),
        ("Z", [1], math.pi / 4),
        ("XZ", [2, 0], 0.5),
        ("noise", [1], None),
        ("noise", [2], None),
        ("matrix", [0], None),
        ("matrix", [1], None),
    ]


def test_a_circuit_with_noise_is_refused():
    circuit = pp.Circuit(2)
    circuit.h(0)
    circuit.depolarizing(0.1, 0)
    with pytest.raises(ValueError, match="only Clifford gates and rotations"):
        circuit.cliffords_first()


def test_quarter_turns_are_clifford_gates():
    # The basis changes of a compiler that writes them as rotations.
    circuit = pp.Circuit(2)
    circuit.rx(math.pi / 2, 0)
    circuit.ry(-math.pi / 2, 1)
    circuit.cx(0, 1)
    circuit.rz(0.4, 1)
    circuit.cx(0, 1)
    circuit.ry(math.pi / 2, 1)
    circuit.rx(-math.pi / 2, 0)
    assert circuit.cliffords_first().gates == [("YX", [0, 1], pytest.approx(0.4))]
    for paulis in ["XI", "IY", "ZZ", "YX", "XZ"]:
        observable = pp.PauliSum(2)
        observable.add(paulis, [0, 1])
        assert pp.expectation(circuit.cliffords_first(), observable) == pytest.approx(
            pp.expectation(circuit, observable), abs=1e-12
        )
