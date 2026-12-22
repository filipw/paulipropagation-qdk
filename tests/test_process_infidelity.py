"""`process_infidelity` against the process infidelity of dense matrices.

The matrices are built here from the same gate lists as the circuits, or come from the QDK
simulator; on 130 qubits the infidelity is a product over the qubits.
"""

import cmath
import math
import random

import numpy as np
import pytest
from qdk import qsharp
from qdk_helpers import circuit_source, compile_to_qir, random_body
from reference_helpers import CNOT_MATRIX, H_MATRIX, MATRICES, T_MATRIX, embed, rotation_matrix

import paulipropagation_qdk as pp

S_MATRIX = np.diag([1, 1j])
SX_MATRIX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
CZ_MATRIX = np.diag([1, 1, 1, -1]).astype(complex)
CY_MATRIX = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), MATRICES["Y"]]])
SWAP_MATRIX = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
CCX_MATRIX = np.eye(8, dtype=complex)[[0, 1, 2, 3, 4, 5, 7, 6]]

FIXED = {
    "h": H_MATRIX,
    "x": MATRICES["X"],
    "y": MATRICES["Y"],
    "z": MATRICES["Z"],
    "s": S_MATRIX,
    "s_adj": S_MATRIX.conj().T,
    "sx": SX_MATRIX,
    "sx_adj": SX_MATRIX.conj().T,
    "t": T_MATRIX,
    "t_adj": T_MATRIX.conj().T,
    "cx": CNOT_MATRIX,
    "cy": CY_MATRIX,
    "cz": CZ_MATRIX,
    "swap": SWAP_MATRIX,
    "ccx": CCX_MATRIX,
}
ARITY = {name: int(math.log2(matrix.shape[0])) for name, matrix in FIXED.items()}
ROTATIONS = {"rx": "X", "ry": "Y", "rz": "Z", "rxx": "XX", "ryy": "YY", "rzz": "ZZ"}

# A gate is (name, qubits) or (name, qubits, angle); the name of a rotation about any Pauli
# string is the string.


def build(num_qubits, gates):
    circuit = pp.Circuit(num_qubits)
    for name, qubits, *angle in gates:
        if name in FIXED:
            getattr(circuit, name)(*qubits)
        elif name in ROTATIONS:
            getattr(circuit, name)(angle[0], *qubits)
        else:
            circuit.rotation(name, list(qubits), angle[0])
    return circuit


def matrix_of(num_qubits, gates):
    total = np.eye(2**num_qubits, dtype=complex)
    for name, qubits, *angle in gates:
        if name in FIXED:
            gate = embed(num_qubits, FIXED[name], qubits)
        else:
            gate = rotation_matrix(num_qubits, ROTATIONS.get(name, name), qubits, angle[0])
        total = gate @ total
    return total


def infidelity(u, v):
    return 1 - abs(np.trace(u.conj().T @ v)) ** 2 / u.shape[0] ** 2


def exact_bounds(num_qubits, u, v):
    """The bounds without truncation, from the matrices."""
    mismatches = []
    for qubit in range(num_qubits):
        for pauli in "XZ":
            g = embed(num_qubits, MATRICES[pauli], [qubit])
            overlap = np.trace(u.conj().T @ g @ u @ v.conj().T @ g @ v)
            assert abs(overlap.imag) < 1e-12
            mismatches.append(1 - overlap.real / u.shape[0])
    return max(mismatches) / 2, min(1.0, sum(mismatches) / 2)


def random_gates(rng, num_qubits, count, max_angle=3.0):
    gates = []
    for _ in range(count):
        kind = rng.randrange(4)
        if kind == 0:
            name = rng.choice([name for name in FIXED if ARITY[name] <= num_qubits])
            gates.append((name, tuple(rng.sample(range(num_qubits), ARITY[name]))))
        elif kind == 1:
            name = rng.choice(list(ROTATIONS))
            qubits = tuple(rng.sample(range(num_qubits), len(ROTATIONS[name])))
            gates.append((name, qubits, rng.uniform(-max_angle, max_angle)))
        elif kind == 2:
            qubits = tuple(rng.sample(range(num_qubits), rng.randint(1, num_qubits)))
            paulis = "".join(rng.choice("XYZ") for _ in qubits)
            gates.append((paulis, qubits, rng.uniform(-max_angle, max_angle)))
        else:
            gates.append(("rz", (rng.randrange(num_qubits),), rng.uniform(-max_angle, max_angle)))
    return gates


def changed(rng, gates, how):
    """Another gate list: every angle moved by up to `how`, or one gate left out."""
    if how == "one gate less":
        index = rng.randrange(len(gates))
        return gates[:index] + gates[index + 1 :]
    return [
        (gate[0], gate[1], gate[2] + rng.uniform(-how, how)) if len(gate) == 3 else gate
        for gate in gates
    ]


CHANGES = [0.0, 1e-6, 1e-3, 0.2, "one gate less"]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("how", CHANGES)
def test_without_truncation_the_bounds_are_those_of_the_matrices(seed, how):
    rng = random.Random(f"exact {seed} {how}")
    n = 4
    gates = random_gates(rng, n, 30)
    other = changed(rng, gates, how)
    u, v = matrix_of(n, gates), matrix_of(n, other)
    lower, upper = exact_bounds(n, u, v)
    assert lower - 1e-12 <= infidelity(u, v) <= upper + 1e-12

    bounds = pp.process_infidelity(build(n, gates), build(n, other), min_abs_coeff=0.0)
    assert bounds.lower == pytest.approx(lower, rel=1e-9, abs=1e-14)
    assert bounds.upper == pytest.approx(upper, rel=1e-9, abs=1e-14)
    assert bounds.upper <= 2 * n * bounds.lower * (1 + 1e-9)
    if how == 0.0:
        assert bounds == pp.InfidelityBounds(0.0, 0.0)
    else:
        assert bounds.lower > 0


def test_unrelated_circuits_are_far_apart():
    rng = random.Random("unrelated")
    n = 4
    gates, other = random_gates(rng, n, 30), random_gates(rng, n, 30)
    u, v = matrix_of(n, gates), matrix_of(n, other)
    bounds = pp.process_infidelity(build(n, gates), build(n, other), min_abs_coeff=0.0)
    assert infidelity(u, v) > 0.9
    assert bounds.lower > 0.4
    assert bounds.lower <= infidelity(u, v) <= bounds.upper == 1.0


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("how", CHANGES)
@pytest.mark.parametrize("cutoff", [1e-10, 1e-6, 1e-3, 3e-2])
def test_truncated_bounds_hold_the_bounds_of_the_matrices(seed, how, cutoff):
    rng = random.Random(f"truncated {seed} {how}")
    n = 5
    # Small angles make coefficients of every size, so each cutoff has terms to drop.
    gates = random_gates(rng, n, 40, max_angle=0.3)
    other = changed(rng, gates, how)
    u, v = matrix_of(n, gates), matrix_of(n, other)
    lower, upper = exact_bounds(n, u, v)

    circuit, changed_circuit = build(n, gates), build(n, other)
    bounds = pp.process_infidelity(circuit, changed_circuit, min_abs_coeff=cutoff)
    assert 0.0 <= bounds.lower <= lower + 1e-12
    assert upper - 1e-12 <= bounds.upper <= 1.0
    assert bounds.lower - 1e-12 <= infidelity(u, v) <= bounds.upper + 1e-12

    if cutoff >= 1e-6:
        dropped = 0
        for qubit in range(n):
            operator = pp.PauliSum(n)
            operator.add("X", [qubit], 1.0)
            kept = pp.propagate(circuit, operator, min_abs_coeff=cutoff)
            dropped += len(pp.propagate(circuit, operator, min_abs_coeff=0.0)) - len(kept)
        assert dropped > 0
        assert bounds.upper > upper or upper == 1.0
        assert bounds.lower < lower or lower < 1e-12


def test_a_small_cutoff_keeps_the_bounds_tight():
    rng = random.Random("tight")
    n = 5
    gates = random_gates(rng, n, 40, max_angle=0.3)
    other = changed(rng, gates, 1e-2)
    lower, upper = exact_bounds(n, matrix_of(n, gates), matrix_of(n, other))
    bounds = pp.process_infidelity(build(n, gates), build(n, other))
    assert bounds.lower == pytest.approx(lower, rel=1e-2)
    assert bounds.upper == pytest.approx(upper, rel=1e-2)


def test_dropped_terms_that_add_up_do_not_make_equal_circuits_differ():
    # A hundred small turns are one turn by their sum. Under the cutoff every small turn loses
    # its sine, so the truncated image stays where it was and is 0.05 away from the exact one,
    # ten times the square root of the norm it lost.
    steps, angle, cutoff = 100, 5e-4, 1e-3
    many = build(1, [("rx", (0,), angle)] * steps)
    one = build(1, [("rx", (0,), steps * angle)])

    operator = pp.PauliSum(1)
    operator.add("Z", [0], 1.0)
    truncated = pp.propagate(many, operator, min_abs_coeff=cutoff)
    assert len(truncated) == 1
    distance = (truncated - pp.propagate(one, operator, min_abs_coeff=cutoff)).norm()
    assert distance == pytest.approx(steps * angle, rel=1e-2)
    assert math.sqrt(1 - truncated.norm() ** 2) == pytest.approx(math.sqrt(steps) * angle, rel=1e-2)

    exact = pp.process_infidelity(many, one, min_abs_coeff=0.0)
    assert exact.lower < 1e-28 and exact.upper < 1e-28
    for first, second in [(many, one), (one, many)]:
        bounds = pp.process_infidelity(first, second, min_abs_coeff=cutoff)
        assert bounds.lower == 0.0
        # The allowance is the distance here, so the upper bound is a quarter of twice it, squared.
        assert bounds.upper == pytest.approx((steps * angle) ** 2, rel=0.05)
        assert bounds.within(1e-6) is None


def turns(axis, count, angle):
    return build(1, [(axis, (0,), angle)] * count)


@pytest.mark.parametrize(
    "first, second, cutoff, difference",
    [
        # A sine or a cosine under the cutoff is dropped where its square is below the
        # rounding of the norm, which then still reads 1.
        (turns("rx", 1, math.pi / 2 - 1e-11), turns("rx", 0, 0.0), 1e-10, math.pi / 2 - 1e-11),
        (turns("rx", 1, math.pi / 2 + 1e-11), turns("rx", 0, 0.0), 1e-10, math.pi / 2 + 1e-11),
        (turns("rx", 1, math.pi / 2 - 1e-9), turns("rx", 0, 0.0), 1e-8, math.pi / 2 - 1e-9),
        (turns("rx", 100_000, 9e-11), turns("rx", 0, 0.0), 1e-10, 9e-6),
        (turns("rx", 100_000, 9e-9), turns("rx", 0, 0.0), 1e-8, 9e-4),
        (turns("rx", 100_000, 5e-9), turns("rx", 1, 5e-4), 1e-8, 0.0),
        (turns("rx", 100_000, 5e-11), turns("rx", 1, 5e-6), 1e-10, 0.0),
        (turns("ry", 100_000, 1e-7), turns("ry", 1, 1e-2), 1.5e-7, 0.0),
    ],
)
def test_terms_dropped_below_the_rounding_of_the_norm_are_allowed_for(first, second, cutoff, difference):
    # Turns about one axis add up, so the infidelity is that of one turn by the difference.
    expected = math.sin(difference / 2) ** 2
    exact = pp.process_infidelity(first, second, min_abs_coeff=0.0)
    assert exact.lower == pytest.approx(expected, rel=1e-6, abs=1e-18)
    assert exact.upper == pytest.approx(expected, rel=1e-6, abs=1e-18)
    for a, b in [(first, second), (second, first)]:
        bounds = pp.process_infidelity(a, b, min_abs_coeff=cutoff)
        assert bounds.lower <= expected <= bounds.upper

    # What the norm of the truncated image lacks does not cover its distance from the exact one.
    operator = pp.PauliSum(1)
    operator.add("Z", [0], 1.0)
    image = pp.propagate(first, operator, min_abs_coeff=cutoff)
    gap = (image - pp.propagate(first, operator, min_abs_coeff=0.0)).norm()
    assert math.sqrt(first.num_rotations * max(0.0, 1 - image.norm() ** 2)) < gap


def special_gates(rng, num_qubits, count):
    """Rotations a hair away from Clifford gates and by tiny angles, between Clifford gates."""
    gates = []
    for _ in range(count):
        if rng.randrange(3) == 0:
            name = rng.choice(["h", "s", "cx", "cz", "sx", "t"])
            gates.append((name, tuple(rng.sample(range(num_qubits), ARITY[name]))))
            continue
        name = rng.choice(list(ROTATIONS))
        qubits = tuple(rng.sample(range(num_qubits), len(ROTATIONS[name])))
        base = rng.choice([0.0, 0.0, math.pi / 2, -math.pi / 2, math.pi, rng.uniform(-3, 3)])
        hair = rng.choice([-1, 1]) * 10 ** rng.uniform(-13, -5)
        gates.append((name, qubits, base + hair))
    return gates


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("cutoff", [1e-10, 1e-8, 1e-6])
def test_truncated_bounds_hold_near_clifford_gates_and_for_tiny_angles(seed, cutoff):
    rng = random.Random(f"special {seed}")
    n = 3
    # In a circuit of a few gates a dropped term is not made up for by the others.
    gates = special_gates(rng, n, [1, 1, 2, 3, 5, 30][seed % 6])
    other = changed(rng, gates, rng.choice([0.0, 1e-9, 1e-6, "one gate less"]))
    u, v = matrix_of(n, gates), matrix_of(n, other)
    lower, upper = exact_bounds(n, u, v)
    bounds = pp.process_infidelity(build(n, gates), build(n, other), min_abs_coeff=cutoff)
    assert bounds.lower <= lower + 1e-14
    assert upper - 1e-14 <= bounds.upper
    assert bounds.lower - 1e-14 <= infidelity(u, v) <= bounds.upper + 1e-14


def test_every_rotation_counts_towards_what_was_lost():
    # Z on qubit 0 becomes X on all nine qubits, and every T gate splits each string in two:
    # after the ninth, all 512 coefficients are 0.044 and the cutoff drops the whole image.
    n, cutoff = 9, 0.05
    gates = [("t", (q,)) for q in range(n)] + [("cx", (0, q)) for q in range(1, n)] + [("h", (0,))]
    other = gates + [("x", (0,))]
    circuit, changed_circuit = build(n, gates), build(n, other)
    assert circuit.num_rotations == n

    operator = pp.PauliSum(n)
    operator.add("Z", [0], 1.0)
    assert len(pp.propagate(circuit, operator, min_abs_coeff=0.0)) == 2**n
    assert len(pp.propagate(circuit, operator, min_abs_coeff=cutoff)) == 0
    assert len(pp.propagate(changed_circuit, operator, min_abs_coeff=cutoff)) == 0

    # The X at the end changes the sign of that image and nothing else.
    exact = pp.process_infidelity(circuit, changed_circuit, min_abs_coeff=0.0)
    assert (exact.lower, exact.upper) == pytest.approx((1.0, 1.0))
    bounds = pp.process_infidelity(circuit, changed_circuit, min_abs_coeff=cutoff)
    assert bounds.lower == 0.0 and bounds.upper == 1.0
    assert bounds.within(0.5) is None


def test_a_global_phase_is_no_difference():
    for first, second, phase in [
        ([("x", (1,))], [("rx", (1,), math.pi)], -math.pi / 2),
        ([("t", (0,))], [("rz", (0,), math.pi / 4)], -math.pi / 8),
        ([("s", (0,)), ("cz", (0, 1))], [("rz", (0,), math.pi / 2), ("h", (1,)), ("cx", (0, 1)), ("h", (1,))], -math.pi / 4),
    ]:
        u, v = matrix_of(2, first), matrix_of(2, second)
        assert infidelity(u, v) == pytest.approx(0.0, abs=1e-14)
        assert cmath.phase(np.trace(u.conj().T @ v)) == pytest.approx(phase)
        bounds = pp.process_infidelity(build(2, first), build(2, second))
        assert bounds.lower == 0.0 and bounds.upper < 1e-12
        assert bounds.within(1e-12) is True


def test_clifford_circuits():
    cases = [
        ([("x", (0,))], [], 1.0, 1.0),
        ([("cx", (0, 1))], [("cx", (1, 0))], 0.5, 1.0),
        ([("s", (0,))], [("s_adj", (0,))], 1.0, 1.0),
        ([("h", (0,)), ("cx", (0, 1))], [("h", (0,)), ("cx", (0, 1))], 0.0, 0.0),
    ]
    for first, second, lower, upper in cases:
        u, v = matrix_of(2, first), matrix_of(2, second)
        assert exact_bounds(2, u, v) == pytest.approx((lower, upper), abs=1e-12)
        bounds = pp.process_infidelity(build(2, first), build(2, second))
        assert (bounds.lower, bounds.upper) == pytest.approx((lower, upper), abs=1e-15)
        assert lower <= infidelity(u, v) + 1e-12 and infidelity(u, v) <= upper + 1e-12

    same = build(2, cases[-1][0])
    assert pp.process_infidelity(same, same, tolerance=0.0) == pp.InfidelityBounds(0.0, 0.0)


def operation_matrix(source, num_qubits):
    """The matrix of ``Circ`` from the state of the QDK simulator.

    The register is entangled with a second one, qubit by qubit, so the state after ``Circ``
    has the entries of the matrix as its amplitudes.
    """
    qsharp.init()
    qsharp.eval(source)
    qsharp.eval(
        f"use rs = Qubit[{num_qubits}]; use qs = Qubit[{num_qubits}]; "
        f"for i in 0..{num_qubits - 1} {{ H(rs[i]); CNOT(rs[i], qs[i]); }} Circ(qs);"
    )
    dump = qsharp.dump_machine()
    assert dump.qubit_count == 2 * num_qubits
    # The first qubit is the most significant bit, so the index is (input, output).
    amplitudes = np.array(dump.as_dense_state(), dtype=complex)
    return amplitudes.reshape(2**num_qubits, 2**num_qubits).T * math.sqrt(2**num_qubits)


def test_the_matrix_of_an_operation():
    source = circuit_source(["H(qs[0]);", "T(qs[1]);", "CNOT(qs[0], qs[1]);", "Rx(0.3, qs[1]);"])
    gates = [("h", (0,)), ("t", (1,)), ("cx", (0, 1)), ("rx", (1,), 0.3)]
    matrix = operation_matrix(source, 2)
    assert np.allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-12)
    assert infidelity(matrix, matrix_of(2, gates)) == pytest.approx(0.0, abs=1e-12)
    for qubit in range(2):
        for pauli in "XZ":
            g = embed(2, MATRICES[pauli], [qubit])
            expected = matrix_of(2, gates).conj().T @ g @ matrix_of(2, gates)
            assert np.allclose(matrix.conj().T @ g @ matrix, expected, atol=1e-12)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("extra", ["Rz(1e-4, qs[1]);", "Rxx(0.02, qs[0], qs[2]);", "CNOT(qs[3], qs[0]);"])
def test_programs_against_the_matrices_of_the_qdk(seed, extra):
    rng = random.Random(f"qdk {seed}")
    n = 4
    body = random_body(rng, n, 25)
    index = rng.randrange(len(body) + 1)
    sources = [circuit_source(body), circuit_source(body[:index] + [extra] + body[index:])]
    u, v = (operation_matrix(source, n) for source in sources)
    lower, upper = exact_bounds(n, u, v)
    assert infidelity(u, v) > 1e-12

    circuits = [pp.circuit_from_qir(compile_to_qir(source, n)) for source in sources]
    assert circuits[0].num_qubits == circuits[1].num_qubits == n
    assert pp.process_infidelity(circuits[0], circuits[0]).within(1e-9) is True
    # The amplitudes of the simulator give an infidelity to about 1e-12.
    bounds = pp.process_infidelity(circuits[0], circuits[1], min_abs_coeff=0.0)
    assert bounds.lower == pytest.approx(lower, rel=1e-6, abs=1e-12)
    assert bounds.upper == pytest.approx(upper, rel=1e-6, abs=1e-12)
    assert bounds.lower - 1e-12 <= infidelity(u, v) <= bounds.upper + 1e-12


def layered(rng, num_qubits, angles):
    """Clifford gates on the whole register, then one RZ and one RX on every qubit."""
    gates = []
    for _ in range(3 * num_qubits):
        name = rng.choice(["h", "s", "sx", "cx", "cz", "cy", "swap"])
        gates.append((name, tuple(rng.sample(range(num_qubits), ARITY[name]))))
    for qubit, (a, b) in enumerate(angles):
        gates += [("rz", (qubit,), a), ("rx", (qubit,), b)]
    return gates


def layered_infidelity(angles, other_angles):
    """The Clifford gates cancel in `U† V`, and the rest is a product over the qubits."""
    overlap = 1.0
    for (a, b), (c, d) in zip(angles, other_angles):
        u = rotation_matrix(1, "X", [0], b) @ rotation_matrix(1, "Z", [0], a)
        v = rotation_matrix(1, "X", [0], d) @ rotation_matrix(1, "Z", [0], c)
        overlap *= abs(np.trace(u.conj().T @ v)) / 2
    return 1 - overlap**2


def layered_pair(moved, by):
    rng = random.Random("layers")
    n = 130
    angles = [(rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(n)]
    other = list(angles)
    for qubit in moved:
        other[qubit] = (angles[qubit][0] + rng.uniform(by / 2, by), angles[qubit][1] - rng.uniform(by / 2, by))
    state = rng.getstate()
    gates = layered(rng, n, angles)
    rng.setstate(state)
    return n, build(n, gates), build(n, layered(rng, n, other)), layered_infidelity(angles, other)


@pytest.mark.parametrize("by", [1e-5, 1e-2, 1.0])
@pytest.mark.parametrize("cutoff", [0.0, 1e-10])
def test_a_large_register(by, cutoff):
    n, circuit, other, expected = layered_pair(range(4, 130, 9), by)
    assert expected > 0
    bounds = pp.process_infidelity(circuit, other, min_abs_coeff=cutoff)
    assert bounds.lower <= expected <= bounds.upper
    floor = 4e-15 * n * circuit.num_rotations**2 if cutoff else 0.0
    if expected > 100 * floor:
        assert bounds.lower > expected / 40
    if expected < 0.1:
        assert bounds.upper < 4 * expected + 1.1 * floor


def test_with_a_cutoff_equal_circuits_have_the_floor_of_the_rounding():
    n, circuit, _, _ = layered_pair([], 0.0)
    assert pp.process_infidelity(circuit, circuit, min_abs_coeff=0.0) == pp.InfidelityBounds(0.0, 0.0)
    bounds = pp.process_infidelity(circuit, circuit)
    assert bounds.lower == 0.0
    assert bounds.upper == pytest.approx(4e-15 * n * circuit.num_rotations**2, rel=0.05)


def test_truncation_on_a_large_register():
    n, circuit, other, expected = layered_pair(range(4, 130, 9), 1e-2)
    exact = pp.process_infidelity(circuit, other, min_abs_coeff=0.0)
    bounds = pp.process_infidelity(circuit, other, min_abs_coeff=0.05)
    assert bounds.lower <= exact.lower <= expected <= exact.upper <= bounds.upper
    assert 0.5 * exact.lower < bounds.lower < exact.lower

    dropped = 0
    for qubit in range(n):
        operator = pp.PauliSum(n)
        operator.add("X", [qubit], 1.0)
        kept = pp.propagate(circuit, operator, min_abs_coeff=0.05)
        dropped += len(pp.propagate(circuit, operator, min_abs_coeff=0.0)) - len(kept)
    assert dropped > 0


def test_a_tolerance_ends_the_comparison_at_the_first_difference(monkeypatch):
    import paulipropagation_qdk._infidelity as module

    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return pp.propagate(*args, **kwargs)

    monkeypatch.setattr(module, "propagate", counted)
    n, circuit, other, expected = layered_pair([2, 120], 1e-2)

    full = pp.process_infidelity(circuit, other)
    assert len(calls) == 4 * n
    assert full.lower <= expected <= full.upper < 1e-3
    assert full.within(1e-3) is True and full.within(1e-9) is False

    calls.clear()
    loose = pp.process_infidelity(circuit, other, tolerance=1e-3)
    assert len(calls) == 4 * n
    assert loose == full

    calls.clear()
    early = pp.process_infidelity(circuit, other, tolerance=1e-9, threads=2)
    # Qubit 2 is the first that differs, and both of its operators change.
    assert len(calls) == 2 * (2 * 2 + 1)
    assert all(kwargs == {"min_abs_coeff": 1e-10, "threads": 2} for kwargs in calls)
    assert 1e-9 < early.lower <= full.lower
    assert early.upper == 1.0
    assert early.within(1e-9) is False


def test_the_last_operator_does_not_end_the_comparison_early():
    first, second = build(1, []), build(1, [("rx", (0,), 0.2)])
    expected = math.sin(0.1) ** 2
    full = pp.process_infidelity(first, second, min_abs_coeff=0.0)
    assert (full.lower, full.upper) == pytest.approx((expected, expected))
    # Only Z, the last of the two operators, tells the circuits apart.
    assert pp.process_infidelity(first, second, min_abs_coeff=0.0, tolerance=1e-3) == full


def test_circuits_at_the_largest_infidelity():
    for seed in range(12):
        rng = random.Random(f"early {seed}")
        gates = random_gates(rng, 2, 30)
        other = gates + [("x", (0,)), ("z", (0,))]
        assert infidelity(matrix_of(2, gates), matrix_of(2, other)) == pytest.approx(1.0)
        circuit, changed_circuit = build(2, gates), build(2, other)
        for tolerance in (None, 0.5):
            bounds = pp.process_infidelity(circuit, changed_circuit, min_abs_coeff=0.0, tolerance=tolerance)
            assert 1 - 1e-12 < bounds.lower <= 1.0
            assert bounds.upper == 1.0


def test_rounding_does_not_take_the_lower_bound_above_one(monkeypatch):
    import paulipropagation_qdk._infidelity as module

    def longer(*args, **kwargs):
        # An image that is too long by a few units in the last place, as rotations can leave it.
        # Which circuits do that depends on the sine and cosine of the platform.
        return pp.propagate(*args, **kwargs) * (1.0 + 1e-15)

    monkeypatch.setattr(module, "propagate", longer)
    # X and Z on the qubit both change sign, so the two images are at distance 2.
    circuit, other = build(1, []), build(1, [("x", (0,)), ("z", (0,))])
    operator = pp.PauliSum(1)
    operator.add("Z", [0], 1.0)
    assert 0.25 * (longer(circuit, operator) - longer(other, operator)).norm() ** 2 > 1.0
    for tolerance in (None, 0.5):
        bounds = pp.process_infidelity(circuit, other, min_abs_coeff=0.0, tolerance=tolerance)
        assert (bounds.lower, bounds.upper) == (1.0, 1.0)


def test_within():
    bounds = pp.InfidelityBounds(1e-6, 1e-4)
    assert bounds.within(1e-3) is True
    assert bounds.within(1e-4) is True
    assert bounds.within(1e-5) is None
    assert bounds.within(1e-6) is None
    assert bounds.within(1e-7) is False


def test_the_bounds_do_not_depend_on_the_threads():
    rng = random.Random("threads")
    n = 5
    gates = random_gates(rng, n, 40)
    circuit, other = build(n, gates), build(n, changed(rng, gates, 1e-3))
    results = {
        threads: pp.process_infidelity(circuit, other, min_abs_coeff=1e-6, threads=threads)
        for threads in (1, 2, 5)
    }
    assert results[1] == results[2] == results[5]
    assert results[1].lower > 0


def test_what_is_refused():
    circuit = pp.Circuit(2)
    circuit.h(0)
    with pytest.raises(ValueError, match="on 2 and 3 qubits"):
        pp.process_infidelity(circuit, pp.Circuit(3))
    with pytest.raises(ValueError, match="tolerance must be at least 0"):
        pp.process_infidelity(circuit, circuit, tolerance=-1e-9)
    with pytest.raises(ValueError, match="tolerance must be at least 0"):
        pp.process_infidelity(circuit, circuit, tolerance=math.nan)
    for cutoff in (-1.0, math.nan):
        with pytest.raises(ValueError, match="min_abs_coeff must be zero or positive"):
            pp.process_infidelity(circuit, circuit, min_abs_coeff=cutoff)
        with pytest.raises(ValueError, match="min_abs_coeff must be zero or positive"):
            pp.process_infidelity(pp.Circuit(0), pp.Circuit(0), min_abs_coeff=cutoff)
    assert pp.process_infidelity(pp.Circuit(0), pp.Circuit(0)) == pp.InfidelityBounds(0.0, 0.0)

    noisy = pp.Circuit(2)
    noisy.h(0)
    noisy.depolarizing(0.01, 0)
    damped = pp.Circuit(2)
    damped.amplitude_damping(0.1, 1)
    given = pp.Circuit(2)
    given.unitary([0], [[1, 0], [0, 1j]])
    mapped = pp.Circuit(2)
    mapped.transfer_map([1], [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)])
    for first, second, which in [(circuit, noisy, "second"), (noisy, circuit, "first"), (damped, circuit, "first")]:
        with pytest.raises(ValueError, match=f"the {which} circuit has a noise channel"):
            pp.process_infidelity(first, second)
    for first, second, which in [(circuit, given, "second"), (given, circuit, "first"), (mapped, circuit, "first")]:
        with pytest.raises(ValueError, match=f"the {which} circuit has a gate given as a matrix"):
            pp.process_infidelity(first, second)
