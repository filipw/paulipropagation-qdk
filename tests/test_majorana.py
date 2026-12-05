"""The truncations by Majorana length.

The length of a Pauli string is checked against products of Majorana operators that are
multiplied out label by label, the two rules against a rule written in Python, and the values
against free fermions on a grid and against dense matrices.

A hop between two modes of a Jordan-Wigner chain is `X Z...Z X + Y Z...Z Y`, with Z on the
qubits between them: a product of two Majorana operators, however far apart the qubits are.
"""

import itertools
import math
import random

import numpy as np
import pytest
from reference_helpers import label, label_matrix, multiply, reference_propagate, rotation_matrix, weight

import paulipropagation_qdk as pp


def jordan_wigner(num_qubits: int, order: list[int] | None = None) -> list[str]:
    """The Majorana operators with mode `j` on qubit `order[j]`."""
    order = list(range(num_qubits)) if order is None else order
    operators = []
    for mode, qubit in enumerate(order):
        for end in "XY":
            operators.append(label(num_qubits, "Z" * mode + end, [*order[:mode], qubit]))
    return operators


def inverse_mod_2(matrix: np.ndarray) -> np.ndarray:
    n = len(matrix)
    rows = np.concatenate([matrix % 2, np.eye(n, dtype=int)], axis=1)
    for column in range(n):
        pivot = next(r for r in range(column, n) if rows[r, column])
        rows[[column, pivot]] = rows[[pivot, column]]
        for r in range(n):
            if r != column and rows[r, column]:
                rows[r] ^= rows[column]
    return rows[:, n:]


def after_cx_gates(text: str, matrix: np.ndarray, inverse: np.ndarray | None = None) -> str:
    """The Pauli string that a circuit of CX gates takes a Pauli string to, without its sign.

    The circuit takes the basis state with bits `b` to the one with bits `matrix b`, so it
    takes the X-bits `x` of a Pauli string to `matrix x` and its Z-bits `z` to
    `(matrix^-1)^T z`.
    """
    x = matrix @ np.array([c in "XY" for c in text], dtype=int) % 2
    inverse = inverse_mod_2(matrix) if inverse is None else inverse
    z = inverse.T @ np.array([c in "YZ" for c in text], dtype=int) % 2
    return "".join("IZXY"[2 * a + b] for a, b in zip(x, z))


def linear_encoding(matrix: np.ndarray) -> list[str]:
    """The Majorana operators when qubit `i` holds the sum of `matrix[i, j]` times the
    occupation of mode `j`, modulo two: Jordan-Wigner after a circuit of CX gates."""
    inverse = inverse_mod_2(matrix)
    return [after_cx_gates(text, matrix, inverse) for text in jordan_wigner(len(matrix))]


def parity_matrix(n: int) -> np.ndarray:
    """Qubit `i` holds the parity of the modes up to `i`."""
    return np.tril(np.ones((n, n), dtype=int))


def bravyi_kitaev_matrix(n: int) -> np.ndarray:
    """The matrix of twice the size has the matrix twice on its diagonal and ones in the
    last row below the first of them."""
    matrix = np.ones((1, 1), dtype=int)
    while len(matrix) < n:
        size = len(matrix)
        below = np.zeros((size, size), dtype=int)
        below[-1, :] = 1
        matrix = np.block([[matrix, np.zeros((size, size), dtype=int)], [below, matrix]])
    return matrix[:n, :n]


def encodings(n: int) -> dict[str, list[str] | None]:
    return {
        "Jordan-Wigner": None,
        "modes from the last qubit": jordan_wigner(n, list(range(n))[::-1]),
        "parity": linear_encoding(parity_matrix(n)),
        "Bravyi-Kitaev": linear_encoding(bravyi_kitaev_matrix(n)),
    }


def lengths_of_products(operators: list[str]) -> dict[str, int]:
    """Every product of some of the operators, with the number of operators in it."""
    lengths = {}
    for chosen in itertools.product([False, True], repeat=len(operators)):
        text = "I" * len(operators[0])
        for operator, used in zip(operators, chosen):
            if used:
                text, _ = multiply(text, operator)
        assert text not in lengths
        lengths[text] = sum(chosen)
    return lengths


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("name", ["Jordan-Wigner", "modes from the last qubit", "parity", "Bravyi-Kitaev"])
def test_the_length_of_every_pauli_string(n, name):
    majoranas = encodings(n)[name]
    lengths = lengths_of_products(jordan_wigner(n) if majoranas is None else majoranas)
    assert len(lengths) == 4**n
    for text, length in lengths.items():
        assert pp.majorana_length(text, majoranas) == length, text


def test_the_encodings_differ():
    n = 4
    tables = [
        lengths_of_products(jordan_wigner(n) if majoranas is None else majoranas)
        for majoranas in encodings(n).values()
    ]
    for a, b in itertools.combinations(tables, 2):
        assert a != b
    # Z on the last qubit of four is the occupation of the last mode in Jordan-Wigner, and
    # the parity of all four in the two others.
    assert pp.majorana_length("IIIZ") == 2
    assert pp.majorana_length("IIIZ", encodings(n)["parity"]) == 8
    assert pp.majorana_length("IIIZ", encodings(n)["Bravyi-Kitaev"]) == 8


@pytest.mark.parametrize("n", [64, 65, 200, 512])
def test_the_length_on_a_wide_register(n):
    rng = random.Random(n)
    for name, operators in [
        ("Jordan-Wigner", jordan_wigner(n)),
        ("parity", linear_encoding(parity_matrix(n))),
        ("Bravyi-Kitaev", linear_encoding(bravyi_kitaev_matrix(n))),
    ]:
        majoranas = None if name == "Jordan-Wigner" else operators
        for count in [0, 1, 2, 5, n, 2 * n - 1, 2 * n]:
            text = "I" * n
            for operator in rng.sample(operators, count):
                text, _ = multiply(text, operator)
            assert pp.majorana_length(text, majoranas) == count, (name, count)


def random_rotations(rng: random.Random, n: int, count: int) -> pp.Circuit:
    circuit = pp.Circuit(n)
    for _ in range(count):
        qubits = rng.sample(range(n), rng.randint(1, 3))
        circuit.rotation("".join(rng.choice("XYZ") for _ in qubits), qubits, rng.uniform(-1.5, 1.5))
    return circuit


def same_terms(a: dict[str, float], b: dict[str, float]) -> bool:
    return all(abs(a.get(text, 0.0) - b.get(text, 0.0)) < 1e-12 for text in a.keys() | b.keys())


@pytest.mark.parametrize("name", ["Jordan-Wigner", "parity", "Bravyi-Kitaev"])
def test_the_rules_drop_what_a_rule_written_in_python_drops(name):
    # On rotations alone: after a Clifford gate the rule in Python is asked and these are not.
    n = 5
    rng = random.Random(7)
    majoranas = encodings(n)[name]
    lengths = lengths_of_products(jordan_wigner(n) if majoranas is None else majoranas)
    circuit = random_rotations(rng, n, 30)
    observable = pp.PauliSum(n)
    observable.add("Z", [2])
    observable.add("XY", [0, 4], -0.4)
    exact = pp.propagate(circuit, observable, min_abs_coeff=0.0)
    encoding = {} if majoranas is None else {"majoranas": majoranas}
    layers = [(paulis, qubits) for paulis, qubits, _ in circuit.gates]
    thetas = [theta for _, _, theta in circuit.gates]
    start = dict(observable.terms())

    for cap in [1, 2, 4, 6, 8, 10]:
        native = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_majorana_length=cap, **encoding)
        written = pp.propagate(
            circuit,
            observable,
            min_abs_coeff=0.0,
            custom_truncation=lambda text, coeff, cap=cap: lengths[text] > cap,
        )
        assert dict(native.terms()) == dict(written.terms()), cap
        assert all(lengths[text] <= cap for text, _ in native.terms())
        assert len(native) == len(exact) if cap == 2 * n else len(native) < len(exact)
        # And a propagation in Python that shares nothing with the engine.
        by_label = reference_propagate(n, layers, thetas, start, after_rotations=lambda text, _, cap=cap: lengths[text] > cap)
        assert same_terms(dict(native.terms()), by_label), cap

    for gamma, threshold in [(0.2, 1e-3), (0.5, 1e-4), (0.0, 1e-2)]:
        native = pp.propagate(
            circuit, observable, min_abs_coeff=0.0, majorana_damping=(gamma, threshold), **encoding
        )
        written = pp.propagate(
            circuit,
            observable,
            min_abs_coeff=0.0,
            custom_truncation=lambda text, coeff: abs(coeff) * 10 ** (-gamma * lengths[text]) < threshold,
        )
        assert dict(native.terms()) == dict(written.terms()), (gamma, threshold)
        assert 0 < len(native) < len(exact)
        by_label = reference_propagate(
            n,
            layers,
            thetas,
            start,
            after_rotations=lambda text, coeff: abs(coeff) * 10 ** (-gamma * lengths[text]) < threshold,
        )
        assert same_terms(dict(native.terms()), by_label), (gamma, threshold)


def test_a_clifford_gate_does_not_ask_about_the_length():
    # X on the third qubit is the product of five Majorana operators, Z of two.
    assert pp.majorana_length("IIXI") == 5 and pp.majorana_length("IIZI") == 2
    observable = pp.PauliSum(4)
    observable.add("Z", [2])

    turned = pp.Circuit(4)
    turned.h(2)
    assert dict(pp.propagate(turned, observable, max_majorana_length=3).terms()) == {"IIXI": 1.0}

    # A rotation asks about every term, also about those it leaves as they are. It acts on
    # the observable before the Clifford gate does, which comes first in the circuit.
    turned_first = pp.Circuit(4)
    turned_first.h(2)
    turned_first.rz(0.3, 0)
    assert dict(pp.propagate(turned_first, observable, max_majorana_length=3).terms()) == {"IIXI": 1.0}
    assert len(pp.propagate(turned_first, observable, max_majorana_length=1)) == 0
    assert len(pp.propagate(turned_first, observable, majorana_damping=(1.0, 1e-1))) == 0
    assert len(pp.propagate(turned_first, observable, majorana_damping=(1.0, 1e-3))) == 1


def test_a_clifford_gate_after_another_gate_is_refused_with_the_rules():
    # After the Clifford gate the rotation would be asked about X, of length five, where
    # the observable is Z, of length two: the circuit has to be rewritten first.
    observable = pp.PauliSum(4)
    observable.add("Z", [2])
    turned_last = pp.Circuit(4)
    turned_last.rz(0.3, 0)
    turned_last.h(2)
    noisy = pp.Circuit(4)
    noisy.depolarizing(0.1, 0)
    noisy.cx(0, 1)
    for circuit in [turned_last, noisy]:
        for rule in [{"max_majorana_length": 3}, {"majorana_damping": (1.0, 1e-4)}]:
            for call in [pp.propagate, pp.expectation, lambda c, o, **r: pp.propagate(c, o, heisenberg=False, **r)]:
                with pytest.raises(ValueError, match="every Clifford gate before every other gate"):
                    call(circuit, observable, **rule)
        # Without the rules there is nothing to refuse.
        assert len(pp.propagate(circuit, observable)) == 1
    rewritten = turned_last.cliffords_first()
    assert [name for name, _, _ in rewritten.gates] == ["h", "Z"]
    assert dict(pp.propagate(rewritten, observable, max_majorana_length=3).terms()) == {"IIXI": 1.0}
    # A rotation by a quarter turn is a rotation here, and a Clifford gate after the rewrite.
    quarter = pp.Circuit(4)
    quarter.rz(math.pi / 2, 2)
    quarter.h(2)
    with pytest.raises(ValueError, match="cliffords_first"):
        pp.propagate(quarter, observable, max_majorana_length=3)
    assert [name for name, _, _ in quarter.cliffords_first().gates] == ["s", "h"]
    assert len(pp.propagate(quarter.cliffords_first(), observable, max_majorana_length=3)) == 1


def test_a_gate_given_as_a_matrix_counts_as_another_gate():
    # The Hadamard gate as a matrix is no Clifford gate for the rules: they are asked after
    # it, about X on qubit 2, of length five, and it can stand after a rotation.
    hadamard = [[math.sqrt(0.5), math.sqrt(0.5)], [math.sqrt(0.5), -math.sqrt(0.5)]]
    observable = pp.PauliSum(4)
    observable.add("Z", [2])

    def circuit(turn, *, first: bool) -> pp.Circuit:
        gates = pp.Circuit(4)
        if first:
            turn(gates)
        gates.rzz(0.3, 0, 1)
        if not first:
            turn(gates)
        return gates

    def as_gate(gates):
        gates.h(2)

    def as_matrix(gates):
        gates.unitary([2], hadamard)

    assert dict(pp.propagate(circuit(as_gate, first=True), observable, max_majorana_length=3).terms()) == {"IIXI": 1.0}
    for first in [True, False]:
        by_matrix = circuit(as_matrix, first=first)
        assert dict(pp.propagate(by_matrix, observable).terms()) == pytest.approx({"IIXI": 1.0})
        assert len(pp.propagate(by_matrix, observable, max_majorana_length=3)) == 0
        assert len(pp.propagate(by_matrix, observable, max_majorana_length=5)) == 1
    with pytest.raises(ValueError, match="cliffords_first"):
        pp.propagate(circuit(as_gate, first=False), observable, max_majorana_length=3)


# Free fermions on a grid.


def bilinears(n: int) -> dict[str, tuple[int, int, int]]:
    """For the label of every product of two Majorana operators `a < b`: `(a, b, sign)` with
    `i g[a] g[b] = sign * label`."""
    operators = jordan_wigner(n)
    table = {}
    for a, b in itertools.combinations(range(2 * n), 2):
        text, power = multiply(operators[a], operators[b])
        assert power % 2 == 1
        table[text] = (a, b, 1 if (power + 1) % 4 == 0 else -1)
    return table


def evolve(h: np.ndarray, rotations: list[tuple[str, list[int], float]], table) -> np.ndarray:
    """The matrix of `U† O U` for `O = sum over a < b of h[a, b] i g[a] g[b]`, h antisymmetric.

    A rotation `exp(-i theta/2 P)` about `P = sign * i g[a] g[b]` takes `g[a]` to
    `cos g[a] + sign sin g[b]` and `g[b]` to `cos g[b] - sign sin g[a]` in an observable. The
    last rotation of the circuit acts on the observable first.
    """
    n = len(h) // 2
    h = h.copy()
    for paulis, qubits, theta in reversed(rotations):
        a, b, sign = table[label(n, paulis, qubits)]
        cos, sin = math.cos(theta), sign * math.sin(theta)
        turn = np.array([[cos, sin], [-sin, cos]])
        h[[a, b], :] = turn.T @ h[[a, b], :]
        h[:, [a, b]] = h[:, [a, b]] @ turn
    return h


def terms_of(h: np.ndarray, table) -> dict[str, float]:
    return {text: sign * h[a, b] for text, (a, b, sign) in table.items() if h[a, b] != 0.0}


def matrix_of(terms: dict[str, float], table) -> np.ndarray:
    size = 1 + max(b for _, b, _ in table.values())
    h = np.zeros((size, size))
    for text, coeff in terms.items():
        a, b, sign = table[text]
        h[a, b], h[b, a] = sign * coeff, -sign * coeff
    return h


def hopping_rotations(nx: int, ny: int, layers: int, rng: random.Random) -> list[tuple[str, list[int], float]]:
    """Hops between neighbours of a grid whose sites are numbered row by row, and a
    potential on every site, with random angles."""
    bonds = []
    for y in range(ny):
        for x in range(nx):
            q = y * nx + x
            if x + 1 < nx:
                bonds.append((q, q + 1))
            if y + 1 < ny:
                bonds.append((q, q + nx))
    rotations = []
    for _ in range(layers):
        for p, q in bonds:
            between = list(range(p + 1, q))
            theta = rng.uniform(-1.0, 1.0)
            for end in "XY":
                rotations.append((end + "Z" * len(between) + end, [p, *between, q], theta))
        for q in range(nx * ny):
            rotations.append(("Z", [q], rng.uniform(-1.0, 1.0)))
    return rotations


def circuit_of(n: int, rotations) -> pp.Circuit:
    circuit = pp.Circuit(n)
    for paulis, qubits, theta in rotations:
        circuit.rotation(paulis, qubits, theta)
    return circuit


def with_ladders(n: int, rotations) -> pp.Circuit:
    """The rotations the way a compiler writes them: every qubit turned to the Z basis, CX
    gates onto the last qubit, RZ, and all of it undone."""
    circuit = pp.Circuit(n)
    for paulis, qubits, theta in rotations:
        for pauli, q in zip(paulis, qubits):
            if pauli == "X":
                circuit.h(q)
            elif pauli == "Y":
                circuit.s_adj(q)
                circuit.h(q)
        for q in qubits[:-1]:
            circuit.cx(q, qubits[-1])
        circuit.rz(theta, qubits[-1])
        for q in reversed(qubits[:-1]):
            circuit.cx(q, qubits[-1])
        for pauli, q in zip(paulis, qubits):
            if pauli == "X":
                circuit.h(q)
            elif pauli == "Y":
                circuit.h(q)
                circuit.s(q)
    return circuit


def value_in(h: np.ndarray, occupied: list[int]) -> float:
    """The value of `O` in the state with the given modes occupied: only
    `i g[2j] g[2j+1] = -Z_j` has one, which is 1 on an occupied mode and -1 on an empty one."""
    return sum(h[2 * j, 2 * j + 1] * (1 if j in occupied else -1) for j in range(len(h) // 2))


def test_the_matrix_of_free_fermions_agrees_with_dense_matrices():
    # The reference itself, where a matrix of the whole register still fits.
    nx, ny = 2, 3
    n = nx * ny
    table = bilinears(n)
    rng = random.Random(3)
    rotations = hopping_rotations(nx, ny, 2, rng)
    start = {text: rng.uniform(-1, 1) for text in rng.sample(sorted(table), 6)}

    unitary = np.eye(2**n, dtype=complex)
    for paulis, qubits, theta in rotations:
        unitary = rotation_matrix(n, paulis, qubits, theta) @ unitary
    observable = sum(c * label_matrix(text) for text, c in start.items())
    evolved = unitary.conj().T @ observable @ unitary

    h = evolve(matrix_of(start, table), rotations, table)
    expected = sum(c * label_matrix(text) for text, c in terms_of(h, table).items())
    assert np.allclose(evolved, expected, atol=1e-12)
    for occupied in [[], [0, 3, 4], [1, 2, 3, 5]]:
        index = sum(1 << (n - 1 - q) for q in occupied)
        assert evolved[index, index].real == pytest.approx(value_in(h, occupied), abs=1e-12)


def test_free_fermions_on_a_grid_keep_the_length_two():
    nx, ny = 6, 6
    n = nx * ny
    table = bilinears(n)
    rotations = hopping_rotations(nx, ny, 3, random.Random(4))
    middle = (ny // 2) * nx + nx // 2
    # Every second site is occupied: the empty state is left as it is by hops.
    occupied = [q for q in range(n) if (q % nx + q // nx) % 2 == 0]
    start = {label(n, "Z", [middle]): 1.0}
    h = evolve(matrix_of(start, table), rotations, table)
    expected = terms_of(h, table)
    exact = value_in(h, occupied)
    assert len(expected) > 2000, "the observable has to spread"
    assert abs(exact) < 0.9

    observable = pp.PauliSum(n)
    observable.add("Z", [middle])
    circuit = circuit_of(n, rotations)
    evolved = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_majorana_length=2)
    got = dict(evolved.terms())
    for text in got.keys() | expected.keys():
        assert got.get(text, 0.0) == pytest.approx(expected.get(text, 0.0), abs=1e-12), text
    assert evolved.overlap_with_computational(occupied) == pytest.approx(exact, abs=1e-12)
    assert {pp.majorana_length(text) for text in got} == {2}

    # The same strings are heavy: a cap on the weight that keeps most of them loses the value.
    assert max(weight(text) for text in got) > 30
    by_weight = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_weight=16)
    assert len(by_weight) > len(got) // 2
    assert abs(by_weight.overlap_with_computational(occupied) - exact) > 1e-2

    # Written with ladders of CX gates, the circuit is the same once they are folded up.
    laddered = with_ladders(n, rotations)
    assert len(laddered) > 10 * len(circuit)
    folded = laddered.cliffords_first()
    assert len(folded) == len(circuit)
    for ours, (paulis, qubits, theta) in zip(folded.gates, rotations):
        assert ours[:2] == (paulis, qubits)
        assert ours[2] == pytest.approx(theta, abs=1e-15)
    evolved = pp.propagate(folded, observable, min_abs_coeff=0.0, max_majorana_length=2)
    assert evolved.overlap_with_computational(occupied) == pytest.approx(exact, abs=1e-12)
    # With the ladders in place the rotation in the middle of each would see the strings in
    # another basis, where the rule drops terms that belong to the result: it is refused.
    with pytest.raises(ValueError, match="cliffords_first"):
        pp.propagate(laddered, observable, min_abs_coeff=0.0, max_majorana_length=2)
    assert pp.expectation(laddered, observable, min_abs_coeff=0.0) == pytest.approx(
        pp.expectation(circuit, observable, min_abs_coeff=0.0), abs=1e-12
    )


# Interacting fermions, against dense matrices.


def interacting_rotations(nx: int, ny: int, steps: int, dt: float) -> list[tuple[str, list[int], float]]:
    """Trotter steps of hops and of a repulsion between neighbours of a grid."""
    bonds = []
    for y in range(ny):
        for x in range(nx):
            q = y * nx + x
            if x + 1 < nx:
                bonds.append((q, q + 1))
            if y + 1 < ny:
                bonds.append((q, q + nx))
    rotations = []
    for _ in range(steps):
        for p, q in bonds:
            between = list(range(p + 1, q))
            for end in "XY":
                rotations.append((end + "Z" * len(between) + end, [p, *between, q], dt))
        for p, q in bonds:
            rotations.append(("ZZ", [p, q], dt / 2))
            rotations.append(("Z", [p], -dt / 2))
            rotations.append(("Z", [q], -dt / 2))
    return rotations


def test_the_value_converges_as_the_cap_on_the_length_grows():
    nx, ny = 3, 3
    n = nx * ny
    rotations = interacting_rotations(nx, ny, steps=2, dt=0.3)
    occupied = [q for q in range(n) if q % 2 == 0]
    middle = n // 2

    state = np.zeros(2**n, dtype=complex)
    state[sum(1 << (n - 1 - q) for q in occupied)] = 1.0
    for paulis, qubits, theta in rotations:
        state = rotation_matrix(n, paulis, qubits, theta) @ state
    exact = float(np.real(np.vdot(state, label_matrix(label(n, "Z", [middle])) @ state)))

    circuit = pp.Circuit(n)
    for q in occupied:
        circuit.x(q)
    for paulis, qubits, theta in rotations:
        circuit.rotation(paulis, qubits, theta)
    observable = pp.PauliSum(n)
    observable.add("Z", [middle])

    untruncated = pp.propagate(circuit, observable, min_abs_coeff=0.0)
    assert untruncated.overlap_with_zero() == pytest.approx(exact, abs=1e-12)
    sizes, errors = [], []
    for cap in range(2, 2 * n + 1, 2):
        evolved = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_majorana_length=cap)
        sizes.append(len(evolved))
        errors.append(abs(evolved.overlap_with_zero() - exact))
        assert max(pp.majorana_length(text) for text, _ in evolved.terms()) <= cap
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1] // 20
    assert sizes[-1] == len(untruncated) and errors[-1] < 1e-12
    # The error falls with the cap, by a factor of ten and more from one cap to the third after.
    assert errors[0] > 1e-3
    for early, late in zip(errors, errors[3:]):
        assert late < early / 10 or late < 1e-12

    # A cap of six on the length keeps a sixth of the terms. The same cap on the weight
    # keeps twice as many and is further off.
    by_length = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_majorana_length=6)
    by_weight = pp.propagate(circuit, observable, min_abs_coeff=0.0, max_weight=6)
    assert len(by_length) < len(untruncated) // 5 and len(by_length) < len(by_weight)
    assert abs(by_length.overlap_with_zero() - exact) < 2e-3
    assert abs(by_weight.overlap_with_zero() - exact) > 5e-3
    damped = pp.propagate(circuit, observable, min_abs_coeff=0.0, majorana_damping=(0.2, 1e-5))
    assert len(damped) < len(untruncated) // 10
    assert abs(damped.overlap_with_zero() - exact) < 5e-3


def test_options_that_make_no_sense_are_rejected():
    n = 3
    circuit = pp.Circuit(n)
    circuit.rx(0.3, 1)
    observable = pp.PauliSum(n)
    observable.add("Z", [1])
    operators = jordan_wigner(n)

    def refused(**options) -> str:
        with pytest.raises(ValueError) as error:
            pp.propagate(circuit, observable, **options)
        return str(error.value)

    assert "majoranas is the encoding" in refused(majoranas=operators)
    assert "two Majorana operators for every qubit" in refused(max_majorana_length=2, majoranas=operators[:5])
    assert "anticommute" in refused(max_majorana_length=2, majoranas=[*operators[:5], "ZZI"])
    assert "characters for 3 qubits" in refused(max_majorana_length=2, majoranas=jordan_wigner(2) + ["ZZX", "ZZY"])
    assert "not one of I, X, Y, Z" in refused(max_majorana_length=2, majoranas=[*operators[:5], "ZZA"])
    assert "majorana_damping" in refused(majorana_damping=(float("nan"), 1e-3))
    assert "finite damping rate" in refused(majorana_damping=(float("inf"), 1e-3))
    assert "majorana_damping" in refused(majorana_damping=(0.1, -1.0))
    # Z on every qubit anticommutes with all the operators and can stand for any of them.
    # It is the product of all six, so the one it stands for is the product of the others.
    with_parity = [*operators[:5], "ZZZ"]
    assert pp.majorana_length("ZZZ", with_parity) == 1
    assert pp.majorana_length(operators[5], with_parity) == 6
    with pytest.raises(OverflowError):
        pp.propagate(circuit, observable, max_majorana_length=-1)
    with pytest.raises(ValueError, match="not one of"):
        pp.majorana_length("IAZ")
    with pytest.raises(ValueError, match="characters for 2 qubits"):
        pp.majorana_length("IZ", operators)
    with pytest.raises(ValueError, match="two Majorana operators"):
        pp.majorana_length("IZI", operators[:4])

    # A rule that drops nothing, and the encoding by its operators or by default.
    plain = dict(pp.propagate(circuit, observable).terms())
    assert dict(pp.propagate(circuit, observable, max_majorana_length=2 * n).terms()) == plain
    assert dict(pp.propagate(circuit, observable, majorana_damping=(0.0, 0.0)).terms()) == plain
    capped = dict(pp.propagate(circuit, observable, max_majorana_length=2).terms())
    assert capped == dict(pp.propagate(circuit, observable, max_majorana_length=2, majoranas=operators).terms())
    assert pp.expectation(circuit, observable, max_majorana_length=2, majoranas=operators) == pytest.approx(
        math.cos(0.3)
    )
