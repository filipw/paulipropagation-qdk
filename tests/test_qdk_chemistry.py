"""The expectation estimator for QDK/Chemistry.

Energies are checked against the wavefunctions that the circuits prepare, against the
estimator of QDK/Chemistry that samples, and against state vectors in numpy. The tests need
`qdk-chemistry`, which is not among the test dependencies, and are skipped without it.
"""

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("qdk_chemistry")

from qdk_chemistry.algorithms import available, create  # noqa: E402
from qdk_chemistry.data import (  # noqa: E402
    AlgorithmRef,
    Circuit,
    MajoranaMapping,
    QuantumErrorProfile,
    QubitOperator,
    Structure,
    TaperingSpecification,
)
from qdk_chemistry.data.qubit_operator.containers.sum_of_squares import (  # noqa: E402
    RotatedPaulis,
    SumOfSquaresContainer,
    SumOfSquaresMetadata,
)
from qdk_chemistry.utils import Logger  # noqa: E402
from reference_helpers import label_matrix, reference_propagate  # noqa: E402
from test_majorana import (  # noqa: E402
    after_cx_gates,
    bravyi_kitaev_matrix,
    jordan_wigner,
    linear_encoding,
    parity_matrix,
)

import paulipropagation_qdk as pp  # noqa: E402
from paulipropagation_qdk._chemistry import _interleaved, _labels  # noqa: E402

Logger.set_global_level("error")

MOLECULES = {
    # name: symbols, positions on a line in bohr, charge, electrons of each spin
    "H2": (["H", "H"], [0.0, 1.4], 0, 1),
    "HeH+": (["He", "H"], [0.0, 1.5], 1, 1),
    "H4": (["H"] * 4, [0.0, 1.7, 3.4, 5.1], 0, 2),
    "H3+": (["H"] * 3, [0.0, 1.6, 3.5], 1, 1),
}
MAPPINGS = {
    "jordan-wigner": MajoranaMapping.jordan_wigner,
    "bravyi-kitaev": MajoranaMapping.bravyi_kitaev,
    "bravyi-kitaev-tree": MajoranaMapping.bravyi_kitaev_tree,
    "parity": MajoranaMapping.parity,
}


class Molecule:
    """A molecule in the minimal basis: its Hamiltonian, and the Hartree-Fock and the exact
    wavefunction with their energies, without the constant of the nuclei."""

    def __init__(self, name: str) -> None:
        symbols, positions, charge, self.electrons = MOLECULES[name]
        structure = Structure(np.array([[0.0, 0.0, z] for z in positions]), symbols)
        energy, self.hartree_fock = create("scf_solver").run(structure, charge, 1, "sto-3g")
        self.hamiltonian = create("hamiltonian_constructor").run(self.hartree_fock.get_orbitals())
        core = self.hamiltonian.get_core_energy()
        self.hartree_fock_energy = energy - core
        solver = create("multi_configuration_calculator", "macis_cas")
        energy, self.exact = solver.run(self.hamiltonian, self.electrons, self.electrons)
        self.exact_energy = energy - core
        self.num_qubits = 2 * len(positions)

    def qubit_hamiltonian(self, encoding: str = "jordan-wigner") -> QubitOperator:
        return create("qubit_mapper", "qdk").run(self.hamiltonian, MAPPINGS[encoding](self.num_qubits))


@pytest.fixture(scope="module")
def molecules() -> dict[str, Molecule]:
    return {name: Molecule(name) for name in MOLECULES}


def estimate(circuit, hamiltonian, noise=None, **settings):
    result, data = create("expectation_estimator", "pauli_propagation", **settings).run(circuit, hamiltonian, 0, noise)
    assert result.energy_variance == 0.0
    assert data.hamiltonians == [hamiltonian] and data.bitstring_counts == [] and data.shots_list == []
    return result


def test_the_estimator_is_created_by_name_with_no_import():
    assert "pauli_propagation" in available()["expectation_estimator"]
    script = (
        "from qdk_chemistry.algorithms import create\n"
        "estimator = create('expectation_estimator', 'pauli_propagation', max_majorana_length=6)\n"
        "print(type(estimator._algo).__module__, estimator.settings().get('max_majorana_length'))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["paulipropagation_qdk._chemistry", "6"]
    # The module of the estimator can be imported before QDK/Chemistry, and without a warning.
    script = (
        "import paulipropagation_qdk.chemistry as chemistry\n"
        "from qdk_chemistry.algorithms import create\n"
        "estimator = create('expectation_estimator', 'pauli_propagation')\n"
        "print(type(estimator._algo) is chemistry.PauliPropagationEstimator)\n"
    )
    done = subprocess.run(
        [sys.executable, "-W", "error::UserWarning", "-c", script], capture_output=True, text=True, check=True
    )
    assert done.stdout.split() == ["True"]
    assert create("expectation_estimator", "pauli_propagation").settings().to_dict() == {
        "max_majorana_length": -1,
        "max_terms": -1,
        "max_weight": -1,
        "min_abs_coeff": 1e-10,
        "term_expectations": False,
    }


@pytest.mark.parametrize("name", ["H2", "HeH+", "H4"])
@pytest.mark.parametrize("preparation", ["sparse_isometry", "dense_pure_state"])
def test_the_energy_of_a_prepared_wavefunction(molecules, name, preparation):
    molecule = molecules[name]
    hamiltonian = molecule.qubit_hamiltonian()
    prepare = create("state_prep", preparation)
    assert estimate(prepare.run(molecule.exact), hamiltonian).energy_expectation_value == pytest.approx(
        molecule.exact_energy, abs=1e-9
    )
    assert estimate(prepare.run(molecule.hartree_fock), hamiltonian).energy_expectation_value == pytest.approx(
        molecule.hartree_fock_energy, abs=1e-9
    )
    assert molecule.hartree_fock_energy - molecule.exact_energy > 1e-3


def test_every_term_agrees_with_the_estimator_that_samples(molecules):
    # The two atoms differ, so no two qubits can change places unnoticed.
    molecule = molecules["HeH+"]
    hamiltonian = molecule.qubit_hamiltonian()
    circuit = create("state_prep", "sparse_isometry").run(molecule.exact)
    ours = estimate(circuit, hamiltonian, term_expectations=True)
    assert ours.energy_expectation_value == pytest.approx(molecule.exact_energy, abs=1e-9)
    (values,) = ours.expvals_each_term
    assert [list(each) for each in ours.variances_each_term] == [[0.0] * len(values)]
    assert len(values) == len(hamiltonian.pauli_strings) == 27
    assert float(np.dot(values, np.real(hamiltonian.coefficients))) == ours.energy_expectation_value

    shots = 3_000
    measured = [text for text in hamiltonian.pauli_strings if set(text) != {"I"}]
    sampled, _ = create("expectation_estimator", "qdk").run(circuit, hamiltonian, shots * len(measured))
    assert abs(sampled.energy_expectation_value - ours.energy_expectation_value) < 5 * sampled.energy_variance**0.5
    by_text = dict(zip(hamiltonian.pauli_strings, values, strict=True))
    assert by_text["IIII"] == 1.0
    distinct = set()
    for text, (theirs,) in zip(measured, sampled.expvals_each_term, strict=True):
        assert abs(theirs - by_text[text]) < 5 * ((1 - by_text[text] ** 2) / shots) ** 0.5 + 1e-9, text
        distinct.add(round(by_text[text], 3))
    assert len(distinct) > 8

    # Hartree-Fock is a basis state: every value is 0, 1 or -1, also when sampled.
    circuit = create("state_prep", "sparse_isometry").run(molecule.hartree_fock)
    (values,) = estimate(circuit, hamiltonian, term_expectations=True).expvals_each_term
    sampled, _ = create("expectation_estimator", "qdk").run(circuit, hamiltonian, 100 * len(measured))
    by_text = dict(zip(hamiltonian.pauli_strings, values, strict=True))
    signs = set()
    for text, (theirs,) in zip(measured, sampled.expvals_each_term, strict=True):
        if set(text) <= {"I", "Z"}:
            assert theirs == by_text[text] and abs(theirs) == 1.0, text
            signs.add((text, theirs))
        else:
            assert by_text[text] == 0.0, text
    assert {sign for _, sign in signs} == {1.0, -1.0}


def ladder(text: str, theta: float) -> list[str]:
    """OpenQASM for `exp(-i theta/2 P)`: every qubit turned to the Z basis, CX gates onto the
    last qubit, RZ, and all of it undone. The label has qubit 0 first."""
    qubits = [q for q, pauli in enumerate(text) if pauli != "I"]
    turn = {"X": ["h q[{}];"], "Y": ["sdg q[{}];", "h q[{}];"], "Z": []}
    back = {"X": ["h q[{}];"], "Y": ["h q[{}];", "s q[{}];"], "Z": []}
    before = [gate.format(q) for q in qubits for gate in turn[text[q]]]
    after = [gate.format(q) for q in qubits for gate in back[text[q]]]
    onto = [f"cx q[{q}], q[{qubits[-1]}];" for q in qubits[:-1]]
    return [*before, *onto, f"rz({theta!r}) q[{qubits[-1]}];", *onto[::-1], *after]


def test_a_trotter_circuit_has_one_energy_in_every_encoding(molecules):
    # A step of time evolution from the Hartree-Fock state. Bravyi-Kitaev and parity are
    # Jordan-Wigner after a circuit of CX gates, which takes every Pauli string of the
    # Hamiltonian to one Pauli string. So the three circuits are one circuit in three
    # bases, and a cap on the Majorana length drops the same terms in each.
    molecule = molecules["H4"]
    n = molecule.num_qubits
    occupied = [0, 1, 4, 5]  # the two lowest orbitals of each spin, one spin after the other
    dt = 0.2
    in_jordan_wigner = molecule.qubit_hamiltonian()
    # In the order of the labels: a Trotter step depends on the order of its terms, and the
    # mapper lists them in an order of its own.
    terms = sorted(
        (text[::-1], float(np.real(coefficient)))
        for text, coefficient in zip(in_jordan_wigner.pauli_strings, in_jordan_wigner.coefficients, strict=True)
    )
    assert len(terms) == 185

    state = np.zeros(2**n, dtype=complex)
    state[sum(1 << (n - 1 - q) for q in occupied)] = 1.0
    matrices = {text: label_matrix(text) for text, _ in terms}
    hamiltonian = sum(coefficient * matrices[text] for text, coefficient in terms)
    assert np.real(np.vdot(state, hamiltonian @ state)) == pytest.approx(molecule.hartree_fock_energy, abs=1e-9)
    for text, coefficient in terms:
        if set(text) != {"I"}:
            angle = 2 * coefficient * dt
            state = np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * (matrices[text] @ state)
    exact = float(np.real(np.vdot(state, hamiltonian @ state)))
    assert abs(exact - molecule.hartree_fock_energy) > 1e-3

    bases = {"jordan-wigner": np.eye(n, dtype=int), "bravyi-kitaev": bravyi_kitaev_matrix(n), "parity": parity_matrix(n)}
    errors = {}
    for encoding, matrix in bases.items():
        mapped = molecule.qubit_hamiltonian(encoding)
        coefficients = {
            text[::-1]: float(np.real(c)) for text, c in zip(mapped.pauli_strings, mapped.coefficients, strict=True)
        }
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"]
        bits = matrix @ np.array([q in occupied for q in range(n)], dtype=int) % 2
        lines += [f"x q[{q}];" for q in range(n) if bits[q]]
        for text, coefficient in terms:
            if set(text) != {"I"}:
                image = after_cx_gates(text, matrix)
                assert abs(coefficients[image]) == pytest.approx(abs(coefficient), abs=1e-12)
                lines += ladder(image, 2 * coefficients[image] * dt)
        compiled = Circuit(qasm="\n".join(lines)).get_qir()
        circuit = Circuit(qir=str(compiled), encoding=encoding)
        for cap in [-1, 4, 8, 2 * n]:
            energy = estimate(circuit, mapped, max_majorana_length=cap, min_abs_coeff=0.0).energy_expectation_value
            errors[encoding, cap] = energy - exact
        by_weight = estimate(circuit, mapped, max_weight=4, min_abs_coeff=0.0).energy_expectation_value
        errors[encoding, "weight"] = by_weight - exact

    for encoding in bases:
        assert abs(errors[encoding, -1]) < 1e-9 and abs(errors[encoding, 2 * n]) < 1e-9
        for cap in [4, 8]:
            assert errors[encoding, cap] == pytest.approx(errors["jordan-wigner", cap], abs=1e-9)
        assert abs(errors[encoding, 4]) > 1e-4
        assert abs(errors[encoding, 8]) < abs(errors[encoding, 4]) / 20
    # A cap on the weight is another cut in every encoding.
    by_weight = [errors[encoding, "weight"] for encoding in bases]
    assert max(by_weight) - min(by_weight) > 1e-3


def test_the_trotter_circuits_of_qdk_chemistry_fold_up_into_the_terms(molecules):
    molecule = molecules["H4"]
    hamiltonian = molecule.qubit_hamiltonian()
    evolution = create("hamiltonian_unitary_builder", "trotter", time=0.1, num_divisions=1).run(hamiltonian)
    circuit = create("circuit_mapper", "pauli_sequence").run(evolution)
    gates = pp.circuit_from_qir(str(circuit.get_qir()))
    folded = gates.cliffords_first()
    assert len(gates) > 10 * len(folded)

    # One rotation for every term but the identity, in the order of the Hamiltonian, about
    # the Pauli string of the term and by twice its coefficient times the time.
    n = molecule.num_qubits
    listed = [
        (text, float(np.real(coefficient)))
        for text, coefficient in zip(hamiltonian.pauli_strings, hamiltonian.coefficients, strict=True)
        if set(text) != {"I"}
    ]
    for (paulis, qubits, angle), (expected, coefficient) in zip(folded.gates, listed, strict=True):
        text = "".join(dict(zip(qubits, paulis)).get(q, "I") for q in range(n))
        assert text[::-1] == expected
        assert angle == pytest.approx(2 * coefficient * 0.1, abs=1e-14)
        # A term of the Hamiltonian is a product of two or of four Majorana operators.
        assert pp.majorana_length(text) in (2, 4)


def test_noise_agrees_with_the_noisy_simulator(molecules):
    molecule = molecules["HeH+"]
    circuit = create("state_prep", "sparse_isometry").run(molecule.exact)
    # Z operators only: the estimator that samples then adds no gates of its own before it
    # measures, which would have noise too.
    observable = QubitOperator(
        pauli_strings=["IIIZ", "IZII", "IZIZ", "ZIIZ", "ZZII"],
        coefficients=np.array([1.0, 0.5, 0.25, 0.3, 0.7]),
        encoding="jordan-wigner",
    )
    noise = QuantumErrorProfile(
        name="depolarizing",
        description="errors after CX and H",
        errors={"cx": {"depolarizing_error": 0.02}, "h": {"depolarizing_error": 0.01}},
    )
    ours = estimate(circuit, observable, noise, term_expectations=True)
    clean = estimate(circuit, observable, term_expectations=True)
    assert abs(ours.energy_expectation_value - clean.energy_expectation_value) > 0.2

    shots = 60_000
    simulator = AlgorithmRef("circuit_executor", "qdk_full_state_simulator")
    sampler = create("expectation_estimator", "qdk", circuit_executor=simulator)
    sampled, _ = sampler.run(circuit, observable, 5 * shots, noise)
    assert abs(sampled.energy_expectation_value - ours.energy_expectation_value) < 5 * sampled.energy_variance**0.5
    for (theirs,), value in zip(sampled.expvals_each_term, ours.expvals_each_term[0], strict=True):
        assert abs(theirs - value) < 5 * ((1 - value**2) / shots) ** 0.5


def test_the_settings_reach_the_propagation(molecules):
    molecule = molecules["H4"]
    hamiltonian = molecule.qubit_hamiltonian()
    circuit = create("state_prep", "sparse_isometry").run(molecule.exact)
    gates = pp.circuit_from_qir(str(circuit.get_qir())).cliffords_first()
    observable = pp.PauliSum(molecule.num_qubits)
    for text, coefficient in zip(hamiltonian.pauli_strings, hamiltonian.coefficients, strict=True):
        observable.add(text[::-1], list(range(molecule.num_qubits)), float(np.real(coefficient)))

    exact = pp.expectation(gates, observable)
    seen = set()
    for settings in [
        {"max_weight": 3},
        {"min_abs_coeff": 1e-3},
        {"max_terms": 50},
        {"max_majorana_length": 6},
        {"max_majorana_length": 10, "max_weight": 5, "min_abs_coeff": 1e-5, "max_terms": 2000},
    ]:
        direct = pp.expectation(gates, observable, **settings)
        assert estimate(circuit, hamiltonian, **settings).energy_expectation_value == direct, settings
        assert abs(direct - exact) > 1e-6, settings
        seen.add(direct)
    assert len(seen) == 5

    # The number of shots says nothing to an estimator that does not sample.
    estimator = create("expectation_estimator", "pauli_propagation")
    energies = {estimator.run(circuit, hamiltonian, shots)[0].energy_expectation_value for shots in [0, 1, 10**6]}
    assert energies == {exact}


def test_the_majorana_operators_are_those_of_the_mappings():
    # The tables of QDK/Chemistry against operators made from the definition of each encoding.
    for n in range(1, 13):
        assert _labels(MajoranaMapping.jordan_wigner(n)) == jordan_wigner(n)
        assert _labels(MajoranaMapping.parity(n)) == linear_encoding(parity_matrix(n))
        assert _labels(MajoranaMapping.bravyi_kitaev(n)) == linear_encoding(bravyi_kitaev_matrix(n))
    # The two Bravyi-Kitaev encodings are one on a power of two of qubits and differ on six.
    assert _labels(MajoranaMapping.bravyi_kitaev_tree(8)) == _labels(MajoranaMapping.bravyi_kitaev(8))
    assert _labels(MajoranaMapping.bravyi_kitaev_tree(6)) != _labels(MajoranaMapping.bravyi_kitaev(6))


@pytest.mark.parametrize("name", ["HeH+", "H3+", "H4"])
@pytest.mark.parametrize("encoding", list(MAPPINGS))
def test_the_terms_of_a_hamiltonian_are_short_in_its_encoding(molecules, name, encoding):
    # A Hamiltonian of electrons is a sum of products of two and of four Majorana operators,
    # whatever the encoding: that holds for the operators of the encoding and no others.
    molecule = molecules[name]
    n = molecule.num_qubits
    hamiltonian = molecule.qubit_hamiltonian(encoding)
    assert hamiltonian.encoding == encoding and str(hamiltonian.fermion_mode_order) == "blocked"
    operators = _labels(MAPPINGS[encoding](n))
    texts = [text[::-1] for text in hamiltonian.pauli_strings]
    assert {pp.majorana_length(text, operators) for text in texts} == {0, 2, 4}
    for other in MAPPINGS:
        theirs = _labels(MAPPINGS[other](n))
        if theirs != operators:
            assert max(pp.majorana_length(text, theirs) for text in texts) > 4, other
    if encoding != "jordan-wigner":
        # With the qubits in the other order the terms are not short, so the order is seen.
        assert max(pp.majorana_length(text[::-1], operators) for text in texts) > 4


def jordan_wigner_length(text: str) -> int:
    """The Majorana length with mode j on qubit j, counted from the last qubit down."""
    length, above = 0, False
    for pauli in reversed(text):
        x, z = pauli in "XY", pauli in "YZ"
        second = z != above
        first = x != second
        length += first + second
        above ^= x
    return length


def test_interleaved_modes_have_two_readings(molecules):
    # Jordan-Wigner applied to interleaved modes, mode j on qubit j, carries the same label
    # as a blocked Hamiltonian whose qubits were moved. The terms of the Hamiltonian tell
    # the two apart: they are short in one set of operators only.
    molecule = molecules["H4"]
    n, dt = molecule.num_qubits, 0.2
    chain = [list(operator) for operator in MajoranaMapping.jordan_wigner(n).table]

    def place(mode: int) -> int:
        return 2 * mode if mode < n // 2 else 2 * (mode - n // 2) + 1

    table = [chain[2 * place(mode) + which] for mode in range(n) for which in range(2)]
    mapped = create("qubit_mapper", "qdk").run(molecule.hamiltonian, MajoranaMapping.from_table(table, "interleaved"))
    in_place = QubitOperator(
        pauli_strings=list(mapped.pauli_strings),
        coefficients=np.asarray(mapped.coefficients),
        encoding="jordan-wigner",
        fermion_mode_order="interleaved",
    )
    moved = molecule.qubit_hamiltonian().to_interleaved(n // 2)
    assert not in_place.equiv(moved)
    assert np.linalg.eigvalsh(in_place.to_matrix())[0] == pytest.approx(np.linalg.eigvalsh(moved.to_matrix())[0])

    energies = {}
    for name, hamiltonian in [("in place", in_place), ("moved", moved)]:
        # In the order of the labels, whatever order the mapper lists the terms in.
        terms = sorted(
            (text[::-1], float(np.real(coefficient)))
            for text, coefficient in zip(hamiltonian.pauli_strings, hamiltonian.coefficients, strict=True)
        )
        lengths = {jordan_wigner_length(text) for text, _ in terms}
        assert (lengths == {0, 2, 4}) == (name == "in place")
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"]
        lines += [f"x q[{place(mode)}];" for mode in [0, 1, 4, 5]]
        circuit = pp.Circuit(n)
        for mode in [0, 1, 4, 5]:
            circuit.x(place(mode))
        for text, coefficient in terms:
            if set(text) != {"I"}:
                lines += ladder(text, 2 * coefficient * dt)
                qubits = [q for q in range(n) if text[q] != "I"]
                circuit.rotation("".join(text[q] for q in qubits), qubits, 2 * coefficient * dt)
        compiled = Circuit(qir=str(Circuit(qasm="\n".join(lines)).get_qir()), encoding="jordan-wigner")
        observable = pp.PauliSum(n)
        for text, coefficient in terms:
            observable.add(text, list(range(n)), coefficient)
        for cap in [-1, 4, 6]:
            energy = estimate(compiled, hamiltonian, max_majorana_length=cap, min_abs_coeff=0.0)
            energies[name, cap] = energy.energy_expectation_value
        if name == "in place":
            # The operators of Jordan-Wigner on the qubits as they are.
            for cap in [4, 6]:
                reference = pp.expectation(circuit, observable, min_abs_coeff=0.0, max_majorana_length=cap)
                assert energies[name, cap] == pytest.approx(reference, abs=1e-12)
    # The terms come in another order, so the two Trotter steps differ, by less than the caps cut.
    for cap in [4, 6]:
        assert abs(energies["in place", cap] - energies["in place", -1]) > 1e-5


def test_interleaved_modes_that_read_both_ways_are_refused():
    # A Hubbard chain with hopping between neighbours: Jordan-Wigner with mode j on qubit j,
    # the two spins of site i on qubits 2 i and 2 i + 1. Its terms are short in the operators
    # of a moved blocked Hamiltonian too, so the label does not say which to count.
    sites, hopping, repulsion = 4, 1.0, 2.0
    n = 2 * sites
    terms: dict[str, float] = {}

    def add(operators: dict[int, str], coefficient: float) -> None:
        text = "".join(operators.get(q, "I") for q in range(n))
        terms[text] = terms.get(text, 0.0) + coefficient

    for site in range(sites - 1):
        for spin in range(2):
            a, b = 2 * site + spin, 2 * (site + 1) + spin
            for end in "XY":
                add({a: end, a + 1: "Z", b: end}, -hopping / 2)
    for site in range(sites):
        add({}, repulsion / 4)
        add({2 * site: "Z"}, -repulsion / 4)
        add({2 * site + 1: "Z"}, -repulsion / 4)
        add({2 * site: "Z", 2 * site + 1: "Z"}, repulsion / 4)

    def hamiltonian(order: str | None) -> QubitOperator:
        return QubitOperator(
            pauli_strings=[text[::-1] for text in terms],
            coefficients=np.array(list(terms.values())),
            encoding="jordan-wigner",
            fermion_mode_order=order,
        )

    moved = _interleaved(_labels(MajoranaMapping.jordan_wigner(n)))
    assert {jordan_wigner_length(text) for text in terms} == {0, 2, 4}
    assert {pp.majorana_length(text, moved) for text in terms} == {0, 2, 4}
    assert any(jordan_wigner_length(text) != pp.majorana_length(text, moved) for text in terms)

    circuit = Circuit(qasm="\n".join(["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", "x q[0];", "x q[3];"]))
    with pytest.raises(ValueError, match="cannot tell which operators to count"):
        estimate(circuit, hamiltonian("interleaved"), max_majorana_length=6)
    # Without a cap there is nothing to count, and an order that says nothing of interleaving
    # means the operators of the encoding on the qubits as they are.
    energy = estimate(circuit, hamiltonian("interleaved")).energy_expectation_value
    for order in [None, "blocked"]:
        capped = estimate(circuit, hamiltonian(order), max_majorana_length=6).energy_expectation_value
        assert capped == pytest.approx(energy, abs=1e-12)

    # Hopping to the second neighbour is a product of two operators on the qubits as they
    # are, and of six in the operators of a moved Hamiltonian: now the terms say which to
    # count, and a cap counts the operators of Jordan-Wigner in place.
    for site in range(sites - 2):
        for spin in range(2):
            a, b = 2 * site + spin, 2 * (site + 2) + spin
            for end in "XY":
                add({a: end, a + 1: "Z", a + 2: "Z", a + 3: "Z", b: end}, -hopping / 4)
    assert {jordan_wigner_length(text) for text in terms} == {0, 2, 4}
    assert max(pp.majorana_length(text, moved) for text in terms) == 6

    dt = 0.2
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", "x q[0];", "x q[3];"]
    step = pp.Circuit(n)
    step.x(0)
    step.x(3)
    observable = pp.PauliSum(n)
    for text, coefficient in terms.items():
        observable.add(text, list(range(n)), coefficient)
        if set(text) != {"I"}:
            lines += ladder(text, 2 * coefficient * dt)
            qubits = [q for q in range(n) if text[q] != "I"]
            step.rotation("".join(text[q] for q in qubits), qubits, 2 * coefficient * dt)
    compiled = Circuit(qasm="\n".join(lines))
    exact = estimate(compiled, hamiltonian("interleaved"), min_abs_coeff=0.0).energy_expectation_value
    capped = estimate(compiled, hamiltonian("interleaved"), max_majorana_length=4, min_abs_coeff=0.0)
    reference = pp.expectation(step, observable, min_abs_coeff=0.0, max_majorana_length=4)
    assert capped.energy_expectation_value == pytest.approx(reference, abs=1e-12)
    assert abs(reference - exact) > 1e-4


@pytest.mark.parametrize("encoding", list(MAPPINGS))
def test_interleaved_operators_are_those_that_qdk_chemistry_moves(encoding):
    # A Hamiltonian that conserves each spin has the same lengths whichever spin comes
    # first, so this takes the Majorana operators themselves, one by one.
    for n in [4, 6, 8]:
        operators = _labels(MAPPINGS[encoding](n))
        blocked = QubitOperator(
            pauli_strings=[text[::-1] for text in operators],
            coefficients=np.arange(1, 2 * n + 1, dtype=complex),
        )
        moved = blocked.to_interleaved(n // 2)
        by_coefficient = dict(zip(np.real(moved.coefficients).round().astype(int), moved.pauli_strings, strict=True))
        assert [by_coefficient[i + 1][::-1] for i in range(2 * n)] == _interleaved(operators)


def test_a_cap_follows_the_order_of_the_modes(molecules):
    # The qubits of the two spins one after the other, and interleaved. The Trotter step is
    # one fermionic circuit in both, so a cap on the length gives one energy, which is that
    # of a propagation on labels in Python.
    molecule = molecules["H4"]
    n, dt = molecule.num_qubits, 0.2
    blocked = molecule.qubit_hamiltonian()
    interleaved = blocked.to_interleaved(n // 2)
    assert interleaved.encoding == "jordan-wigner" and str(interleaved.fermion_mode_order) == "interleaved"

    def moved(q: int) -> int:
        return 2 * q if q < n // 2 else 2 * (q - n // 2) + 1

    energies, circuits = {}, {}
    for order, hamiltonian in [("blocked", blocked), ("interleaved", interleaved)]:
        occupied = [0, 1, 4, 5] if order == "blocked" else [moved(q) for q in [0, 1, 4, 5]]

        def as_blocked(text: str, order=order) -> str:
            return text if order == "blocked" else "".join(text[moved(q)] for q in range(n))

        def length(text: str) -> int:
            return jordan_wigner_length(as_blocked(text))

        # Both in the order of the blocked labels, so that the two steps are one circuit
        # whatever order the mapper lists the terms in.
        terms = sorted(
            (
                (text[::-1], float(np.real(coefficient)))
                for text, coefficient in zip(hamiltonian.pauli_strings, hamiltonian.coefficients, strict=True)
            ),
            key=lambda term: as_blocked(term[0]),
        )
        assert {length(text) for text, _ in terms} == {0, 2, 4}
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"]
        lines += [f"x q[{q}];" for q in occupied]
        layers, thetas = [], []
        for text, coefficient in terms:
            if set(text) != {"I"}:
                lines += ladder(text, 2 * coefficient * dt)
                qubits = [q for q in range(n) if text[q] != "I"]
                layers.append(("".join(text[q] for q in qubits), qubits))
                thetas.append(2 * coefficient * dt)
        circuit = Circuit(qir=str(Circuit(qasm="\n".join(lines)).get_qir()), encoding="jordan-wigner")
        circuits[order] = circuit
        energies[order, -1] = estimate(circuit, hamiltonian, min_abs_coeff=0.0).energy_expectation_value
        for cap in [4, 6]:
            evolved = reference_propagate(
                n, layers, thetas, dict(terms), after_rotations=lambda text, _, cap=cap, length=length: length(text) > cap
            )
            reference = sum(
                coefficient * (-1) ** sum(text[q] == "Z" for q in occupied)
                for text, coefficient in evolved.items()
                if set(text) <= {"I", "Z"}
            )
            energy = estimate(circuit, hamiltonian, max_majorana_length=cap, min_abs_coeff=0.0).energy_expectation_value
            assert energy == pytest.approx(reference, abs=1e-9), (order, cap)
            energies[order, cap] = energy

    for cap in [-1, 4, 6]:
        assert energies["interleaved", cap] == pytest.approx(energies["blocked", cap], abs=1e-9)
    assert abs(energies["blocked", 4] - energies["blocked", -1]) > 1e-3
    assert 1e-5 < abs(energies["blocked", 6] - energies["blocked", -1]) < 1e-3

    def refused(circuit, hamiltonian, cap) -> str:
        with pytest.raises(ValueError) as error:
            estimate(circuit, hamiltonian, max_majorana_length=cap)
        return str(error.value)

    # The interleaved strings without their order are not those of a Jordan-Wigner
    # Hamiltonian with one spin after the other, and a cap that would cut them is refused.
    unordered = QubitOperator(
        pauli_strings=list(interleaved.pauli_strings),
        coefficients=np.asarray(interleaved.coefficients),
        encoding="jordan-wigner",
    )
    assert "not in this encoding with this order of the modes" in refused(circuits["interleaved"], unordered, 6)
    # So is a cap below the terms of the Hamiltonian itself.
    assert "max_majorana_length=2 is too small" in refused(circuits["blocked"], blocked, 2)
    assert "max_majorana_length=3 is too small" in refused(circuits["interleaved"], interleaved, 3)


def test_what_cannot_be_done_is_refused(molecules):
    molecule = molecules["H2"]
    hamiltonian = molecule.qubit_hamiltonian()
    circuit = create("state_prep", "sparse_isometry").run(molecule.exact)
    strings, coefficients = list(hamiltonian.pauli_strings), np.asarray(hamiltonian.coefficients)

    def refused(circuit, hamiltonian, noise=None, **settings) -> str:
        with pytest.raises(ValueError) as error:
            estimate(circuit, hamiltonian, noise, **settings)
        return str(error.value)

    noise = QuantumErrorProfile(name="n", description="d", errors={"cx": {"depolarizing_error": 0.02}})
    assert "not available with a noise model" in refused(circuit, hamiltonian, noise, max_majorana_length=4)
    assert estimate(circuit, hamiltonian, noise, max_weight=4).energy_expectation_value > molecule.exact_energy

    unnamed = QubitOperator(pauli_strings=strings, coefficients=coefficients)
    assert "needs the encoding of the Hamiltonian" in refused(circuit, unnamed, max_majorana_length=4)
    assert estimate(circuit, unnamed).energy_expectation_value == pytest.approx(molecule.exact_energy, abs=1e-9)

    tapered = QubitOperator(
        pauli_strings=strings,
        coefficients=coefficients,
        encoding="jordan-wigner",
        tapering=TaperingSpecification([3], [1]),
    )
    assert "tapered" in refused(circuit, tapered, max_majorana_length=4)

    other = molecule.qubit_hamiltonian("parity")
    assert "the circuit is in the jordan-wigner encoding" in refused(circuit, other)

    complex_coefficients = coefficients.astype(complex)
    complex_coefficients[0] += 0.5j
    not_hermitian = QubitOperator(pauli_strings=strings, coefficients=complex_coefficients, encoding="jordan-wigner")
    assert "not Hermitian" in refused(circuit, not_hermitian)

    # A circuit with a qubit that the Hamiltonian does not have. A gate after a measurement
    # or a reset is compiled onto such a qubit: the last X here acts on qubit 4, and the
    # state of qubit 0 is no longer the one of the program.
    header = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
    wider = Circuit(qasm=header + "qubit[5] q;\nx q[0];\nh q[4];\ncx q[4], q[1];\n")
    measured = Circuit(qasm=header + "qubit[4] q;\nbit[1] c;\nx q[0];\nc[0] = measure q[0];\nx q[0];\n")
    reset = Circuit(qasm=header + "qubit[4] q;\nx q[0];\nreset q[0];\nx q[0];\n")
    for other in [wider, measured, reset]:
        assert pp.circuit_from_qir(str(other.get_qir())).num_qubits == 5
        for settings in [{}, {"max_majorana_length": 8}, {"max_weight": 2}]:
            assert "on the qubits of the Hamiltonian" in refused(other, hamiltonian, **settings)

    # A circuit on fewer qubits leaves the others in the zero state.
    def in_basis_state(ones: list[int]) -> float:
        return sum(
            float(np.real(c)) * (-1) ** sum(text[::-1][q] == "Z" for q in ones)
            for text, c in zip(strings, coefficients, strict=True)
            if set(text) <= {"I", "Z"}
        )

    narrower = Circuit(qasm=header + "qubit[3] q;\nx q[0];\nx q[2];\n")
    assert abs(in_basis_state([0, 2]) - in_basis_state([])) > 1e-3
    for settings in [{}, {"max_majorana_length": 8}]:
        energy = estimate(narrower, hamiltonian, **settings).energy_expectation_value
        assert energy == pytest.approx(in_basis_state([0, 2]), abs=1e-12)

    # Errors on a Toffoli gate: the gate is read as h, t and cz gates with their errors, as
    # the simulators of the QDK read it, and the sparse-state simulator of QDK/Chemistry
    # puts the errors of ccx after it.
    toffoli = Circuit(qasm=header + "qubit[4] q;\nx q[0];\nx q[1];\nccx q[0], q[1], q[2];\n")
    on_toffoli = QuantumErrorProfile(name="n", description="d", errors={"ccx": {"depolarizing_error": 0.3}})
    assert "errors on ccx" in refused(toffoli, hamiltonian, on_toffoli)
    no_rate = QuantumErrorProfile(name="n", description="d", errors={"ccx": {"depolarizing_error": 0.0}})
    assert estimate(toffoli, hamiltonian, no_rate).energy_expectation_value == pytest.approx(
        in_basis_state([0, 1, 2])
    )
    assert estimate(toffoli, hamiltonian).energy_expectation_value == pytest.approx(in_basis_state([0, 1, 2]))
    on_parts = QuantumErrorProfile(name="n", description="d", errors={"h": {"depolarizing_error": 0.02}})
    assert abs(estimate(toffoli, hamiltonian, on_parts).energy_expectation_value - in_basis_state([0, 1, 2])) > 1e-4
    assert estimate(circuit, hamiltonian, on_toffoli).energy_expectation_value == pytest.approx(
        estimate(circuit, hamiltonian).energy_expectation_value
    )

    # A Hamiltonian that is not a list of Pauli strings.
    no_strings = QubitOperator(
        container=SumOfSquaresContainer(
            RotatedPaulis(np.zeros((0, 1)), np.zeros((0, 2)), ("X", "Y")),
            RotatedPaulis(np.zeros((0, 1)), np.zeros((0, 2)), ("Z",)),
            "jordan-wigner",
            "blocked",
            SumOfSquaresMetadata(2, 0, 1, 0, 0, 0.0),
        )
    )
    assert "'sum_of_squares' representation" in refused(circuit, no_strings)

    # A cap above every length or weight is no cap, however large.
    exact = estimate(circuit, hamiltonian).energy_expectation_value
    for setting in ["max_majorana_length", "max_weight"]:
        assert estimate(circuit, hamiltonian, **{setting: 2**40}).energy_expectation_value == exact

    # Errors of a measurement: the estimator has none to put them on.
    silent = QuantumErrorProfile(name="n", description="d", errors={"measure": {"depolarizing_error": 0.0}})
    assert estimate(circuit, hamiltonian, silent).energy_expectation_value == exact
    for error in ["depolarizing_error", "qubit_loss"]:
        measured = QuantumErrorProfile(name="n", description="d", errors={"measure": {error: 0.05}})
        assert "errors of the measurement" in refused(circuit, hamiltonian, measured)

    # Interleaved spins need an even number of qubits.
    odd = QubitOperator(
        pauli_strings=["IIZ"],
        coefficients=np.array([1.0]),
        encoding="jordan-wigner",
        fermion_mode_order="interleaved",
    )
    three = Circuit(qasm='OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nx q[0];\n')
    assert "does not know the order" in refused(three, odd, max_majorana_length=4)
