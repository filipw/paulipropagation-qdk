# Fermionic circuits and QDK/Chemistry

Two truncation rules go by the Majorana length of a term instead of its weight, for circuits
of fermionic gates. With QDK/Chemistry installed, an expectation estimator brings them to its
circuits and Hamiltonians.

| Part | Needs |
| --- | --- |
| [Fermionic circuits](#fermionic-circuits) | the package |
| [QDK/Chemistry](#qdkchemistry) | `pip install "paulipropagation-qdk[chemistry]"` |

[The chemistry notebook](../samples/pauli_propagation_chemistry.ipynb) runs both, up to a
hydrogen chain on 40 qubits. [verification.md](verification.md) lists what they are checked
against.

## Fermionic circuits

### Majorana length

A Pauli string is, up to a phase, a product of some of the 2n Majorana operators of an
encoding. The number of operators in the product is its Majorana length. A hopping term
between two distant orbitals has length 2, and in the Jordan-Wigner encoding a weight that
grows with the distance, so a cap on the weight drops it and a cap on the length keeps it.

| Pauli string, Jordan-Wigner | Weight | Length | |
| --- | ---: | ---: | --- |
| `ZIIIIIII` | 1 | 2 | occupation of orbital 0 |
| `XXIIIIII` | 2 | 2 | hopping between orbitals 0 and 1 |
| `XZZZZZZX` | 8 | 2 | hopping between orbitals 0 and 7 |
| `ZIIIIIIZ` | 2 | 4 | interaction of orbitals 0 and 7 |
| `XZZYIXZY` | 7 | 4 | a term of two electrons |

### Options

```python
circuit = circuit.cliffords_first()
energy = pp.expectation(circuit, hamiltonian, max_majorana_length=6)
pp.majorana_length("XZZZX")                 # 2
```

| | |
| --- | --- |
| `max_majorana_length` | drops a term that is a product of more Majorana operators than this |
| `majorana_damping=(gamma, threshold)` | drops a term when `abs(coeff) * 10**(-gamma * length) < threshold` |
| `majoranas=[...]` | another encoding or order of the modes: its 2n Majorana operators as labels, two for every mode |
| `pp.majorana_length(paulis, majoranas=None)` | the length of one Pauli string |
| `circuit.cliffords_first()` | the same circuit with every Clifford gate before every rotation |

- Without `majoranas`, mode `j` is on qubit `j` in the Jordan-Wigner encoding: its two
  operators are X and Y on qubit `j` with Z on the qubits below it.
- The operators of `majoranas` each have to anticommute with all the others.
- The two rules are options of `propagate` and `expectation`.

### Compiled circuits

- A compiled rotation about a Pauli string is one RZ between two ladders of CX gates. A
  Clifford gate changes the length of a string, so between the ladders the lengths are not
  those of the fermionic operators. `cliffords_first()` makes one rotation about the Pauli
  string of each, as the Clifford gates after it leave that string: in the frame of the
  observable.
- The two rules take a circuit with every Clifford gate before every other gate, and refuse
  any other. They are not asked after a Clifford gate. A gate given as a matrix counts as
  another gate, whatever its matrix.
- The result of `cliffords_first()` has rotations of its own: an angle can have the other
  sign, and a rotation that became Clifford gates is no rotation of it. Take gradients,
  surrogates and `with_angles` on the circuit as it is given.
- `cliffords_first()` takes Clifford gates and rotations. It makes Clifford gates of the
  rotations on one qubit by a multiple of pi/2, so give a circuit its angles before it.

### Encodings

- The length belongs to the fermionic operator: one fermionic circuit gives one result under
  a cap in every encoding. A cap on the weight gives another in each.
- A different order of the modes is a different encoding, with its own operators.

### How well the rules truncate

One Trotter step of time 0.2 of a chain of eight hydrogen atoms, 1.8 bohr apart, from the
Hartree-Fock state on 16 qubits. The step changes the energy by 3.9e-3 hartree. The errors
are against a state vector, with no other truncation:

| Cap | Terms by length | Error, hartree | Terms by weight | Error, hartree |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 9,193 | 1.0e-2 | 17,656 | 2.3e-2 |
| 6 | 235,321 | 7.1e-4 | 882,599 | 1.1e-2 |
| 8 | 2,866,257 | 4.8e-5 | 14,569,736 | 5.6e-3 |

- The caps of 6 and 8 on the length resolve the change of the energy; no cap on the weight
  here does.
- This is one step of one molecule. A truncated result has no error bound: check convergence
  on your own circuit by raising the cap.
- The rules suit circuits of fermionic gates, such as Trotter steps and excitations. A circuit
  that prepares a state as an isometry is not one of them, and neither rule truncates it well.

## QDK/Chemistry

With [QDK/Chemistry](https://github.com/microsoft/qdk-chemistry) installed, the package adds
an expectation estimator. It is created by name, with no import of this package:

```python
from qdk_chemistry.algorithms import create

estimator = create("expectation_estimator", "pauli_propagation", max_majorana_length=8)
result, _ = estimator.run(circuit, qubit_hamiltonian, total_shots=0)
print(result.energy_expectation_value)
```

| Setting | Default | |
| --- | --- | --- |
| `max_majorana_length` | `-1` | in the encoding of the Hamiltonian (`jordan-wigner`, `bravyi-kitaev`, `bravyi-kitaev-tree` or `parity`) and its order of the modes (blocked or interleaved, see [below](#interleaved-modes)) |
| `max_weight` | `-1` | |
| `min_abs_coeff` | `1e-10` | |
| `max_terms` | `-1` | |
| `term_expectations` | `False` | propagate every term by itself, with the coefficient one, and return its expectation value |

- A negative cap is no cap.
- The energy is that of the qubit Hamiltonian, without the core energy, as the other
  estimators return it. Without a cap the only truncation is `min_abs_coeff`, which drops
  the terms below it after every gate; at 0 the energy is exact.
- Nothing is sampled: `total_shots` is not used and the variance is zero. The variance says
  nothing about the error of a truncation.
- Without noise the Clifford gates of the circuit are moved before its rotations first.
- A circuit on fewer qubits than the Hamiltonian leaves the others in the zero state.

### Noise

- The depolarizing errors of a noise model are propagated as channels after the gates.
- The energy is that of the state the noisy gates leave. Nothing is measured, so errors of
  the measurement are refused, and so is qubit loss.
- A Toffoli gate is read as h, t and cz gates with the errors of these, as the simulators
  of the QDK read it. The sparse-state simulator of QDK/Chemistry puts the errors of `ccx`
  after the gate instead, so a noise model with errors on `ccx` is refused for a circuit
  with a Toffoli gate.

### Interleaved modes

A Hamiltonian with interleaved modes can be one of two things, with different Majorana
operators:

| Reading | Operators |
| --- | --- |
| the encoding was applied to interleaved modes | those of the encoding on the qubits as they are |
| the qubits of a blocked Hamiltonian were moved, as `QubitOperator.to_interleaved` does | those of the encoding, moved with the qubits |

The estimator takes the reading in which every term of the Hamiltonian is a product of at
most four Majorana operators. Where both readings have that, as for a Hubbard chain with
hopping between neighbours, a cap is refused.

### What is refused

| Always | Why |
| --- | --- |
| a circuit with more qubits than the Hamiltonian | nothing says which qubits are those of the Hamiltonian; the QDK compiles a gate after a measurement or reset onto such a qubit |
| a Hamiltonian that is not a list of Pauli strings, or with complex coefficients | there is nothing to propagate, or no energy |
| a circuit and a Hamiltonian that name different encodings | the circuit prepares another state |

| With `max_majorana_length` | Why |
| --- | --- |
| a noise model | the Clifford gates stay between the channels, and the rule needs them first |
| a tapered Hamiltonian | tapering removes qubits, and the rest are not the modes of an encoding |
| an encoding or order of the modes other than those of the table | its Majorana operators are not known |
| interleaved modes that read both ways | the two readings count different operators |
| a term of the Hamiltonian that is longer than the cap | the cap is too small, or the Hamiltonian is not in the encoding it names |

A reset at the end of a program does not reach the estimator: the QDK leaves it out of the
compiled circuit.
