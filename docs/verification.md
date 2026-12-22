# Verification

Every rule is checked against references that share no code with the engine, and the engine
as a whole against a second implementation of the same rules.

```mermaid
---
config:
  layout: elk
---
flowchart LR
    E[Engine]
    E --- M["Matrices: dense, numpy, light cones"]
    E --- S["Simulators: QDK, Stim"]
    E --- P["Other packages: PauliPropagation.jl, pauli-prop"]
    E --- R["Second engine on a hash map"]
    E --- A["Exact results: free fermions, published values"]
```

## References

| Reference | Checks | Tests |
| --- | --- | --- |
| Dense matrices | every Clifford gate and all 63 rotations on 3 qubits on all 64 strings against `U† P U`; noise and transfer maps against Kraus operators; states against `U rho U†`; complex coefficients; overlaps; every truncation against a term-by-term propagation | `crates/core/tests` |
| QDK simulators | random Q# circuits, as observables and states, and random OpenQASM 2 and 3 programs, as observables, through QIR against the QDK state vector of the same source; with a `NoiseConfig`, against a million shots of the noisy simulators | `tests/test_*qdk*.py`, `test_truncation_options.py` |
| numpy | random unitaries and channels from Kraus operators against a state vector and a density matrix | `test_matrix_gates_against_numpy.py` |
| PauliPropagation.jl | truncated sums term by term on circuits it built: every truncation, noise, complex coefficients, states, matrix gates, its README example, 100 qubits | `test_against_julia.py` |
| Tests of PauliPropagation.jl | the cases of its test files, with its Clifford tables and circuit builders as data | `test_conformance_*.py` |
| Second engine | `pauliprop::reference` on a hash map: every term and every bit of every coefficient, under every truncation, in both pictures, on registers of several words, on any number of threads | `engines_agree.rs`, `test_threads.py` |
| `max_terms` | bit for bit against one gate at a time on the hash map with all terms sorted by size | `capped.rs`, `test_max_terms.py` |
| Free fermions | RXX and RZ circuits on 100 qubits against the exact evolution of Majorana pairs | `test_free_fermions.py` |
| Majorana lengths | every product of the Majorana operators on 1 to 5 qubits, multiplied out, in the Jordan-Wigner, parity and Bravyi-Kitaev encodings and in encodings drawn at random; registers of 64 to 512 qubits | `majorana.rs`, `test_majorana.py` |
| Truncation by Majorana length | against a term-by-term propagation, the second engine, the same rule written in Python and a propagation on labels in Python; hopping on 6 x 6 qubits against the exact evolution of Majorana pairs, where length 2 drops nothing | `truncation_reference.rs`, `engines_agree.rs`, `test_majorana.py` |
| `cliffords_first` | the matrix of the rewritten circuit against the matrix of the circuit, up to a phase, on random circuits; propagation of both on 20 to 512 qubits; Q# circuits against the QDK state vector | `rewrite.rs`, `test_cliffords_first.py` |
| QDK/Chemistry | energies of H2, HeH+ and H4 against the wavefunctions that the circuits prepare; the terms of each Hamiltonian short in the Majorana operators of its encoding and in no other; every term against the estimator that samples; Trotter circuits in three encodings against a state vector; every cap against a propagation on labels in Python, with the modes blocked and interleaved in both readings; noise against the noisy full-state simulator of the QDK; runs where QDK/Chemistry is installed | `test_qdk_chemistry.py` |
| `process_infidelity` | without truncation, the bounds computed from dense matrices, on random circuits of all gates and on Q# programs with matrices from the QDK simulator; with truncation, bounds that hold those, also where rounding hides what was dropped (tiny angles, angles next to Clifford gates, 100,000 turns that add up); 130 qubits against a product over the qubits | `test_process_infidelity.py` |
| Arithmetic, symmetries, gradients, surrogates | products against matrix products; merged translations by hand; gradients against the parameter-shift rule, truncated ones also at quarter turns and where coefficients cancel; surrogates against the propagation, bit for bit; all four against PauliPropagation.jl | `algebra.rs`, `gradient.rs`, `surrogate.rs`, `test_algebra.py`, `test_gradient.py`, `test_surrogate.py`, `test_features_against_julia.py` |
| Random methods | with a seed, against the same methods written in Python on the same numbers; without, averages within six standard errors; error estimates against an enumeration of all paths and against PauliPropagation.jl | `montecarlo.rs`, `test_montecarlo.py` |
| Random numbers | xoshiro256** seeded through splitmix64: for five seeds, the first six numbers and the 1001st of the reference C code by Blackman and Vigna | `montecarlo.rs` |
| pauli-prop | random circuits of Clifford gates and rotations without truncation, in both pictures; runs where pauli-prop is installed | `test_against_qiskit_pauli_prop.py` |
| Stim | Clifford circuits on 1 to 512 qubits: string and sign in both pictures, expectation values in stabilizer states; the 127-qubit kicked Ising circuit at its Clifford point | `test_against_stim.py` |
| Light cones | 300 qubits, shallow circuits of all gates, observables at the register ends and at the 64-bit word boundaries against a state vector of the light cone; complex sums on 100, 200 and 300 qubits | `test_light_cones.py` |
| Published results | see [below](#published-results) | `test_published_results.py` |

## Published results

| Source | Checked |
| --- | --- |
| Kim et al., Nature 618, 500 (2023); arXiv:2308.09109 | 127-qubit kicked Ising circuit: the three observables have size 1 at the Clifford point, on one path with 15, 25 and 34 sines; magnetization at the exact points |
| arXiv:2306.05400 | `H Rz(θ)^d H` gives `cos(dθ)`, all of it at the frequency `d` |
| arXiv:2409.01706 | error of weight truncation on scrambled circuits: the bound `(2/3)^(k+1)` and the error identity |
| arXiv:2411.19896 | mean squared sine of a rotation with a small angle; bound on the error of dropping paths with many sines |
| arXiv:2501.13101 | amplitude damping on two qubits; depolarizing noise damps by `(1-p)^weight` |
| arXiv:2512.12094 | number of Pauli strings left after merging translations on rings and tori |

## Random circuits against PauliPropagation.jl

`tools/compare_random_cases.py` makes cases from seeds, propagates each with both packages
and compares.

| Part of a case | Drawn from |
| --- | --- |
| Register | 1 to 130 qubits (in PauliPropagation.jl, 1 byte to five 64-bit words per string) |
| Circuit | up to 80 gates: all Clifford gates of PauliPropagation.jl; rotations on 1 to 4 qubits with random, small and special angles; frozen rotations; T gates; depolarizing and Pauli noise on one qubit; amplitude damping; unitaries on 1 to 3 qubits and transfer matrices on 1 or 2 |
| Sum | 1 to 4 strings, real or complex, as an observable or a state |
| Truncation | any combination of `max_weight`, `min_abs_coeff`, `min_rel_coeff`, `max_freq`, `max_sins`, `weight_damping`, or none |

| Compared | In |
| --- | --- |
| Every coefficient of the propagated sum | all cases |
| Overlaps with the zero, plus, a computational basis and the maximally mixed state | all cases |
| The sum with translations on a ring or torus merged | one case in five |
| The gradient with respect to every angle, with `min_abs_coeff=0` | circuits of Clifford gates and rotations |

Tolerance: 1e-11 times the largest coefficient of the reference, or 1e-11 if that is below 1,
fixed before the runs. An overlap or a derivative may differ by that for every term of the
reference, a merged coefficient for every qubit.

| Seeds | Cases | Coefficients | Derivatives | Merged sums | Largest sum | Differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 to 99,999 | 100,000 | 5,205,822 | 115,978 | 18,610 | 3,498 terms | 0 |
| 100,000 to 1,099,999 | 1,000,000 | 51,724,210 | 1,177,255 | 185,514 | 6,733 terms | 0 |
| 1,100,000 to 11,099,999 | 10,000,000 | 517,910,327 | not compared | 1,849,380 | 12,025 terms | 0 |
| 2,000,000 to 2,003,999, `--growth 18` | 4,000 | 428,262 | 5,288 | 710 | 7,056 terms | 0 |

Apple M4 Pro, PauliPropagation.jl 0.9.2, Julia 1.13.3. The ten million cases took 99 minutes
with 8 processes:

| Of the ten million cases | |
| --- | ---: |
| Observables / states | 7,000,949 / 2,999,051 |
| Complex coefficients | 2,001,724 |
| More than 32 qubits | 1,499,099 |
| Gates | 297,562,828 |
| `max_weight` set | 3,500,623 |
| `min_abs_coeff` positive | 6,000,307 |
| Each other truncation | about 1,500,000 |

| Largest difference, all runs | Relative to the largest coefficient |
| --- | ---: |
| Overlap | 3.6e-15 |
| Coefficient | 2.4e-15 |
| Derivative | 2.9e-15 |
| Merged coefficient | 2.6e-15 |

What it shows:

- Agreement on the rules, signs and truncations of the gates that the cases draw, and on their
  order.
- N clean cases bound the share of such cases that differ below 3/N at 95 % confidence:
  below 3e-7 for the 11.1 million.

What it does not show:

- Gates that PauliPropagation.jl does not have as Clifford gates (CY, the adjoints of S and SX)
  and Pauli channels on more than one qubit. T gates, amplitude damping and matrix gates are
  drawn for observables only.
- A convention that both packages have wrong. The references that share nothing with either
  cover that.
- Large sums: the cases are small.
- Resampling, sampled paths, surrogates, `max_terms` and the QIR reader, which are not part of
  a case.

Notes for repeating it:

- `:SY` and `:ZZpihalf` of PauliPropagation.jl are built as products of Clifford gates, not as
  rotations by a quarter turn. A rotation leaves terms of the size of rounding, which a
  truncated gradient can depend on.
- The factor of `:ZZpihalf` that changes the weight of a string is put where it acts first.
  Otherwise a starting term above `max_weight` is dropped in the middle of the gate.
- Gradients are taken without a threshold for the coefficients. Below one, `rewindgradient`
  also drops the strings whose coefficient is small and whose derivative is not, which this
  package follows. Derivatives under a threshold are checked against the parameter-shift rule.
- Gradients use `rewindgradient` on a `PauliSum`. On a `VectorPauliSum`, PauliPropagation.jl
  keeps starting terms that a truncation would drop for as long as gates leave them unchanged;
  on a `PauliSum` it drops them after the first gate, as this package does.

## Rounding

| Circuit | Reference | Largest error of a coefficient |
| --- | --- | ---: |
| 12,000 gates on 5 qubits, 5,998 rotations, no truncation | PauliPropagation.jl with 256-bit coefficients and angles | 6.1e-16 |

`test_rounding_stays_small_through_a_deep_circuit` allows 1e-14.

## Coverage

Lines of the two crates that the two test suites run, measured with `cargo llvm-cov` on
instrumented release builds: 126 Rust tests and 545 Python tests. The estimator for
QDK/Chemistry is Python, and its tests are not among them.

| Crate | Lines | Run | Functions | Run |
| --- | ---: | ---: | ---: | ---: |
| `crates/core` (engine) | 3,518 | 99.1 % | 459 | 98.9 % |
| `crates/py` (Python interface) | 1,067 | 97.8 % | 183 | 96.7 % |
| Both | 4,585 | 98.8 % | 642 | 98.3 % |

The lines of the engine that no test runs, as `--show-missing-lines` lists them:

| Lines | What |
| ---: | --- |
| 6 | `Clone` and `Default` of two types |
| 3 | `unreachable!` arms |
| 4 | branches of resampling that its arithmetic rules out |
| 3 | a panic in another thread: the flag it sets and the locks it leaves |
| 2 | a round without work for the threads |
| 2 | arms of `cliffords_first` that its callers rule out |
| 1 | a merge of an odd number of ranges |
| 1 | a surrogate with more than 2^32 nodes |
| 1 | a debug assertion, which a release build leaves out |

```bash
eval "$(cargo llvm-cov show-env --sh)"
cargo llvm-cov clean --workspace
cargo test --release -p pauliprop
maturin develop --release
pytest
cargo llvm-cov report --release
```

## Running the checks

```bash
cargo test
pytest
python tools/compare_random_cases.py --first 0 --count 100000 --jobs 8
```

The last needs Julia and a clone of PauliPropagation.jl next to this repository. So does
regenerating `tests/reference`:

```bash
julia --project=tools/julia -e 'using Pkg; Pkg.instantiate()'
julia --project=tools/julia tools/julia/generate_reference.jl
julia --project=tools/julia tools/julia/generate_features.jl
```

Both test suites cap their own memory (`crates/core/tests/common/memory.rs`,
`tests/conftest.py`).
