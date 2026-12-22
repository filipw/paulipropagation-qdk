# Comparison with other Pauli propagation software

| Package | Version | What it is |
| --- | --- | --- |
| paulipropagation-qdk | | the feature set of PauliPropagation.jl for circuits compiled with the QDK, with a Rust engine on all CPU cores |
| [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl) | 0.9.2 | the reference implementation of the method, in Julia |
| [pauli-prop](https://github.com/Qiskit/pauli-prop) | 0.2.1 | the propagation routine under the error mitigation add-ons of Qiskit |
| [cuPauliProp](https://github.com/NVIDIA/cuQuantum/tree/main/python/cuquantum/pauliprop) | cuQuantum 26.11 | building blocks for Pauli propagation on NVIDIA GPUs, without a circuit front end |
| [monoprop](https://github.com/Algorithmiq/monoprop) | 0.10.0 | Pauli and Majorana propagation in C++ with a Python interface, on the cores of one machine or of a cluster |
| [propaq](https://github.com/hkbelagali/propaq) | 0.1.8 | Pauli and Majorana propagation in Rust with a Python interface, for Qiskit and Cirq circuits |

All six share the core of the method: a rotation splits a Pauli string that anticommutes with
its generator into two, equal strings are added up, small terms are dropped.

## Features

| | paulipropagation-qdk | PauliPropagation.jl | pauli-prop (Qiskit) | cuPauliProp (cuQuantum) | monoprop | propaq |
| --- | --- | --- | --- | --- | --- | --- |
| Interface | Python, Rust | Julia | Python | Python, C | Python, C++ | Python |
| Engine | Rust | Julia | Rust | CUDA library, distributed as a binary | C++ | Rust |
| Runs on | CPU, all cores | CPU, all cores; a CUDA extension for rotations | CPU, one thread | NVIDIA GPU | CPU, all cores; several nodes with MPI | CPU, all cores |
| Platforms | macOS, Linux, Windows | wherever Julia runs | macOS, Linux, Windows | Linux with an NVIDIA GPU | Linux, macOS on arm64 | Linux and Windows on x86-64, macOS on arm64 |
| License | Apache-2.0 | Apache-2.0 | Apache-2.0 | BSD-3-Clause for the Python layer | Apache-2.0 | Apache-2.0 |
| Circuits from | QIR (Q#, OpenQASM through the QDK), or built gate by gate | built gate by gate; Yao circuits through an extension | Qiskit `QuantumCircuit` | none: gates are applied one by one | built gate by gate; Qiskit circuits of Pauli rotations | Qiskit and Cirq circuits; rotations built one by one |
| Clifford gates | yes; `cliffords_first` moves them before the rotations | yes | yes, moved to one end of the circuit first | yes | as rotations only | yes, kept in a tableau instead of applied to the terms |
| Pauli rotations | on any qubits | on any qubits | on any qubits | on any qubits | on any qubits; also of a sum of commuting strings | on any qubits; rotations about Majorana strings |
| Gates from matrices | unitaries and transfer matrices on up to 5 qubits | unitaries and transfer matrices | no | no | no | no; gates of your own by their generators |
| Noise | Pauli channels on up to 6 qubits, depolarizing, dephasing, amplitude damping, any channel as a transfer matrix; the Pauli errors of a QDK `NoiseConfig` | depolarizing, dephasing, Pauli noise, amplitude damping, transfer matrices | Pauli-Lindblad channels | Pauli channels on 1 or 2 qubits, amplitude damping | no | depolarizing after every layer; a factor of your own for every term |
| Observables and states | both pictures | both pictures | both pictures | both pictures | both pictures | observables; a state as a matrix product state in a hybrid mode |
| Complex coefficients | yes | yes | no | yes | no | not stated |
| Truncation by coefficient | absolute, and relative to the largest | absolute, and relative to the largest | absolute | absolute | absolute | absolute |
| Truncation by weight | yes, also as a damping of the coefficient | yes, also as a damping of the coefficient | no | yes | yes; strings of Z alone are kept | yes |
| Truncation by Majorana length | yes, also as a damping; Jordan-Wigner or any encoding given by its Majorana operators | no | no | no | propagates Majorana strings themselves | propagates Majorana strings themselves |
| Truncation by path (`max_freq`, `max_sins`) | yes | yes | no | no | `max_sins`, for a stored graph | `max_freq`, for a surrogate |
| Largest number of terms | yes | no | yes | no | no | no; a number of terms below which nothing is dropped |
| A rule of your own | yes | yes | no | no | no | yes, as a compiled plugin |
| Gradients for all angles in one pass | yes | yes | no | yes | yes | not stated |
| Surrogate for many angles | yes | yes | no | no | yes, a stored graph | yes |
| Resampling and Monte Carlo paths | yes | yes | no | no | no | not stated |
| Estimate of the truncation error | yes | yes | sum of the dropped coefficients | no | no | sum of the dropped coefficients |
| Merging by symmetry | translations on rings and tori, or any function | translations on rings and tori, or any function | no | no | no | not stated |
| Imaginary-time evolution | no | yes | no | no | no | not stated |
| Operator conjugated by an operator | no | no | yes, with a largest number of terms | no | no | not stated |
| Same result on any number of threads | bit for bit | not stated | one thread | not stated | to rounding | not stated |

- "Not stated": the documentation of the package does not say.
- The entries of cuPauliProp are from its Python interface, `cuquantum.pauliprop.experimental`.
- The entries of monoprop are from its documentation and its Python interface. "To rounding":
  its expectation values on 1 and on 8 threads differ in the last digits.
- The entries of propaq are from its documentation and its paper, arXiv:2609.07730.

## Specific to each

| Package | |
| --- | --- |
| paulipropagation-qdk | circuits from Q# and OpenQASM through QIR; a QDK `NoiseConfig` as Pauli channels on the gates that the QDK simulators apply them to; bit-for-bit results on any number of threads; registers of up to 512 qubits; an expectation estimator for QDK/Chemistry |
| PauliPropagation.jl | the widest range of methods, and where new ones appear first: imaginary-time evolution, visualization of Pauli sums, counting of terms during a propagation, an interface to Yao, registers of any size |
| pauli-prop | `propagate_through_operator`, which conjugates one Pauli-sum operator by another and generates only the largest contributions; the Pauli-Lindblad noise model that the Qiskit workflows learn from hardware; lightcone shading, propagated noise absorption and operator backpropagation are built on it |
| cuPauliProp | GPUs, and runs distributed over several processes; it offers the operations (apply a gate, truncate, sort, trace, differentiate backwards) and leaves the simulator to its user |
| monoprop | Majorana propagation for fermionic circuits; a sum partitioned over cores and, with MPI, over nodes; a stored graph of the propagation that gives expectation values and gradients at other angles |
| propaq | Majorana propagation for fermionic circuits, with circuits and operators from ffsim and OpenFermion; extrapolation to zero cutoff and to zero noise; surrogates that are stored; noise and truncation rules as compiled plugins |

## Agreement

| With | Compared | Where |
| --- | --- | --- |
| PauliPropagation.jl | every term under every truncation, with noise, as states; gradients without a coefficient threshold, surrogates, merged symmetries, error estimates; random cases | [verification.md](verification.md) |
| pauli-prop | every term on random circuits of Clifford gates and rotations without truncation, in both pictures | `tests/test_against_qiskit_pauli_prop.py` |
| cuPauliProp | every term on the three benchmark circuits of up to a million terms, truncated by coefficient and by weight: no term in only one result, every coefficient equal to the last bit; on the two noisy circuits of 3.7e7 and 1.3e8 terms the number of terms, and the expectation value and the norm to 5e-14 | `benchmarks/cupauliprop.py` |
| monoprop | every term on the transverse-field Ising chain truncated by weight alone: the same 19,327 strings, coefficients equal to 5e-13 | `benchmarks/monoprop_bench.py` |

When comparing numbers with pauli-prop:

- At the same threshold, truncated results differ slightly, because the two apply it at
  different points of a gate. They approach each other as the threshold is lowered.
- Its largest number of terms counts terms before equal strings are added up, so it has to be
  set well above the size of the result if it is not meant to act.
- An operator that it returns can list a Pauli string more than once, so its numbers of terms
  below are not like for like.

## Timings

Only where the same propagation can be run and the results agree. Best of three runs. The
measured numbers are in [`benchmarks/results`](../benchmarks/results).

| Machine | Processor | GPU |
| --- | --- | --- |
| Mac mini | Apple M4 Pro, eight performance cores | |
| Azure `Standard_NC40ads_H100_v5` | AMD EPYC 9V84, 40 cores | NVIDIA H100 NVL, 94 GB |

On x86-64 the package is built for x86-64-v2.

### PauliPropagation.jl

Truncation by coefficient, in the first two cases also by weight; both packages give the same number of terms and the
same expectation value. Julia in its fastest configuration for the number of threads.

```bash
julia -t 8 --project=tools/julia tools/julia/benchmark.jl
python benchmarks/run.py --threads 1,8
```

Apple M4 Pro:

| Case | Terms | paulipropagation-qdk, 1 thread | Julia, 1 thread | paulipropagation-qdk, 8 threads | Julia, 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transverse-field Ising chain, 32 qubits, 32 layers | 1,671 | 1.4 ms | 1.6 ms | 1.4 ms | 1.9 ms |
| Kicked Ising on the 127-qubit heavy-hex lattice, 20 layers | 6,149 | 49 ms | 57 ms | 19 ms | 20 ms |
| Tilted-field Ising on 6 x 6 qubits, 14 layers | 1,036,142 | 0.65 s | 0.65 s | 0.11 s | 0.12 s |
| The same lattice with depolarizing noise, 12 layers | 36,935,368 | 17.4 s | 17.6 s | 3.8 s | 3.6 s |

AMD EPYC 9V84, where the last case is the one before it with a lower threshold:

| Case | Terms | paulipropagation-qdk, 1 thread | Julia, 1 thread | paulipropagation-qdk, 40 threads | Julia, 40 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transverse-field Ising chain, 32 qubits, 32 layers | 1,671 | 2.8 ms | 2.7 ms | 2.8 ms | 3.0 ms |
| Kicked Ising on the 127-qubit heavy-hex lattice, 20 layers | 6,149 | 79 ms | 73 ms | 61 ms | 74 ms |
| Tilted-field Ising on 6 x 6 qubits, 14 layers | 1,036,142 | 1.27 s | 1.07 s | 0.21 s | 0.17 s |
| The same lattice with depolarizing noise, 12 layers | 36,935,368 | 34.7 s | 29.1 s | 4.0 s | 3.5 s |
| The same, with a lower threshold | 131,664,350 | 116 s | 97.4 s | 13.7 s | 12.5 s |

- On the M4 Pro the two packages are level.
- On the EPYC processor PauliPropagation.jl is 1.04 to 1.2 times faster on one thread. On 40
  threads paulipropagation-qdk is 1.1 to 1.2 times faster in the two small cases, and
  PauliPropagation.jl 1.1 to 1.3 times faster from a million terms.

### pauli-prop

Transverse-field Ising chain of 100 qubits, 20 steps, observable Z on one qubit, truncated by
the size of the coefficients. Only the propagation is timed.

```bash
python benchmarks/qiskit_pauli_prop.py
```

| Threshold | Terms, pauli-prop | Terms, paulipropagation-qdk | pauli-prop | paulipropagation-qdk, 1 thread | paulipropagation-qdk, 8 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-4 | 44,037 | 39,398 | 0.26 s | 0.023 s | 0.009 s |
| 1e-5 | 138,626 | 128,403 | 0.75 s | 0.069 s | 0.018 s |
| 1e-6 | 353,187 | 333,977 | 1.81 s | 0.174 s | 0.036 s |

- Expectation values agree to 6e-4 at the first threshold and to 3e-6 at the last.
- One circuit on one machine. pauli-prop is written for a different use, in which the largest
  number of terms bounds the work, not a threshold.

### cuPauliProp

On the Azure machine: cuPauliProp on the GPU next to the two CPU packages on 40 cores, with the
truncation of the case after every gate. cuPauliProp writes to two buffers that are allocated
once; with buffers allocated for every gate it takes 2 to 30% longer.
[`benchmarks/azureml`](../benchmarks/azureml) has the job that runs all three.

```bash
python benchmarks/cupauliprop.py
```

| Case | Terms | paulipropagation-qdk, 40 threads | Julia, 40 threads | cuPauliProp |
| --- | ---: | ---: | ---: | ---: |
| Transverse-field Ising chain, 32 qubits, 32 layers | 1,671 | 2.8 ms | 3.0 ms | 0.34 s |
| Kicked Ising on the 127-qubit heavy-hex lattice, 20 layers | 6,149 | 61 ms | 74 ms | 0.95 s |
| Tilted-field Ising on 6 x 6 qubits, 14 layers | 1,036,142 | 0.21 s | 0.17 s | 0.50 s |
| The same lattice with depolarizing noise, 12 layers | 36,935,368 | 4.0 s | 3.5 s | 1.6 s |
| The same, with a lower threshold | 131,664,350 | 13.7 s | 12.5 s | 4.6 s |

- Up to a million terms the GPU is slower: a gate costs it at least 0.17 ms, however small the
  sum.
- At 3.7e7 terms it is 2.4 times faster than paulipropagation-qdk on 40 cores, at 1.3e8 terms
  3.0 times.
- One GPU and one machine.

### monoprop

On the M4 Pro: the benchmark cases without noise under their truncation, and the Pauli
benchmark of the monoprop repository, 28 Trotter steps of the tilted-field Ising model on
12 x 12 qubits with a coefficient threshold of 1e-6, one step at a time. Only the propagation
is timed.

```bash
python benchmarks/monoprop_bench.py
python benchmarks/monoprop_bench.py --lattice
```

| Case | Terms, monoprop | Terms, paulipropagation-qdk | monoprop, 1 thread | paulipropagation-qdk, 1 thread | monoprop, 8 threads | paulipropagation-qdk, 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transverse-field Ising chain, 32 qubits, 32 layers | 1,656 | 1,671 | 4.2 ms | 1.5 ms | 21 ms | 1.5 ms |
| Kicked Ising on the 127-qubit heavy-hex lattice, 20 layers | 68,160 | 6,149 | 101 ms | 49 ms | 74 ms | 19 ms |
| Tilted-field Ising on 6 x 6 qubits, 14 layers | 1,035,180 | 1,036,142 | 0.73 s | 0.67 s | 0.22 s | 0.11 s |
| Tilted-field Ising on 12 x 12 qubits, 28 steps | 33,309,328 | 31,164,633 | 56.5 s | 99.3 s | 17.9 s | 37.9 s |

- The numbers of terms are not like for like: the two apply a coefficient threshold at
  different points of a gate, and monoprop also counts strings whose coefficient has become
  zero. The expectation values agree to 1.5e-3, 2.3e-4, 7e-5 and 3.8e-4.
- On the three cases of up to 127 qubits paulipropagation-qdk is 1.1 to 2.8 times faster on
  one thread and 2 to 14 times on 8 threads.
- On 144 qubits monoprop is 1.8 times faster on one thread and 2.1 times on 8 threads, in
  5.6 GB of memory where paulipropagation-qdk takes 15.6 GB (6.7 and 11.7 GB on one thread). paulipropagation-qdk stores a
  Pauli string in full, two bits for every qubit of the register, in 1, 2, 4 or 8 words for X
  and as many for Z: four from 129 qubits.
- One machine.
