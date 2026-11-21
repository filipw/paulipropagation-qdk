"""Times this package and monoprop on the same propagations.

    pip install monoprop
    python benchmarks/monoprop_bench.py [--lattice] [--threads 1,8]

Without arguments, the benchmark cases that have no noise are propagated with both packages
under the truncation of the case, on 1 and on 8 threads. Only the propagation is timed, and
the best of three runs is kept. One more propagation, truncated by weight alone, is compared
term by term.

With ``--lattice`` both run the Pauli benchmark of the monoprop repository
(``packages/bench-third-party/pauli_prop``): 28 Trotter steps of the tilted-field Ising model
on 12 x 12 qubits, one step at a time, with the observable ZZ on qubits 20 and 21 and a
coefficient threshold of 1e-6. The time of all steps and of the last one are kept, from the
fastest of three runs, each in a process of its own after a pause of two minutes, the two
packages in turn: a machine that has just worked on all its cores is slower for a while. It
needs 16 GB and 35 minutes.

The two packages apply a coefficient threshold at different points, so that their truncated
results differ slightly; the numbers of terms and the expectation values of both are printed
and written to ``benchmarks/results/monoprop.json`` with the timings.

monoprop reads its number of threads from the environment when it is imported, so every
number of threads runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).parent
REPETITIONS = 3
THREADS = (1, 8)

# The lattice benchmark, as in the settings of the monoprop repository.
NX = NY = 12
STEPS = 28
ANGLE_ZZ, ANGLE_Z, ANGLE_X = 0.075, 0.05, 0.05
THRESHOLD = 1e-6
OBSERVABLE = (20, 21)
# Seconds of rest before every run of the lattice benchmark.
PAUSE = 120

# The propagation that is compared term by term: a case and a weight, without a threshold.
AGREEMENT = ("readme_tfi_32", 4)


def cases_without_noise() -> dict[str, dict]:
    cases = {}
    for path in sorted((ROOT / "cases").glob("*.json")):
        case = json.loads(path.read_text())
        if all(gate["gate"] == "rotation" for gate in case["circuit"]):
            cases[path.stem] = case
    return cases


def lattice_rotations() -> list[tuple[str, list[int], float]]:
    """One Trotter step: RZZ on every bond, then RZ and RX on every qubit."""
    rotations = []
    for row in range(NY):
        for col in range(NX):
            qubit = row * NX + col
            if col + 1 < NX:
                rotations.append(("ZZ", [qubit, qubit + 1], ANGLE_ZZ))
            if row + 1 < NY:
                rotations.append(("ZZ", [qubit, qubit + NX], ANGLE_ZZ))
    rotations += [("Z", [qubit], ANGLE_Z) for qubit in range(NX * NY)]
    rotations += [("X", [qubit], ANGLE_X) for qubit in range(NX * NY)]
    return rotations


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


class Ours:
    def __init__(self, threads: int) -> None:
        import paulipropagation_qdk as pp

        self.pp, self.threads = pp, threads

    def circuit(self, num_qubits: int, rotations) -> object:
        circuit = self.pp.Circuit(num_qubits)
        for paulis, qubits, theta in rotations:
            circuit.rotation(paulis, qubits, theta)
        return circuit

    def observable(self, num_qubits: int, terms) -> object:
        observable = self.pp.PauliSum(num_qubits)
        for paulis, qubits, coeff in terms:
            observable.add(paulis, qubits, coeff)
        return observable

    def case(self, case: dict) -> dict:
        circuit = self.circuit(case["num_qubits"], rotations_of(case))
        observable = self.observable(case["num_qubits"], observable_of(case))
        best = float("inf")
        for _ in range(REPETITIONS):
            start = time.perf_counter()
            result = self.pp.propagate(
                circuit,
                observable,
                threads=self.threads,
                max_weight=case["max_weight"],
                min_abs_coeff=case["min_abs_coeff"],
            )
            best = min(best, time.perf_counter() - start)
        return {"seconds": best, "terms": len(result), "expectation": result.overlap_with_zero()}

    def terms(self, case: dict) -> dict[str, float]:
        circuit = self.circuit(case["num_qubits"], rotations_of(case))
        observable = self.observable(case["num_qubits"], observable_of(case))
        result = self.pp.propagate(
            circuit, observable, max_weight=case["max_weight"], min_abs_coeff=0.0
        )
        return dict(result.terms())

    def lattice(self) -> dict:
        step = self.circuit(NX * NY, lattice_rotations())
        current = self.observable(NX * NY, [("ZZ", list(OBSERVABLE), 1.0)])
        seconds = []
        for _ in range(STEPS):
            start = time.perf_counter()
            current = self.pp.propagate(
                step, current, threads=self.threads, min_abs_coeff=THRESHOLD
            )
            seconds.append(time.perf_counter() - start)
        return {
            "seconds": sum(seconds),
            "seconds_of_the_last_step": seconds[-1],
            "terms": len(current),
            "expectation": current.overlap_with_zero(),
        }


class Monoprop:
    """A rotation exp(-i theta/2 P) of this package is exp(+i (-theta/2) P) in monoprop."""

    def __init__(self, threads: int) -> None:
        os.environ["monoprop_NUM_THREADS"] = str(threads)
        import monoprop

        self.mp = monoprop

    def circuit(self, num_qubits: int, rotations) -> object:
        mp = self.mp
        gates = [
            mp.ExpGate(mp.PauliOperator({mp.Pauli(paulis, qubits): 1.0}, num_qubits))
            for paulis, qubits, _ in rotations
        ]
        return mp.Circuit(gates, num_qubits, [-0.5 * theta for _, _, theta in rotations])

    def propagator(self, num_qubits: int, terms, max_weight, threshold) -> object:
        mp = self.mp
        observable = mp.PauliOperator(
            {mp.Pauli(paulis, qubits): coeff for paulis, qubits, coeff in terms}, num_qubits
        )
        cutoff = num_qubits if max_weight is None else max_weight
        return mp.PauliPropagator(observable, [], cutoff=cutoff, lower_atol=threshold or None)

    def case(self, case: dict) -> dict:
        num_qubits = case["num_qubits"]
        circuit = self.circuit(num_qubits, rotations_of(case))
        best = float("inf")
        for _ in range(REPETITIONS):
            propagator = self.propagator(
                num_qubits, observable_of(case), case["max_weight"], case["min_abs_coeff"]
            )
            start = time.perf_counter()
            propagator.propagate(circuit)
            best = min(best, time.perf_counter() - start)
        return {
            "seconds": best,
            "terms": propagator.size(),
            "expectation": propagator.expectation_value(),
        }

    def terms(self, case: dict) -> dict[str, float]:
        num_qubits = case["num_qubits"]
        propagator = self.propagator(num_qubits, observable_of(case), case["max_weight"], None)
        propagator.propagate(self.circuit(num_qubits, rotations_of(case)))
        terms = {}
        for pauli, coeff in propagator.evolved_operator(atol=0.0).terms.items():
            letters = ["I"] * num_qubits
            for letter, qubit in zip(pauli.string, pauli.qubits):
                letters[qubit] = letter
            terms["".join(letters)] = coeff
        return terms

    def lattice(self) -> dict:
        step = self.circuit(NX * NY, lattice_rotations())
        propagator = self.propagator(NX * NY, [("ZZ", list(OBSERVABLE), 1.0)], None, THRESHOLD)
        seconds = []
        for _ in range(STEPS):
            start = time.perf_counter()
            propagator.propagate(step)
            seconds.append(time.perf_counter() - start)
        return {
            "seconds": sum(seconds),
            "seconds_of_the_last_step": seconds[-1],
            "terms": propagator.size(),
            "expectation": propagator.expectation_value(),
        }


def rotations_of(case: dict) -> list[tuple[str, list[int], float]]:
    return [(gate["paulis"], gate["qubits"], gate["theta"]) for gate in case["circuit"]]


def observable_of(case: dict) -> list[tuple[str, list[int], float]]:
    return [(term["paulis"], term["qubits"], term["coeff"]) for term in case["observable"]]


def agreement() -> dict:
    """How far the terms of the two packages are apart when only the weight truncates."""
    name, weight = AGREEMENT
    case = dict(cases_without_noise()[name], max_weight=weight)
    mine, theirs = Ours(1).terms(case), Monoprop(1).terms(case)
    # monoprop also lists strings whose coefficient is zero.
    theirs = {string: coeff for string, coeff in theirs.items() if string in mine or coeff != 0}
    common = mine.keys() & theirs.keys()
    return {
        "case": name,
        "max_weight": weight,
        "terms": len(mine),
        "only_this_package": len(mine) - len(common),
        "only_monoprop": len(theirs) - len(common),
        "largest_coefficient_difference": max(abs(mine[s] - theirs[s]) for s in common),
    }


def worker(library: str, threads: int, what: str) -> None:
    """One measurement in this process, printed as a line of JSON."""
    if what == "agreement":
        report = agreement()
    else:
        package = Ours(threads) if library == "paulipropagation-qdk" else Monoprop(threads)
        if what == "lattice":
            report = dict(package.lattice(), peak_memory_mb=peak_memory_mb())
        else:
            report = {name: package.case(case) for name, case in cases_without_noise().items()}
    print("RESULT " + json.dumps(report))


def measure(library: str, threads: int, what: str, pause: float = 0) -> dict:
    time.sleep(pause)
    command = [sys.executable, __file__, "--worker", library, str(threads), what]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return json.loads(next(line[7:] for line in output.splitlines() if line.startswith("RESULT ")))


def main() -> None:
    from run import processor

    libraries = ("monoprop", "paulipropagation-qdk")
    thread_counts = THREADS
    if "--threads" in sys.argv:
        chosen = sys.argv[sys.argv.index("--threads") + 1]
        thread_counts = tuple(int(threads) for threads in chosen.split(","))
    path = ROOT / "results" / "monoprop.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report["versions"] = {name: version(name) for name in libraries}
    report["processor"] = processor()
    report["cores"] = os.cpu_count()

    if "--lattice" in sys.argv:
        lattice = report.setdefault("lattice", {})
        print(f"{NX} x {NY} qubits, {STEPS} steps, threshold {THRESHOLD:g}")
        for threads in thread_counts:
            # The packages take turns, so that both meet the same states of the machine.
            runs = {library: [] for library in libraries}
            for _ in range(REPETITIONS):
                for library in libraries:
                    runs[library].append(measure(library, threads, "lattice", PAUSE))
            for library in libraries:
                result = dict(min(runs[library], key=lambda r: r["seconds"]))
                result["seconds_of_every_run"] = [r["seconds"] for r in runs[library]]
                lattice.setdefault(library, {})[str(threads)] = result
                print(
                    f"  {library:<22} {threads} thread{'s' if threads > 1 else ' '}"
                    f" {result['seconds']:8.2f} s, last step {result['seconds_of_the_last_step']:6.2f} s,"
                    f" {result['terms']:>10} terms, <ZZ> {result['expectation']:.9f},"
                    f" {result['peak_memory_mb'] / 1024:5.1f} GB"
                )
    else:
        cases = report.setdefault("cases", {})
        for threads in thread_counts:
            for library in libraries:
                for name, result in measure(library, threads, "cases").items():
                    entry = cases.setdefault(name, {}).setdefault(library, {"seconds": {}})
                    entry["seconds"][str(threads)] = result["seconds"]
                    entry["terms"], entry["expectation"] = result["terms"], result["expectation"]
        for name, entry in cases.items():
            print(name)
            for library in libraries:
                result = entry[library]
                seconds = ", ".join(
                    f"{elapsed:.4f} s on {threads}" for threads, elapsed in result["seconds"].items()
                )
                print(
                    f"  {library:<22} {result['terms']:>9} terms,"
                    f" expectation {result['expectation']:.9f}, {seconds} threads"
                )
        report["agreement"] = measure("both", 1, "agreement")
        print(f"by weight alone: {report['agreement']}")
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        main()
