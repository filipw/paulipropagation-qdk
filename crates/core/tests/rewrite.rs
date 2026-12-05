//! Checks the circuits that `cliffords_first` returns against the matrices of the circuits
//! it is given.

mod common;

use common::*;
use pauliprop::{cliffords_first, propagate, Error, Gate, PauliOp, PauliSum, Truncation};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::f64::consts::{FRAC_PI_2, PI};

fn is_rotation(gate: &Gate) -> bool {
    matches!(gate, Gate::Rotation { .. })
}

/// Whether one matrix is the other times a number of size one.
fn assert_equal_up_to_a_phase(a: &Matrix, b: &Matrix, what: &str) {
    let dim = a.len();
    let (mut row, mut column) = (0, 0);
    for i in 0..dim {
        for j in 0..dim {
            if a[i][j].norm() > a[row][column].norm() {
                (row, column) = (i, j);
            }
        }
    }
    let phase = b[row][column] / a[row][column];
    assert!((phase.norm() - 1.0).abs() < 1e-10, "{what}: {phase}");
    for i in 0..dim {
        for j in 0..dim {
            let off = (a[i][j] * phase - b[i][j]).norm();
            assert!(off < 1e-10, "{what}: entry {i}, {j} is off by {off}");
        }
    }
}

/// A rotation on one qubit by a multiple of a quarter turn.
fn quarter_turn(rng: &mut StdRng, n: usize) -> Gate {
    let op = OPS[rng.gen_range(1..4)];
    let turns = f64::from(rng.gen_range(-6..=6));
    Gate::rotation(&[(rng.gen_range(0..n), op)], turns * FRAC_PI_2)
}

#[test]
fn the_rewritten_circuit_has_the_matrix_of_the_circuit() {
    let mut rng = StdRng::seed_from_u64(81);
    let (mut rotations, mut cliffords, mut shorter) = (0, 0, 0);
    for trial in 0..300 {
        let n = rng.gen_range(2..=4);
        let length = rng.gen_range(0..25);
        let circuit: Vec<Gate> = (0..length)
            .map(|_| {
                if rng.gen_bool(0.15) {
                    quarter_turn(&mut rng, n)
                } else {
                    random_gate(&mut rng, n)
                }
            })
            .collect();
        let rewritten = cliffords_first(&circuit, n).unwrap();
        let what = format!("trial {trial}: {circuit:?} as {rewritten:?}");
        assert_equal_up_to_a_phase(
            &circuit_matrix(&circuit, n),
            &circuit_matrix(&rewritten, n),
            &what,
        );

        let first_rotation = rewritten
            .iter()
            .position(is_rotation)
            .unwrap_or(rewritten.len());
        assert!(
            rewritten[first_rotation..].iter().all(is_rotation),
            "{what}"
        );
        for gate in &rewritten {
            gate.validate(n).unwrap();
        }
        assert!(rewritten.len() <= circuit.len() + 2 * length, "{what}");
        rotations += rewritten.len() - first_rotation;
        cliffords += first_rotation;
        shorter += usize::from(rewritten.len() < circuit.len());
    }
    assert!(
        rotations > 500 && cliffords > 500 && shorter > 10,
        "{rotations}, {cliffords}, {shorter}"
    );
}

#[test]
fn a_rotation_on_one_qubit_by_quarter_turns_becomes_clifford_gates() {
    for op in [PauliOp::X, PauliOp::Y, PauliOp::Z] {
        for turns in -9i32..=9 {
            // The angle as it is written and as it comes out of sums of other angles.
            let exact = f64::from(turns) * FRAC_PI_2;
            let summed = (0..turns.abs())
                .fold(0.0, |sum, _| sum + FRAC_PI_2 * 0.3 + FRAC_PI_2 * 0.7)
                * f64::from(turns.signum());
            for theta in [exact, summed] {
                let circuit = [Gate::rotation(&[(1, op)], theta)];
                let rewritten = cliffords_first(&circuit, 2).unwrap();
                let what = format!("{op:?} by {turns} quarter turns as {rewritten:?}");
                assert!(!rewritten.iter().any(is_rotation), "{what}");
                assert_eq!(rewritten.is_empty(), turns % 4 == 0, "{what}");
                assert_equal_up_to_a_phase(
                    &circuit_matrix(&circuit, 2),
                    &circuit_matrix(&rewritten, 2),
                    &what,
                );
            }
        }
        // Any other angle stays a rotation, also one close to a quarter turn.
        for theta in [0.3, FRAC_PI_2 + 1e-9, PI - 1e-12, 1e-14, -FRAC_PI_2 * 0.999] {
            let circuit = [Gate::rotation(&[(1, op)], theta)];
            assert_eq!(cliffords_first(&circuit, 2).unwrap(), circuit);
        }
    }
    // An angle too large to be told from its neighbours stays a rotation, whatever it is.
    for theta in [4e14 + 0.4, 1e15 + 0.3, -1e17, 1e12 * FRAC_PI_2] {
        let circuit = [Gate::rotation(&[(0, PauliOp::Z)], theta)];
        assert_eq!(cliffords_first(&circuit, 2).unwrap(), circuit);
    }
    // A large angle that is still told apart counts by its quarter turns.
    let circuit = [Gate::rotation(&[(0, PauliOp::Z)], 100_001.0 * FRAC_PI_2)];
    assert_eq!(cliffords_first(&circuit, 2).unwrap(), [Gate::S(0)]);
    let circuit = [Gate::rotation(
        &[(0, PauliOp::Z)],
        100_001.0 * FRAC_PI_2 + 1e-8,
    )];
    assert_eq!(cliffords_first(&circuit, 2).unwrap(), circuit);
    // On two qubits a rotation by a quarter turn stays a rotation.
    let circuit = [Gate::rzz(FRAC_PI_2, 0, 1)];
    assert_eq!(cliffords_first(&circuit, 2).unwrap(), circuit);
}

/// `exp(-i theta / 2 P)` the way a compiler writes it: every qubit turned to the Z basis,
/// a ladder of CX gates to the last qubit, RZ, and all of it undone.
fn with_ladder(generator: &[(usize, PauliOp)], theta: f64, quarter_turns: bool) -> Vec<Gate> {
    let mut before = Vec::new();
    for &(q, op) in generator {
        match (op, quarter_turns) {
            (PauliOp::X, _) => before.push(Gate::H(q)),
            (PauliOp::Y, false) => before.extend([Gate::Sdg(q), Gate::H(q)]),
            (PauliOp::Y, true) => before.push(Gate::rx(FRAC_PI_2, q)),
            _ => {}
        }
    }
    for pair in generator.windows(2) {
        before.push(Gate::Cx(pair[0].0, pair[1].0));
    }
    let mut circuit = before.clone();
    circuit.push(Gate::rz(theta, generator[generator.len() - 1].0));
    circuit.extend(before.iter().rev().map(|gate| match gate {
        Gate::Rotation { generator, theta } => Gate::rotation(generator, -theta),
        other => other.adjoint(),
    }));
    circuit
}

#[test]
fn a_rotation_between_ladders_becomes_one_rotation() {
    let mut rng = StdRng::seed_from_u64(82);
    let n = 6;
    for trial in 0..200 {
        let quarter_turns = trial % 2 == 1;
        let mut circuit = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..rng.gen_range(1..6) {
            let weight = rng.gen_range(1..=n);
            let mut qubits: Vec<usize> = (0..n).collect();
            for i in 0..weight {
                let j = rng.gen_range(i..n);
                qubits.swap(i, j);
            }
            let mut generator: Vec<(usize, PauliOp)> = qubits[..weight]
                .iter()
                .map(|&q| (q, OPS[rng.gen_range(1..4)]))
                .collect();
            let theta = rng.gen_range(-1.5..1.5);
            circuit.extend(with_ladder(&generator, theta, quarter_turns));
            generator.sort_unstable_by_key(|&(q, _)| q);
            expected.push(Gate::rotation(&generator, theta));
        }
        let rewritten = cliffords_first(&circuit, n).unwrap();
        assert_eq!(rewritten, expected, "trial {trial}");
    }

    // The gates that prepare a state stay in front, and the ladders after them fold up.
    let ladder = with_ladder(
        &[(0, PauliOp::X), (1, PauliOp::Z), (2, PauliOp::Y)],
        0.4,
        false,
    );
    let mut circuit = vec![Gate::X(0), Gate::X(2), Gate::H(1)];
    circuit.extend(ladder);
    let expected = vec![
        Gate::X(0),
        Gate::X(2),
        Gate::H(1),
        Gate::rotation(&[(0, PauliOp::X), (1, PauliOp::Z), (2, PauliOp::Y)], 0.4),
    ];
    assert_eq!(cliffords_first(&circuit, 3).unwrap(), expected);

    // Gates behind the ladder go through the rotation and change its generator.
    let mut circuit = with_ladder(&[(0, PauliOp::Z), (1, PauliOp::Z)], 0.4, false);
    circuit.extend([Gate::H(0), Gate::X(1)]);
    let expected = vec![
        Gate::H(0),
        Gate::X(1),
        Gate::rotation(&[(0, PauliOp::X), (1, PauliOp::Z)], -0.4),
    ];
    assert_eq!(cliffords_first(&circuit, 2).unwrap(), expected);
}

#[test]
fn clifford_gates_that_undo_each_other_are_left_out() {
    let empty: Vec<Gate> = Vec::new();
    let undone: Vec<Vec<Gate>> = vec![
        vec![Gate::H(0), Gate::H(0)],
        vec![Gate::S(1), Gate::Sdg(1)],
        vec![Gate::Sxdg(1), Gate::Sx(1)],
        vec![Gate::Cz(0, 1), Gate::Cz(1, 0)],
        vec![Gate::Swap(0, 1), Gate::Swap(1, 0)],
        vec![
            Gate::Cx(0, 1),
            Gate::H(2),
            Gate::Cy(1, 2),
            Gate::Cy(1, 2),
            Gate::H(2),
            Gate::Cx(0, 1),
        ],
        // Not in pairs, and still the identity up to a phase.
        vec![Gate::S(0), Gate::S(0), Gate::Z(0)],
        vec![Gate::H(0), Gate::X(0), Gate::H(0), Gate::Z(0)],
        vec![Gate::rz(FRAC_PI_2, 2), Gate::Sdg(2)],
        vec![Gate::rotation(&[], 0.7), Gate::rz(4.0 * PI, 1)],
    ];
    for circuit in undone {
        assert_eq!(cliffords_first(&circuit, 3).unwrap(), empty, "{circuit:?}");
    }

    // A gate between two gates on one of their qubits keeps them apart.
    let kept = vec![Gate::Cx(0, 1), Gate::H(1), Gate::Cx(0, 1)];
    assert_eq!(cliffords_first(&kept, 2).unwrap(), kept);
    let kept = vec![Gate::Cx(0, 1), Gate::Cx(1, 0)];
    assert_eq!(cliffords_first(&kept, 2).unwrap(), kept);
    // Pairs inside pairs go, and what is left keeps its order.
    let circuit = vec![
        Gate::X(0),
        Gate::Cx(0, 1),
        Gate::S(2),
        Gate::H(1),
        Gate::H(1),
        Gate::Cx(0, 1),
        Gate::Y(1),
    ];
    let expected = vec![Gate::X(0), Gate::S(2), Gate::Y(1)];
    assert_eq!(cliffords_first(&circuit, 3).unwrap(), expected);
}

#[test]
fn the_rewritten_circuit_propagates_to_the_same_sum() {
    // On registers of every width, where there is no matrix to compare with.
    let mut rng = StdRng::seed_from_u64(83);
    fn run<const W: usize>(circuit: &[Gate], n: usize, at: usize) -> PauliSum<W> {
        let mut sum = PauliSum::<W>::new(n).unwrap();
        sum.add(&[(at, PauliOp::Z)], 1.0).unwrap();
        sum.add(&[(at, PauliOp::X), (n - 1, PauliOp::Y)], -0.4)
            .unwrap();
        propagate(circuit, &mut sum, &Truncation::none()).unwrap();
        sum
    }
    // A rotation by a quarter turn leaves terms of the size of the rounding of its cosine,
    // which the Clifford gates in its place do not: the sums agree term by term, and one
    // has terms the other has not.
    fn compare<const W: usize>(circuit: &[Gate], rewritten: &[Gate], n: usize, at: usize) -> usize {
        let (expected, actual) = (run::<W>(circuit, n, at), run::<W>(rewritten, n, at));
        for (string, coeff) in expected.iter() {
            assert!((actual.coeff(string) - coeff).abs() < 1e-12, "{n} qubits");
        }
        for (string, coeff) in actual.iter() {
            assert!((expected.coeff(string) - coeff).abs() < 1e-12, "{n} qubits");
        }
        actual
            .iter()
            .filter(|(_, coeff)| coeff.abs() > 1e-6)
            .count()
    }
    let mut terms = 0;
    for n in [20, 64, 65, 128, 200, 300, 512] {
        // Gates near a qubit, so that the sum stays small, and a few far away.
        let at = rng.gen_range(2..n - 3);
        let circuit: Vec<Gate> = (0..60)
            .map(|index| {
                let gate = if index % 9 == 0 {
                    quarter_turn(&mut rng, 5)
                } else {
                    random_gate(&mut rng, 5)
                };
                let shift = if index % 7 == 0 { n - 5 } else { at - 2 };
                let shifted = |q: &usize| q + shift;
                match gate {
                    Gate::H(q) => Gate::H(shifted(&q)),
                    Gate::X(q) => Gate::X(shifted(&q)),
                    Gate::Y(q) => Gate::Y(shifted(&q)),
                    Gate::Z(q) => Gate::Z(shifted(&q)),
                    Gate::S(q) => Gate::S(shifted(&q)),
                    Gate::Sdg(q) => Gate::Sdg(shifted(&q)),
                    Gate::Sx(q) => Gate::Sx(shifted(&q)),
                    Gate::Sxdg(q) => Gate::Sxdg(shifted(&q)),
                    Gate::Cx(a, b) => Gate::Cx(shifted(&a), shifted(&b)),
                    Gate::Cy(a, b) => Gate::Cy(shifted(&a), shifted(&b)),
                    Gate::Cz(a, b) => Gate::Cz(shifted(&a), shifted(&b)),
                    Gate::Swap(a, b) => Gate::Swap(shifted(&a), shifted(&b)),
                    Gate::Rotation { generator, theta } => {
                        let moved: Vec<(usize, PauliOp)> =
                            generator.iter().map(|(q, op)| (shifted(q), *op)).collect();
                        Gate::rotation(&moved, theta)
                    }
                    other => panic!("{other:?}"),
                }
            })
            .collect();
        let rewritten = cliffords_first(&circuit, n).unwrap();
        assert!(rewritten
            .iter()
            .skip_while(|gate| !is_rotation(gate))
            .all(is_rotation));
        terms += match n {
            0..=64 => compare::<1>(&circuit, &rewritten, n, at),
            65..=128 => compare::<2>(&circuit, &rewritten, n, at),
            129..=256 => compare::<4>(&circuit, &rewritten, n, at),
            _ => compare::<8>(&circuit, &rewritten, n, at),
        };
    }
    assert!(terms > 200, "{terms} terms");
}

#[test]
fn circuits_that_cannot_be_rewritten_are_refused() {
    let noise = [Gate::H(0), Gate::depolarizing(0.1, 0).unwrap()];
    assert!(matches!(cliffords_first(&noise, 2), Err(Error::Invalid(_))));
    let damping = [Gate::amplitude_damping(0.1, 1).unwrap()];
    assert!(matches!(
        cliffords_first(&damping, 2),
        Err(Error::Invalid(_))
    ));
    let map = [Gate::amplitude_damping(0.1, 1).unwrap().adjoint()];
    assert!(matches!(cliffords_first(&map, 2), Err(Error::Invalid(_))));

    assert_eq!(
        cliffords_first(&[Gate::H(2)], 2),
        Err(Error::QubitOutOfRange {
            qubit: 2,
            num_qubits: 2
        })
    );
    assert_eq!(
        cliffords_first(&[Gate::Cx(1, 1)], 2),
        Err(Error::DuplicateQubit { qubit: 1 })
    );
    assert_eq!(
        cliffords_first(&[Gate::rz(f64::NAN, 1)], 2),
        Err(Error::NonFiniteAngle)
    );
    assert_eq!(
        cliffords_first(&[], 513),
        Err(Error::TooManyQubits {
            num_qubits: 513,
            capacity: 512
        })
    );
    assert_eq!(cliffords_first(&[], 512), Ok(Vec::new()));
}
