//! Checks the Majorana length of Pauli strings against products of Majorana operators that
//! are multiplied out operator by operator.

mod common;

use common::*;
use pauliprop::{
    propagate, Error, Gate, MajoranaDamping, MajoranaEncoding, PauliOp, PauliString, PauliSum,
    Truncation,
};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use std::sync::Arc;

fn string<const W: usize>(ops: &[PauliOp]) -> PauliString<W> {
    PauliString::from_ops(&sparse(ops))
}

fn strings<const W: usize>(operators: &[Vec<PauliOp>]) -> Vec<PauliString<W>> {
    operators.iter().map(|ops| string(ops)).collect()
}

/// `U P U†` without its sign for a few Clifford gates, on the two bits of every operator.
fn conjugated(ops: &[PauliOp], circuit: &[Gate]) -> Vec<PauliOp> {
    let mut bits: Vec<(bool, bool)> = ops.iter().map(|op| op.bits()).collect();
    for gate in circuit {
        match *gate {
            Gate::H(q) => bits[q] = (bits[q].1, bits[q].0),
            Gate::S(q) => bits[q].1 ^= bits[q].0,
            Gate::Cx(control, target) => {
                bits[target].0 ^= bits[control].0;
                bits[control].1 ^= bits[target].1;
            }
            ref other => panic!("no rule for {other:?}"),
        }
    }
    bits.into_iter()
        .map(|(x, z)| PauliOp::from_bits(x, z))
        .collect()
}

fn random_clifford(rng: &mut StdRng, n: usize, gates: usize) -> Vec<Gate> {
    (0..gates)
        .map(|_| {
            let q = rng.gen_range(0..n);
            match rng.gen_range(0..3) {
                0 => Gate::H(q),
                1 => Gate::S(q),
                _ if n > 1 => Gate::Cx(q, (q + rng.gen_range(1..n)) % n),
                _ => Gate::H(q),
            }
        })
        .collect()
}

/// The parity encoding: qubit `j` holds the parity of the modes up to `j`.
fn parity_operators(n: usize) -> Vec<Vec<PauliOp>> {
    let mut operators = Vec::new();
    for mode in 0..n {
        for second in [false, true] {
            let mut ops = vec![PauliOp::I; n];
            for op in &mut ops[mode + 1..] {
                *op = PauliOp::X;
            }
            if second {
                ops[mode] = PauliOp::Y;
            } else {
                ops[mode] = PauliOp::X;
                if mode > 0 {
                    ops[mode - 1] = PauliOp::Z;
                }
            }
            operators.push(ops);
        }
    }
    operators
}

fn in_order(n: usize) -> Vec<usize> {
    (0..n).collect()
}

#[test]
fn every_product_of_jordan_wigner_operators_has_its_length() {
    for n in 1..=5 {
        let operators = jordan_wigner_operators(&in_order(n));
        assert_eq!(
            MajoranaEncoding::jordan_wigner_operators::<1>(n),
            strings::<1>(&operators)
        );
        let encoding = MajoranaEncoding::jordan_wigner(n);
        assert_eq!(
            MajoranaEncoding::from_operators(n, &strings::<1>(&operators)).unwrap(),
            encoding
        );
        assert_eq!(encoding.num_qubits(), n);

        let lengths = majorana_lengths(&operators);
        assert_eq!(lengths.len(), 1 << (2 * n));
        for (ops, &length) in &lengths {
            assert_eq!(string::<1>(ops).jordan_wigner_length(), length, "{ops:?}");
            assert_eq!(string::<2>(ops).jordan_wigner_length(), length, "{ops:?}");
            assert_eq!(encoding.length(&string::<1>(ops)), length, "{ops:?}");
        }
    }
}

#[test]
fn every_product_in_another_encoding_has_its_length() {
    let mut rng = StdRng::seed_from_u64(71);
    let mut encodings = 0;
    for n in 1..=4 {
        let jordan_wigner = jordan_wigner_operators(&in_order(n));
        let mut cases: Vec<(String, Vec<Vec<PauliOp>>)> = Vec::new();

        // The same operators in another order: the lengths are those of Jordan-Wigner.
        let mut listed = jordan_wigner.clone();
        listed.rotate_left(1);
        cases.push(("operators in another order".into(), listed));
        let mut order = in_order(n);
        order.reverse();
        cases.push((
            "modes from the last qubit".into(),
            jordan_wigner_operators(&order),
        ));
        cases.push(("parity".into(), parity_operators(n)));
        for index in 0..20 {
            let circuit = random_clifford(&mut rng, n, 12);
            let mut operators: Vec<Vec<PauliOp>> = jordan_wigner
                .iter()
                .map(|ops| conjugated(ops, &circuit))
                .collect();
            operators.shuffle(&mut rng);
            cases.push((format!("Clifford circuit {index}"), operators));
        }

        for (name, operators) in cases {
            let what = format!("{n} qubits, {name}");
            let lengths = majorana_lengths(&operators);
            assert_eq!(lengths.len(), 1 << (2 * n), "{what}");
            let encoding = MajoranaEncoding::from_operators(n, &strings::<1>(&operators)).unwrap();
            assert_eq!(
                encoding,
                MajoranaEncoding::from_operators(n, &strings::<4>(&operators)).unwrap(),
                "{what}"
            );
            let mut differs = false;
            for (ops, &length) in &lengths {
                assert_eq!(
                    encoding.length(&string::<1>(ops)),
                    length,
                    "{what}: {ops:?}"
                );
                assert_eq!(
                    encoding.length(&string::<4>(ops)),
                    length,
                    "{what}: {ops:?}"
                );
                differs |= length != string::<1>(ops).jordan_wigner_length();
            }
            if name == "operators in another order" {
                assert!(!differs, "{what}");
            }
            encodings += usize::from(differs);
        }
    }
    assert!(
        encodings > 50,
        "{encodings} encodings differ from Jordan-Wigner"
    );
}

/// Products of a few Majorana operators on a register of several words.
fn long_registers<const W: usize>(n: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order = in_order(n);
    order.shuffle(&mut rng);
    let circuit = random_clifford(&mut rng, n, 6 * n);

    let jordan_wigner = jordan_wigner_operators(&in_order(n));
    let mut listed = jordan_wigner.clone();
    listed.swap(0, 2 * n - 1);
    let shuffled = jordan_wigner_operators(&order);
    let mixed: Vec<Vec<PauliOp>> = jordan_wigner
        .iter()
        .map(|ops| conjugated(ops, &circuit))
        .collect();

    let in_words = MajoranaEncoding::jordan_wigner(n);
    let encode = |operators: &[Vec<PauliOp>]| {
        let encoding = MajoranaEncoding::from_operators(n, &strings::<W>(operators)).unwrap();
        assert_ne!(encoding, in_words);
        encoding
    };
    let cases = [
        (&jordan_wigner, in_words.clone()),
        (&listed, encode(&listed)),
        (&shuffled, encode(&shuffled)),
        (&mixed, encode(&mixed)),
    ];
    for trial in 0..60 {
        let count = match trial % 3 {
            0 => rng.gen_range(0..6),
            1 => rng.gen_range(0..=2 * n),
            _ => 2 * n - rng.gen_range(0..6),
        };
        let mut chosen: Vec<usize> = (0..2 * n).collect();
        chosen.shuffle(&mut rng);
        for (case, (operators, encoding)) in cases.iter().enumerate() {
            let mut ops = vec![PauliOp::I; n];
            for &index in &chosen[..count] {
                ops = product_without_phase(&ops, &operators[index]);
            }
            let what = format!("{n} qubits, trial {trial}, case {case}");
            assert_eq!(encoding.length(&string::<W>(&ops)), count as u32, "{what}");
            if case < 2 {
                assert_eq!(
                    string::<W>(&ops).jordan_wigner_length(),
                    count as u32,
                    "{what}"
                );
            }
        }
    }
}

#[test]
fn products_on_registers_of_several_words_have_their_length() {
    long_registers::<1>(64, 72);
    long_registers::<2>(65, 73);
    long_registers::<2>(128, 74);
    long_registers::<4>(200, 75);
    long_registers::<8>(450, 76);
    long_registers::<8>(512, 77);
}

#[test]
fn operators_that_are_no_encoding_are_refused() {
    let invalid = |operators: &[Vec<PauliOp>], n: usize| match MajoranaEncoding::from_operators(
        n,
        &strings::<1>(operators),
    ) {
        Err(Error::Invalid(reason)) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let n = 3;
    let operators = jordan_wigner_operators(&in_order(n));

    assert!(invalid(&operators[..5], n).contains("two Majorana operators for every qubit"));
    assert!(invalid(&operators, 2).contains("two Majorana operators for every qubit"));
    let wider = jordan_wigner_operators(&in_order(n + 1));
    let mut outside = wider[..4].to_vec();
    outside.push(wider[6].clone());
    outside.push(wider[7].clone());
    assert!(invalid(&outside, n).contains("outside the register"));

    let mut twice = operators.clone();
    twice[4] = twice[1].clone();
    assert!(invalid(&twice, n).contains("anticommute"));
    let mut commuting = operators.clone();
    commuting[5] = vec![PauliOp::I, PauliOp::I, PauliOp::I];
    assert!(invalid(&commuting, n).contains("anticommute"));
    let mut commuting = operators.clone();
    commuting[0] = vec![PauliOp::Z, PauliOp::Z, PauliOp::X];
    assert!(invalid(&commuting, n).contains("anticommute"));

    let wide = jordan_wigner_operators(&in_order(65));
    assert_eq!(
        MajoranaEncoding::from_operators(65, &strings::<1>(&wide[..64])),
        Err(Error::TooManyQubits {
            num_qubits: 65,
            capacity: 64
        })
    );
    // A table holds the operators of at most 512 qubits; the Jordan-Wigner encoding has none.
    let mut wider = jordan_wigner_operators(&in_order(513));
    assert!(MajoranaEncoding::from_operators(513, &strings::<9>(&wider)).is_ok());
    wider.swap(0, 1);
    assert_eq!(
        MajoranaEncoding::from_operators(513, &strings::<9>(&wider)),
        Err(Error::TooManyQubits {
            num_qubits: 513,
            capacity: 512
        })
    );
}

#[test]
#[should_panic(expected = "outside the register")]
fn the_length_of_a_string_outside_the_register_is_not_taken() {
    // Operators that are not those of Jordan-Wigner, so that the lengths come from a table.
    let mut operators = MajoranaEncoding::jordan_wigner_operators::<1>(5);
    operators.swap(0, 1);
    let encoding = MajoranaEncoding::from_operators(5, &operators).unwrap();
    let inside = PauliString::<1>::from_ops(&[(1, PauliOp::X), (4, PauliOp::X)]);
    assert_eq!(encoding.length(&inside), inside.jordan_wigner_length());
    let outside = PauliString::<1>::from_ops(&[(1, PauliOp::X), (6, PauliOp::X)]);
    let _ = encoding.length(&outside);
}

#[test]
fn a_damping_that_is_no_threshold_is_refused() {
    let mut sum = PauliSum::<1>::new(3).unwrap();
    sum.add(&[(1, PauliOp::Z)], 1.0).unwrap();
    let circuit = [Gate::rx(0.3, 1)];
    for (gamma, min_abs_coeff) in [
        (f64::NAN, 1e-3),
        (f64::INFINITY, 1e-3),
        (0.5, f64::NAN),
        (0.5, -1e-3),
    ] {
        let rules = Truncation {
            majorana_damping: Some(MajoranaDamping {
                gamma,
                min_abs_coeff,
            }),
            ..Truncation::none()
        };
        let refused = propagate(&circuit, &mut sum, &rules);
        assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
        assert_eq!(sum.len(), 1);
    }
}

#[test]
fn an_encoding_for_another_register_is_refused() {
    let mut sum = PauliSum::<1>::new(5).unwrap();
    sum.add(&[(2, PauliOp::Z)], 1.0).unwrap();
    // Z on qubit 2 is the product of two Majorana operators and Y on qubit 2 of five.
    let rules = |encoding: MajoranaEncoding| Truncation {
        max_majorana_length: Some(5),
        majorana_encoding: Some(Arc::new(encoding)),
        ..Truncation::none()
    };
    let circuit = [Gate::rx(0.3, 2)];
    for n in [4, 6] {
        let refused = propagate(
            &circuit,
            &mut sum,
            &rules(MajoranaEncoding::jordan_wigner(n)),
        );
        assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
        assert_eq!(sum.len(), 1);
    }
    propagate(
        &circuit,
        &mut sum,
        &rules(MajoranaEncoding::jordan_wigner(5)),
    )
    .unwrap();
    assert_eq!(sum.len(), 2);
}
