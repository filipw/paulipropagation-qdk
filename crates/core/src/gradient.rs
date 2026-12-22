//! The gradient of an expectation value with respect to the angles of the rotations.

use crate::{
    propagate_in_zones, propagate_with, Error, Gate, PauliOp, PauliString, PauliSum, Picture, Rng,
    Truncation, Zones,
};
use std::cmp::Ordering;

/// A state that the expectation value of a Pauli sum is taken in.
#[derive(Clone, Copy, Debug)]
pub enum State<'a, const W: usize> {
    /// Every qubit in the state 0.
    Zero,
    /// Every qubit in the state `(|0> + |1>) / sqrt(2)`.
    Plus,
    /// The computational basis state whose qubits listed here are 1 and whose others are 0.
    Computational(&'a [usize]),
    /// The maximally mixed state.
    MaxMixed,
    /// A state given as a Pauli sum, whose coefficient of the Pauli string `P` is
    /// `Tr[rho P] / 2^n`.
    Sum(&'a PauliSum<W>),
}

impl<const W: usize> State<'_, W> {
    /// The expectation value of a Pauli string on `num_qubits` qubits in the state.
    #[must_use]
    pub fn expectation_of(&self, string: &PauliString<W>, num_qubits: usize) -> f64 {
        match self {
            State::Zero => f64::from(u8::from(!string.has_x_or_y())),
            State::Plus => f64::from(u8::from(!string.has_y_or_z())),
            State::Computational(ones) => {
                if string.has_x_or_y() {
                    0.0
                } else if ones.iter().filter(|&&q| string.z_bit(q)).count() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            }
            State::MaxMixed => f64::from(u8::from(*string == PauliString::identity())),
            State::Sum(state) => state.coeff(string) * 2f64.powi(num_qubits as i32),
        }
    }

    fn validate(&self, num_qubits: usize) -> Result<(), Error> {
        match self {
            State::Computational(ones) => match ones.iter().find(|&&q| q >= num_qubits) {
                Some(&qubit) => Err(Error::QubitOutOfRange { qubit, num_qubits }),
                None => Ok(()),
            },
            State::Sum(state) if state.num_qubits() != num_qubits => Err(Error::Invalid(
                "the state and the observable are on different numbers of qubits",
            )),
            _ => Ok(()),
        }
    }
}

/// Whether applying the gate to a state and then to an observable gives the observable back.
fn is_undone_by_its_adjoint(gate: &Gate) -> bool {
    match gate {
        Gate::PauliChannel { .. } | Gate::AmplitudeDamping { .. } => false,
        // A transfer map is undone by its transpose exactly if its matrix is orthogonal,
        // which the map of a unitary gate is.
        Gate::TransferMap { columns, .. } => {
            let size = columns.len();
            let mut dense = vec![0.0; size * size];
            for (j, column) in columns.iter().enumerate() {
                for &(i, factor) in column {
                    dense[i * size + j] = factor;
                }
            }
            (0..size).all(|j| {
                (0..size).all(|k| {
                    let dot: f64 = (0..size)
                        .map(|i| dense[i * size + j] * dense[i * size + k])
                        .sum();
                    (dot - f64::from(u8::from(j == k))).abs() < 1e-9
                })
            })
        }
        _ => true,
    }
}

/// Sums with more terms than this together are propagated on threads of their own.
const LARGE: usize = 1 << 13;

/// The seed of the direction that [`Slope`] differentiates in.
const DIRECTION_SEED: u64 = 0x5eed;

/// The derivative of the propagated observable when all the angles change at once, each at a
/// rate of its own.
///
/// A coefficient can be zero, and be dropped, while its derivatives are not: at an angle
/// that is a multiple of a quarter turn, or where the contributions of several paths cancel.
/// A Pauli string that matters to a derivative has a coefficient here, because the rates are
/// random numbers under which nothing cancels. They are the same in every call.
struct Slope<const W: usize> {
    sum: PauliSum<W>,
    /// The rate of every rotation, by its place among the rotations of the circuit.
    rates: Vec<f64>,
}

impl<const W: usize> Slope<W> {
    /// The derivative of an observable that no rotation has acted on.
    fn new(circuit: &[Gate], num_qubits: usize) -> Result<Self, Error> {
        let mut rng = Rng::new(DIRECTION_SEED);
        let rotations = circuit
            .iter()
            .filter(|gate| matches!(gate, Gate::Rotation { .. }));
        // No rate is close to zero, so that no single derivative is lost.
        let rates = rotations
            .map(|_| {
                let sign = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                sign * (1.0 + rng.uniform())
            })
            .collect();
        Ok(Self {
            sum: PauliSum::new(num_qubits)?,
            rates,
        })
    }

    /// Adds `factor` times the derivative of `operator` with respect to the angle of a
    /// rotation about `generator`, which is the same before the rotation and after it.
    fn add_derivative(
        &mut self,
        generator: &[(usize, PauliOp)],
        operator: &PauliSum<W>,
        factor: f64,
    ) {
        let generator = PauliString::from_ops(generator);
        let mut new: Vec<(PauliString<W>, f64)> = operator
            .iter()
            .filter(|(string, _)| !string.commutes(&generator))
            .map(|(string, coeff)| {
                let (product, sign) = derivative_of(&generator, string);
                (product, sign * factor * coeff)
            })
            .collect();
        // The strings come in a few ordered runs, which this sort makes use of.
        new.sort_by_key(|term| term.0);

        let (strings, coeffs) = self.sum.take_ordered();
        let most = strings.len() + new.len();
        let mut merged = (Vec::with_capacity(most), Vec::with_capacity(most));
        let mut old = strings.into_iter().zip(coeffs).peekable();
        for (string, mut coeff) in new {
            while let Some(term) = old.next_if(|term| term.0 < string) {
                merged.0.push(term.0);
                merged.1.push(term.1);
            }
            if let Some(term) = old.next_if(|term| term.0 == string) {
                coeff += term.1;
            }
            merged.0.push(string);
            merged.1.push(coeff);
        }
        for term in old {
            merged.0.push(term.0);
            merged.1.push(term.1);
        }
        self.sum.set_ordered(merged.0, merged.1);
    }
}

/// `(i / 2) [G, P]` for a generator and a Pauli string that anticommute, as a Pauli string
/// and a sign: the derivative of `P` with respect to the angle of `exp(-i theta / 2 G)`.
fn derivative_of<const W: usize>(
    generator: &PauliString<W>,
    string: &PauliString<W>,
) -> (PauliString<W>, f64) {
    // [G, P] = 2 G P = 2 i^power Q with an odd power, so (i / 2) [G, P] is -Q or +Q.
    let (product, power) = generator.mul(string);
    (product, if power == 1 { -1.0 } else { 1.0 })
}

/// The expectation value of `observable` after `circuit` has acted on `state`, and its
/// derivatives with respect to the angle of every rotation of the circuit, in the order of
/// the rotations in the circuit.
///
/// The observable is propagated through the circuit once, with the truncation, and then
/// taken back through it gate by gate together with the state, which gives the derivative
/// at every rotation: two passes through the circuit, whatever the number of rotations.
///
/// Without truncation the gradient is exact. With truncation the value is that of the
/// truncated propagation, and the derivatives are those of the exact value up to the terms
/// that were dropped. A rule that reads coefficients would also drop terms whose coefficient
/// is small and whose derivative is not, at an angle of zero for example. The passes
/// therefore take the derivative of the observable along, truncated by the same rules, and
/// follow the state on the Pauli strings of both. This applies the gates one at a time, and
/// only without such a rule is the first pass divided among threads.
///
/// The circuit must be unitary: noise channels cannot be taken back. `max_freq` and
/// `max_sins` are not supported.
pub fn gradient<const W: usize>(
    circuit: &[Gate],
    observable: &PauliSum<W>,
    truncation: &Truncation,
    state: &State<'_, W>,
) -> Result<(f64, Vec<f64>), Error> {
    let num_qubits = observable.num_qubits();
    state.validate(num_qubits)?;
    if truncation.max_freq.is_some() || truncation.max_sins.is_some() {
        return Err(Error::Invalid(
            "a gradient cannot be truncated by max_freq or max_sins",
        ));
    }
    if truncation.max_majorana_length.is_some() || truncation.majorana_damping.is_some() {
        return Err(Error::Invalid(
            "a gradient cannot be truncated by the Majorana length",
        ));
    }
    if !circuit.iter().all(is_undone_by_its_adjoint) {
        return Err(Error::Invalid(
            "a gradient needs a unitary circuit: noise channels cannot be undone",
        ));
    }

    let step = |gate: &Gate, sum: &mut PauliSum<W>, truncation: &Truncation, picture: Picture| {
        let gate = std::slice::from_ref(gate);
        propagate_in_zones(gate, sum, truncation, picture, None, &Zones::ONE)
    };
    let forth = Picture::Heisenberg;
    let back = Picture::Schrodinger;
    let mut operator = observable.clone();
    // Without a rule that reads coefficients a term stays when its coefficient is zero.
    let reads_coefficients = truncation.min_abs_coeff > 0.0
        || truncation.min_rel_coeff.is_some()
        || truncation.weight_damping.is_some();
    let mut slope = None;
    if reads_coefficients {
        let mut along = Slope::new(circuit, num_qubits)?;
        let mut rotation = along.rates.len();
        // Whether the terms have been truncated, which happens after a rotation even if it
        // leaves all of them as they are.
        let mut truncated = false;
        for gate in circuit.iter().rev() {
            if let Gate::Rotation { generator, .. } = gate {
                rotation -= 1;
                if truncated && !changes(generator, [&operator, &along.sum]) {
                    continue;
                }
                along.add_derivative(generator, &operator, along.rates[rotation]);
                truncated = true;
            }
            let large = operator.len() + along.sum.len() > LARGE;
            let (first, second) = both(
                large,
                || step(gate, &mut operator, truncation, forth),
                || step(gate, &mut along.sum, truncation, forth),
            );
            first.and(second)?;
        }
        slope = Some(along);
    } else {
        propagate_with(circuit, &mut operator, truncation, forth, None)?;
    }

    // The state as the value it gives to every Pauli string of the propagated observable.
    let (strings, coeffs) = operator.take_ordered();
    let values = |strings: &[PauliString<W>]| -> Vec<f64> {
        strings
            .iter()
            .map(|string| state.expectation_of(string, num_qubits))
            .collect()
    };
    let value = coeffs
        .iter()
        .zip(values(&strings))
        .map(|(c, v)| c * v)
        .sum();
    operator.set_ordered(strings, coeffs);
    let mut dual = PauliSum::new(num_qubits)?;
    let strings = strings_of(&operator, slope.as_ref().map(|slope| &slope.sum));
    let of_strings = values(&strings);
    dual.set_ordered(strings, of_strings);

    // Going through the circuit from its first gate, the observable is taken back to where
    // it was before each gate and the state is taken forward through it.
    let mut derivatives = Vec::new();
    let all = Truncation::none();
    for gate in circuit {
        if let Gate::Rotation { generator, .. } = gate {
            if !changes(generator, [&dual]) {
                derivatives.push(0.0);
                continue;
            }
            derivatives.push(commutator_value(generator, &operator, &dual));
        }
        let large = operator.len() + dual.len() > LARGE;
        let (first, second) = both(
            large,
            || step(gate, &mut dual, &all, back),
            || {
                let Some(slope) = &mut slope else {
                    return step(gate, &mut operator, truncation, back);
                };
                let (first, second) = both(
                    large,
                    || step(gate, &mut operator, truncation, back),
                    || step(gate, &mut slope.sum, truncation, back),
                );
                if let Gate::Rotation { generator, .. } = gate {
                    let rate = slope.rates[derivatives.len() - 1];
                    slope.add_derivative(generator, &operator, -rate);
                }
                first.and(second)
            },
        );
        first.and(second)?;
        let strings = strings_of(&operator, slope.as_ref().map(|slope| &slope.sum));
        keep_only(&mut dual, &strings);
    }
    Ok((value, derivatives))
}

/// Whether a rotation about `generator` changes a term of one of the sums.
fn changes<const W: usize, const N: usize>(
    generator: &[(usize, PauliOp)],
    sums: [&PauliSum<W>; N],
) -> bool {
    let generator = PauliString::<W>::from_ops(generator);
    sums.iter()
        .any(|sum| sum.iter().any(|(string, _)| !string.commutes(&generator)))
}

/// Does both, on two threads if they are worth it.
fn both<A: Send, B: Send>(
    worth_it: bool,
    first: impl FnOnce() -> A + Send,
    second: impl FnOnce() -> B + Send,
) -> (A, B) {
    if worth_it {
        rayon::join(first, second)
    } else {
        (first(), second())
    }
}

/// `(i / 2) * dual([G, operator])`, the derivative with respect to the angle of the rotation
/// `exp(-i theta / 2 G)` that the operator has just been propagated through.
fn commutator_value<const W: usize>(
    generator: &[(usize, PauliOp)],
    operator: &PauliSum<W>,
    dual: &PauliSum<W>,
) -> f64 {
    let generator = PauliString::<W>::from_ops(generator);
    let mut total = 0.0;
    // A propagated sum has its terms in the order of the Pauli strings.
    for (string, coeff) in operator.iter() {
        if string.commutes(&generator) {
            continue;
        }
        let (product, sign) = derivative_of(&generator, string);
        total += sign * coeff * dual.coeff(&product);
    }
    total
}

/// The Pauli strings of the propagated sums, each of them once and in order.
fn strings_of<const W: usize>(
    operator: &PauliSum<W>,
    slope: Option<&PauliSum<W>>,
) -> Vec<PauliString<W>> {
    let strings = operator.iter().map(|term| *term.0);
    let Some(slope) = slope else {
        return strings.collect();
    };
    let mut all = Vec::with_capacity(operator.len().max(slope.len()));
    let mut others = slope.iter().map(|term| *term.0).peekable();
    for string in strings {
        while let Some(other) = others.next_if(|other| *other < string) {
            all.push(other);
        }
        others.next_if_eq(&string);
        all.push(string);
    }
    all.extend(others);
    all
}

/// Drops the terms whose Pauli strings are not in `kept`, which is in order.
fn keep_only<const W: usize>(sum: &mut PauliSum<W>, kept: &[PauliString<W>]) {
    let (strings, values) = sum.take_ordered();
    if strings == kept {
        sum.set_ordered(strings, values);
        return;
    }
    let mut shared = (Vec::new(), Vec::new());
    let mut next = 0;
    for (string, value) in strings.into_iter().zip(values) {
        while next < kept.len() && kept[next].cmp(&string) == Ordering::Less {
            next += 1;
        }
        if next < kept.len() && kept[next] == string {
            shared.0.push(string);
            shared.1.push(value);
        }
    }
    sum.set_ordered(shared.0, shared.1);
}
