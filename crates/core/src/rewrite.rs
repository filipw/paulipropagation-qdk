//! Rewriting a circuit of Clifford gates and Pauli rotations.

use crate::{Error, Gate, PauliOp, PauliString};
use std::f64::consts::FRAC_PI_2;

/// A Pauli string of the largest register.
type Wide = PauliString<8>;

/// A Pauli string and whether it has a minus sign.
type Signed = (Wide, bool);

/// The map `P -> F P F†` of a product `F` of Clifford gates, as the images of X and of Z
/// on every qubit.
struct Frame {
    x: Vec<Signed>,
    z: Vec<Signed>,
}

impl Frame {
    fn identity(num_qubits: usize) -> Self {
        let on = |op| {
            (0..num_qubits)
                .map(|q| (Wide::from_ops(&[(q, op)]), false))
                .collect()
        };
        Self {
            x: on(PauliOp::X),
            z: on(PauliOp::Z),
        }
    }

    fn is_identity(&self) -> bool {
        let unchanged = |images: &[Signed], op| {
            images
                .iter()
                .enumerate()
                .all(|(q, image)| *image == (Wide::from_ops(&[(q, op)]), false))
        };
        unchanged(&self.x, PauliOp::X) && unchanged(&self.z, PauliOp::Z)
    }

    /// The image of the Pauli string with the given operators.
    fn image(&self, ops: &[(usize, PauliOp)]) -> Signed {
        // The image is `i^phase * string`. The operators on different qubits commute, and
        // so do their images, so the product of the images is the image of the product.
        let (mut string, mut phase) = (Wide::identity(), 0u8);
        for &(q, op) in ops {
            let (factor, factor_phase) = match op {
                PauliOp::I => continue,
                PauliOp::X => (self.x[q].0, 2 * u8::from(self.x[q].1)),
                PauliOp::Z => (self.z[q].0, 2 * u8::from(self.z[q].1)),
                // Y = i X Z
                PauliOp::Y => {
                    let (product, k) = self.x[q].0.mul(&self.z[q].0);
                    let signs = 2 * (u8::from(self.x[q].1) + u8::from(self.z[q].1));
                    (product, 1 + k + signs)
                }
            };
            let (product, k) = string.mul(&factor);
            string = product;
            phase = (phase + factor_phase + k) % 4;
        }
        debug_assert!(phase % 2 == 0, "the image of a Pauli string is Hermitian");
        (string, phase == 2)
    }

    /// Puts a Clifford gate `C` on the given qubits before the product: `F` becomes `F C`.
    fn put_before(&mut self, gate: &Gate, qubits: &[usize]) {
        // The image of `P` becomes the image of `C P C†`, which `P` is taken to by the
        // inverse of `C` acting on an observable.
        let inverse = gate.adjoint();
        let images: Vec<[Signed; 2]> = qubits
            .iter()
            .map(|&q| {
                [PauliOp::X, PauliOp::Z].map(|op| {
                    let mut moved = Wide::from_ops(&[(q, op)]);
                    let minus = inverse.conjugate_clifford(&mut moved);
                    let (image, sign) = self.image(&moved.ops());
                    (image, sign ^ minus)
                })
            })
            .collect();
        for (&q, [x, z]) in qubits.iter().zip(images) {
            self.x[q] = x;
            self.z[q] = z;
        }
    }
}

/// The qubits of a Clifford gate, or `None` for a gate of another kind.
fn clifford_qubits(gate: &Gate) -> Option<Vec<usize>> {
    match *gate {
        Gate::H(q)
        | Gate::X(q)
        | Gate::Y(q)
        | Gate::Z(q)
        | Gate::S(q)
        | Gate::Sdg(q)
        | Gate::Sx(q)
        | Gate::Sxdg(q) => Some(vec![q]),
        Gate::Cx(a, b) | Gate::Cy(a, b) | Gate::Cz(a, b) | Gate::Swap(a, b) => Some(vec![a, b]),
        Gate::Rotation { .. }
        | Gate::PauliChannel { .. }
        | Gate::AmplitudeDamping { .. }
        | Gate::TransferMap { .. } => None,
    }
}

/// The largest distance from a multiple of `pi / 2` at which an angle counts as one.
const QUARTER_TURN_TOLERANCE: f64 = 1e-9;

/// How many quarter turns the angle is, from 0 to 3, if it is a multiple of `pi / 2` up to
/// the rounding of the angle.
///
/// The rounding grows with the angle. An angle so large that its rounding is more than
/// [`QUARTER_TURN_TOLERANCE`] is not told apart from its neighbours and stays a rotation.
fn quarter_turns(theta: f64) -> Option<u8> {
    let rounding = 8.0 * f64::EPSILON * theta.abs().max(1.0);
    if rounding > QUARTER_TURN_TOLERANCE {
        return None;
    }
    let turns = (theta / FRAC_PI_2).round();
    let off = (theta - turns * FRAC_PI_2).abs();
    // The remainder is 0, 1, 2 or 3.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    (off <= rounding).then(|| turns.rem_euclid(4.0) as u8)
}

/// The Clifford gates that are the rotation by `turns` quarter turns about `op` on qubit
/// `q` up to a global phase, in the order they act on a state.
fn clifford_rotation(op: PauliOp, turns: u8, q: usize) -> Vec<Gate> {
    match (op, turns) {
        (PauliOp::X, 1) => vec![Gate::Sx(q)],
        (PauliOp::X, 2) => vec![Gate::X(q)],
        (PauliOp::X, 3) => vec![Gate::Sxdg(q)],
        (PauliOp::Y, 1) => vec![Gate::Z(q), Gate::H(q)],
        (PauliOp::Y, 2) => vec![Gate::Y(q)],
        (PauliOp::Y, 3) => vec![Gate::H(q), Gate::Z(q)],
        (PauliOp::Z, 1) => vec![Gate::S(q)],
        (PauliOp::Z, 2) => vec![Gate::Z(q)],
        (PauliOp::Z, 3) => vec![Gate::Sdg(q)],
        _ => Vec::new(),
    }
}

/// Whether the two Clifford gates one after the other are the identity.
fn cancel(first: &Gate, second: &Gate) -> bool {
    match (first, second) {
        (Gate::Cz(a, b), Gate::Cz(c, d)) | (Gate::Swap(a, b), Gate::Swap(c, d)) => {
            (a, b) == (c, d) || (a, b) == (d, c)
        }
        _ => first.adjoint() == *second,
    }
}

/// The Clifford gates without the pairs that undo each other with no gate between them
/// on their qubits.
fn without_cancelling_pairs(gates: Vec<Gate>, num_qubits: usize) -> Vec<Gate> {
    // For every qubit the places in `kept` of the gates on it that are still there.
    let mut on_qubit: Vec<Vec<usize>> = vec![Vec::new(); num_qubits];
    let mut kept: Vec<Option<Gate>> = Vec::with_capacity(gates.len());
    for gate in gates {
        let qubits = clifford_qubits(&gate).expect("a Clifford gate");
        let undone = on_qubit[qubits[0]].last().copied().filter(|&place| {
            qubits.iter().all(|&q| on_qubit[q].last() == Some(&place))
                && kept[place]
                    .as_ref()
                    .is_some_and(|before| cancel(before, &gate))
        });
        if let Some(place) = undone {
            for &q in &qubits {
                on_qubit[q].pop();
            }
            kept[place] = None;
        } else {
            for &q in &qubits {
                on_qubit[q].push(kept.len());
            }
            kept.push(Some(gate));
        }
    }
    kept.into_iter().flatten().collect()
}

/// A circuit that is the given one up to a global phase, with every Clifford gate before
/// every rotation.
///
/// A Clifford gate changes places with a rotation before it by changing the generator of
/// the rotation: `C exp(-i theta / 2 P) = exp(-i theta / 2 C P C†) C`. The rotations keep
/// their order and their angles up to a sign, and each generator becomes the Pauli string
/// that the Clifford gates after the rotation take it to. A rotation between two ladders
/// of CX gates becomes one rotation about a Pauli string on all the qubits of the ladder.
/// The Clifford gates keep their order, without the pairs that undo each other.
///
/// A rotation on one qubit by a multiple of `pi / 2` is a Clifford gate and is treated as
/// one, so which rotations the result has depends on the angles. The rotations of the
/// result are not those of the circuit one by one: a parameter of the circuit may have the
/// other sign in the result, or no rotation at all. The circuit may hold Clifford gates and
/// rotations only.
pub fn cliffords_first(circuit: &[Gate], num_qubits: usize) -> Result<Vec<Gate>, Error> {
    if num_qubits > Wide::CAPACITY {
        return Err(Error::TooManyQubits {
            num_qubits,
            capacity: Wide::CAPACITY,
        });
    }
    let mut frame = Frame::identity(num_qubits);
    // Both in the order from the last gate to the first.
    let (mut cliffords, mut rotations) = (Vec::new(), Vec::new());
    let mut put_before = |frame: &mut Frame, gate: Gate| {
        let qubits = clifford_qubits(&gate).expect("a Clifford gate");
        frame.put_before(&gate, &qubits);
        cliffords.push(gate);
    };
    for gate in circuit.iter().rev() {
        gate.validate(num_qubits)?;
        match gate {
            Gate::Rotation { generator, theta } => {
                let generator: Vec<(usize, PauliOp)> = generator
                    .iter()
                    .copied()
                    .filter(|&(_, op)| op != PauliOp::I)
                    .collect();
                let turns = match generator.len() {
                    // A global phase.
                    0 => continue,
                    1 => quarter_turns(*theta),
                    _ => None,
                };
                if let Some(turns) = turns {
                    let (q, op) = generator[0];
                    for clifford in clifford_rotation(op, turns, q).into_iter().rev() {
                        put_before(&mut frame, clifford);
                    }
                } else {
                    let (image, minus) = frame.image(&generator);
                    rotations.push(Gate::Rotation {
                        generator: image.ops(),
                        theta: if minus { -theta } else { *theta },
                    });
                }
            }
            Gate::PauliChannel { .. }
            | Gate::AmplitudeDamping { .. }
            | Gate::TransferMap { .. } => {
                return Err(Error::Invalid(
                    "only Clifford gates and rotations can change places",
                ));
            }
            clifford => put_before(&mut frame, clifford.clone()),
        }
    }
    cliffords.reverse();
    let mut rewritten = if frame.is_identity() {
        Vec::new()
    } else {
        without_cancelling_pairs(cliffords, num_qubits)
    };
    rewritten.extend(rotations.into_iter().rev());
    Ok(rewritten)
}
