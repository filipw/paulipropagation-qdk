//! The Majorana length of a Pauli string under a fermion-to-qubit encoding.
//!
//! An encoding of `n` fermionic modes on `n` qubits gives `2n` Majorana operators, each a
//! Pauli string, that anticommute with each other. Every Pauli string is then, up to a
//! phase, the product of exactly one set of these operators, and the size of that set is
//! its Majorana length. A product of few fermionic operators has a small length under any
//! encoding, while its Pauli weight depends on how far apart the modes are.

use crate::{Error, PauliOp, PauliString};

/// The words that hold one bit for every Majorana operator of the largest register.
const MAX_WORDS: usize = 16;

/// A fermion-to-qubit encoding, as the Pauli strings of its Majorana operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MajoranaEncoding {
    num_qubits: usize,
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    /// Operator `2j` is `Z_0 ... Z_{j-1} X_j` and operator `2j + 1` is `Z_0 ... Z_{j-1} Y_j`.
    JordanWigner,
    /// For every value of every byte of the X-bits and then of the Z-bits of a Pauli
    /// string, the set of Majorana operators whose product has these bits, as `stride`
    /// words. The set of a string is the symmetric difference of the sets of its bytes.
    Table { stride: usize, sets: Vec<u64> },
}

impl MajoranaEncoding {
    /// The Jordan-Wigner encoding with mode `j` on qubit `j`.
    #[must_use]
    pub fn jordan_wigner(num_qubits: usize) -> Self {
        Self {
            num_qubits,
            kind: Kind::JordanWigner,
        }
    }

    /// The Majorana operators of the Jordan-Wigner encoding with mode `j` on qubit `j`.
    ///
    /// # Panics
    /// If the qubits do not fit a Pauli string of this width.
    #[must_use]
    pub fn jordan_wigner_operators<const W: usize>(num_qubits: usize) -> Vec<PauliString<W>> {
        let mut operators = Vec::with_capacity(2 * num_qubits);
        for mode in 0..num_qubits {
            for end in [PauliOp::X, PauliOp::Y] {
                let mut ops: Vec<(usize, PauliOp)> = (0..mode).map(|q| (q, PauliOp::Z)).collect();
                ops.push((mode, end));
                operators.push(PauliString::from_ops(&ops));
            }
        }
        operators
    }

    /// The encoding with the given Majorana operators on `num_qubits` qubits.
    ///
    /// There have to be two operators for every qubit, and each has to anticommute with
    /// all the others.
    pub fn from_operators<const W: usize>(
        num_qubits: usize,
        operators: &[PauliString<W>],
    ) -> Result<Self, Error> {
        if num_qubits > PauliString::<W>::CAPACITY {
            return Err(Error::TooManyQubits {
                num_qubits,
                capacity: PauliString::<W>::CAPACITY,
            });
        }
        if operators.len() != 2 * num_qubits {
            return Err(Error::Invalid(
                "an encoding has two Majorana operators for every qubit",
            ));
        }
        for (index, operator) in operators.iter().enumerate() {
            if operator.max_qubit().is_some_and(|q| q >= num_qubits) {
                return Err(Error::Invalid(
                    "a Majorana operator acts on a qubit outside the register",
                ));
            }
            if operators[..index]
                .iter()
                .any(|other| other.commutes(operator))
            {
                return Err(Error::Invalid(
                    "the Majorana operators of an encoding anticommute with each other",
                ));
            }
        }
        if operators == Self::jordan_wigner_operators::<W>(num_qubits).as_slice() {
            return Ok(Self::jordan_wigner(num_qubits));
        }
        if (2 * num_qubits).div_ceil(64) > MAX_WORDS {
            return Err(Error::TooManyQubits {
                num_qubits,
                capacity: 32 * MAX_WORDS,
            });
        }

        // Row `r` of the matrix says which operators have bit `r`, where the X-bit of qubit
        // `q` is bit `q` and its Z-bit is bit `num_qubits + q`. The identity next to it
        // becomes the inverse: row `i` then says which bits switch operator `i` on.
        let size = 2 * num_qubits;
        let stride = size.div_ceil(64);
        let bit_of = |operator: &PauliString<W>, r: usize| {
            if r < num_qubits {
                operator.x_bit(r)
            } else {
                operator.z_bit(r - num_qubits)
            }
        };
        let mut rows = vec![0u64; size * 2 * stride];
        for r in 0..size {
            for (i, operator) in operators.iter().enumerate() {
                if bit_of(operator, r) {
                    rows[r * 2 * stride + i / 64] |= 1 << (i % 64);
                }
            }
            rows[r * 2 * stride + stride + r / 64] |= 1 << (r % 64);
        }
        for column in 0..size {
            let has = |rows: &[u64], r: usize| {
                rows[r * 2 * stride + column / 64] >> (column % 64) & 1 == 1
            };
            // A product of some of the operators that is the identity would commute with
            // all of them, and it anticommutes with one of them whether it holds an even or
            // an odd number: so the operators are independent and there is a pivot.
            let pivot = (column..size)
                .find(|&r| has(&rows, r))
                .expect("operators that anticommute with each other are independent");
            for word in 0..2 * stride {
                rows.swap(column * 2 * stride + word, pivot * 2 * stride + word);
            }
            for r in 0..size {
                if r != column && has(&rows, r) {
                    for word in 0..2 * stride {
                        rows[r * 2 * stride + word] ^= rows[column * 2 * stride + word];
                    }
                }
            }
        }
        // The set of operators that bit `r` of a string switches on.
        let set_of_bit = |r: usize| -> Vec<u64> {
            let mut set = vec![0u64; stride];
            for i in 0..size {
                if rows[i * 2 * stride + stride + r / 64] >> (r % 64) & 1 == 1 {
                    set[i / 64] |= 1 << (i % 64);
                }
            }
            set
        };

        let words = num_qubits.div_ceil(64);
        let mut sets = vec![0u64; 2 * words * 8 * 256 * stride];
        for part in 0..2 {
            for byte in 0..words * 8 {
                let table = (part * words * 8 + byte) * 256 * stride;
                for bit in 0..8 {
                    let qubit = byte * 8 + bit;
                    if qubit >= num_qubits {
                        break;
                    }
                    let set = set_of_bit(part * num_qubits + qubit);
                    for value in 1usize << bit..2 << bit {
                        let rest = value ^ (1 << bit);
                        for word in 0..stride {
                            sets[table + value * stride + word] =
                                sets[table + rest * stride + word] ^ set[word];
                        }
                    }
                }
            }
        }
        Ok(Self {
            num_qubits,
            kind: Kind::Table { stride, sets },
        })
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// The number of Majorana operators whose product is `string` up to a phase.
    ///
    /// # Panics
    /// If the string acts on a qubit outside the register of the encoding.
    #[must_use]
    pub fn length<const W: usize>(&self, string: &PauliString<W>) -> u32 {
        assert!(
            !string.max_qubit().is_some_and(|q| q >= self.num_qubits),
            "the string acts on a qubit outside the register of the encoding"
        );
        self.length_in_register(string)
    }

    /// The length of a string that is known to act on the register of the encoding only.
    #[inline]
    pub(crate) fn length_in_register<const W: usize>(&self, string: &PauliString<W>) -> u32 {
        debug_assert!(
            !string.max_qubit().is_some_and(|q| q >= self.num_qubits),
            "the string acts on a qubit outside the register of the encoding"
        );
        match &self.kind {
            Kind::JordanWigner => string.jordan_wigner_length(),
            Kind::Table { stride, sets } => {
                let stride = *stride;
                let words = self.num_qubits.div_ceil(64);
                let mut set = [0u64; MAX_WORDS];
                let parts = [string.x_words(), string.z_words()];
                for (part, bits) in parts.iter().enumerate() {
                    for (index, &word) in bits.iter().take(words).enumerate() {
                        let mut rest = word;
                        while rest != 0 {
                            let byte = rest.trailing_zeros() as usize / 8;
                            let value = (word >> (8 * byte) & 255) as usize;
                            let table = ((part * words + index) * 8 + byte) * 256 + value;
                            let from = &sets[table * stride..(table + 1) * stride];
                            for (into, &bits) in set.iter_mut().zip(from) {
                                *into ^= bits;
                            }
                            rest &= !(255 << (8 * byte));
                        }
                    }
                }
                set[..stride].iter().map(|word| word.count_ones()).sum()
            }
        }
    }
}

impl<const W: usize> PauliString<W> {
    /// The Majorana length of the string under the Jordan-Wigner encoding with mode `j` on
    /// qubit `j`, see [`MajoranaEncoding`].
    ///
    /// A product of Majorana operators has an X or Y on qubit `j` if it holds one of the
    /// two operators of mode `j`, and it has a Z or Y there if it holds the second operator
    /// of mode `j` or an odd number of the operators of the modes above `j`, but not both.
    #[inline]
    #[must_use]
    pub fn jordan_wigner_length(&self) -> u32 {
        let (x, z) = (self.x_words(), self.z_words());
        // All ones if the words above have an odd number of X-bits.
        let mut above = 0u64;
        let mut length = 0;
        for i in (0..W).rev() {
            // Bit `j` is the parity of the X-bits from `j` up.
            let mut from = x[i];
            from ^= from >> 1;
            from ^= from >> 2;
            from ^= from >> 4;
            from ^= from >> 8;
            from ^= from >> 16;
            from ^= from >> 32;
            let odd_above = from ^ x[i] ^ above;
            let second = z[i] ^ odd_above;
            let first = x[i] ^ second;
            length += first.count_ones() + second.count_ones();
            if x[i].count_ones() & 1 == 1 {
                above = !above;
            }
        }
        length
    }
}
