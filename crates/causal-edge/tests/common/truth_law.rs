//! The exact NAL truth laws over `u8` codes, written independently of the
//! crate (harvested from lance-graph #1544, D-NALP-4).
//!
//! A code `x` stands for `x / 255`. Each law is computed in exact integer
//! arithmetic and rounded once, half up, back into a code. Formulas (horizon
//! `k = 1`):
//! - deduction: `f = f1·f2`, `c = f1·f2·c1·c2`;
//! - induction: `f = f2`, `c = w / (w + 1)`, `w = f1·c1·c2`;
//! - abduction: `f = f1`, `c = w / (w + 1)`, `w = f2·c1·c2`.

#![allow(dead_code)]

/// `round(p / q)`, half up, for `p ≥ 0`, `q > 0`.
pub fn round_div(p: u64, q: u64) -> u8 {
    let r = (2 * p + q) / (2 * q);
    u8::try_from(r).expect("a law value lies in [0, 1]")
}

const K1: u64 = 255;
const K3: u64 = 255 * 255 * 255;

/// `w = w_num / 255³`, `c = w / (w + 1) = w_num / (w_num + 255³)`.
fn w2c(w_num: u64) -> u8 {
    round_div(255 * w_num, w_num + K3)
}

/// `(f, c)` codes of deduction.
pub fn deduction(f1: u8, c1: u8, f2: u8, c2: u8) -> (u8, u8) {
    let ff = u64::from(f1) * u64::from(f2);
    (
        round_div(ff, K1),
        round_div(ff * u64::from(c1) * u64::from(c2), K3),
    )
}

/// `(f, c)` codes of induction.
pub fn induction(f1: u8, c1: u8, f2: u8, c2: u8) -> (u8, u8) {
    (f2, w2c(u64::from(f1) * u64::from(c1) * u64::from(c2)))
}

/// `(f, c)` codes of abduction.
pub fn abduction(f1: u8, c1: u8, f2: u8, c2: u8) -> (u8, u8) {
    (f1, w2c(u64::from(f2) * u64::from(c1) * u64::from(c2)))
}

/// An exact non-negative rational, or `+inf` when `den == 0`.
///
/// Only what the revision oracle needs: construction, addition, and scaling
/// by a code. `u128` so the denominators can be multiplied out without a
/// bound argument.
#[derive(Clone, Copy, Debug)]
struct Q {
    num: u128,
    den: u128,
}

impl Q {
    fn new(num: u128, den: u128) -> Self {
        Self { num, den }
    }
    fn inf() -> Self {
        Self { num: 1, den: 0 }
    }
    fn is_inf(self) -> bool {
        self.den == 0
    }
    fn is_zero(self) -> bool {
        !self.is_inf() && self.num == 0
    }
    /// `self + other`; `+inf` absorbs.
    fn add(self, other: Self) -> Self {
        if self.is_inf() || other.is_inf() {
            return Self::inf();
        }
        Self::new(
            self.num * other.den + other.num * self.den,
            self.den * other.den,
        )
    }
    /// `self · k` for an integer `k`.
    fn scale(self, k: u128) -> Self {
        if self.is_inf() {
            return if k == 0 { Self::new(0, 1) } else { Self::inf() };
        }
        Self::new(self.num * k, self.den)
    }
    /// `self / other`, neither `+inf`, `other` non-zero.
    fn div(self, other: Self) -> Self {
        Self::new(self.num * other.den, self.den * other.num)
    }
    /// Round to a code, half up.
    fn code(self) -> u8 {
        round_div(
            u64::try_from(self.num).expect("fits"),
            u64::try_from(self.den).expect("fits"),
        )
    }
}

/// `(f, c)` codes of revision — the DEFINITION applied through generic
/// rational arithmetic, with no hand-cancellation of the common denominator.
///
/// `w_i = c_i / (255 − c_i)`; `f = (f1·w1 + f2·w2) / (w1 + w2)` in code
/// units (the mean is linear, so codes may be averaged directly);
/// `c = w / (w + 1)` with `w = w1 + w2`.
///
/// `None` when neither side carries evidence. The algebra necessarily agrees
/// with any correct closed form, so this oracle checks the implementation's
/// CANCELLATION and ROUNDING, not the law itself — the law is pinned by the
/// hand-computed and cross-implementation tests.
pub fn revision(f1: u8, c1: u8, f2: u8, c2: u8) -> Option<(u8, u8)> {
    let w = |c: u8| {
        if c == 255 {
            Q::inf()
        } else {
            Q::new(u128::from(c), u128::from(255 - c))
        }
    };
    let (w1, w2) = (w(c1), w(c2));
    let ws = w1.add(w2);
    if ws.is_zero() {
        return None;
    }
    let f = match (w1.is_inf(), w2.is_inf()) {
        // Equal infinite weights: the mean of the two frequencies.
        (true, true) => round_div(u64::from(f1) + u64::from(f2), 2),
        (true, false) => f1,
        (false, true) => f2,
        (false, false) => w1
            .scale(u128::from(f1))
            .add(w2.scale(u128::from(f2)))
            .div(ws)
            .code(),
    };
    let c = if ws.is_inf() {
        255
    } else {
        ws.div(ws.add(Q::new(1, 1))).scale(255).code()
    };
    Some((f, c))
}

/// A two-premise law, for iteration.
pub type Law = fn(u8, u8, u8, u8) -> (u8, u8);
