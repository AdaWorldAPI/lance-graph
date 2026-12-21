//! Observer profile — the algebra between what an outside eye sees and what a
//! state is from within.
//!
//! [`crate::qualia_profile`] names three spaces and connects device ⇄ PCS. This
//! module connects the third one, observer ⇄ PCS, and closes the loop over it.
//!
//! | side | type | reading |
//! |---|---|---|
//! | **observer** (additive, RGB-like) | [`Observed`] | `N` evidences in `0..=1` read from behaviour, e.g. joy, sadness, surprise, anger, disgust from a face |
//! | **PCS** (subtractive, CMYK-like) | [`PcsPoint`] | the state as it is from within |
//!
//! The two are separate types on purpose: an observed emotion is a statement
//! about somebody's surface, never a coordinate of an inner state. The only way
//! across is an [`ObserverProfile`].
//!
//! # What is algebra here, and what is not
//!
//! This module fixes *how* the conversion works. *Which* palette row answers
//! which channel is a statement about a particular persona and belongs to the
//! consumer, which passes palette indices to [`ObserverProfile::from_palette`].
//! The module assigns no channel names and holds no default assignment.
//!
//! It is also the scalar definition only. The crate has no dependencies and
//! carries no SIMD path here; a batched kernel over many states belongs in
//! `ndarray`, with this module as its reference.
//!
//! # The two ink sets
//!
//! Each channel has two rows, both taken as offsets from one white point:
//!
//! - `own`: the state in which *this* persona would show that channel itself;
//! - `witness`: the state of seeing it in somebody else without taking it over.
//!
//! `distance` blends them: `0` takes the observed state over (contagion), `1`
//! only witnesses it. Reading a state back out ([`ObserverProfile::express`])
//! always uses `own`, because an expression shows one's own state.
//!
//! # Why the loop cannot latch
//!
//! [`MirrorLoop`] feeds the persona's own expression back into its state. With
//! `x` the offset from white, `R` the response to the observed channels, `P` the
//! projection onto the cone spanned by the `own` offsets and `f` the feedback:
//!
//! ```text
//! x' = x + a·((1 − f)·R + f·P(x) − x),   a = 1 − exp(−dt/τ)
//! ```
//!
//! `P` is a projection onto a convex cone, so `‖P(x)‖ ≤ ‖x‖`. Without a stimulus
//! (`R = 0`) that gives `‖x'‖ ≤ (1 − a·(1 − f))·‖x‖`: for every `f < 1` the state
//! returns to white, whatever rows the consumer chose. [`MirrorLoop::new`]
//! refuses `f ≥ 1`. The bound holds for the unquantised state; feeding a packed
//! 4-bit state back instead can stall on a code step, so pack outputs only.

use crate::qualia_profile::{named, Pcs, PCS_DIMS};

/// Upper bound on projection sweeps; the loop normally stops far earlier.
const MAX_SWEEPS: usize = 128;

/// Sweep-to-sweep change below which the projection counts as converged.
const SWEEP_EPS: f32 = 1e-6;

/// Cosine above which two `own` offsets are treated as the same direction.
const COLLINEAR_COS: f32 = 0.999;

/// Squared length below which an offset or evidence vector counts as zero.
const ZERO_SQ: f32 = 1e-8;

fn dot<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Evidence per observer channel, each in `0..=1`. Additive side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observed<const N: usize>([f32; N]);

impl<const N: usize> Observed<N> {
    /// No evidence on any channel.
    pub const NONE: Self = Self([0.0; N]);

    /// Clamps to `0..=1`; a non-finite evidence is no evidence.
    pub fn new(evidence: [f32; N]) -> Self {
        Self(evidence.map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        }))
    }

    /// The evidences, in the consumer's channel order.
    pub fn channels(&self) -> &[f32; N] {
        &self.0
    }

    /// Strongest channel and its evidence, `None` when every channel is zero.
    /// Ties go to the lowest channel.
    pub fn strongest(&self) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in self.0.iter().enumerate() {
            if v > best.map_or(0.0, |b| b.1) {
                best = Some((i, v));
            }
        }
        best
    }

    /// Cosine similarity of two observations, `0..=1`. This is the space in
    /// which two surfaces are compared. `None` if either shows nothing.
    pub fn agreement(&self, other: &Self) -> Option<f32> {
        let (a, b) = (dot(&self.0, &self.0), dot(&other.0, &other.0));
        if a < ZERO_SQ || b < ZERO_SQ {
            return None;
        }
        Some((dot(&self.0, &other.0) / (a.sqrt() * b.sqrt())).clamp(0.0, 1.0))
    }
}

/// An unquantised PCS coordinate in `-1..=1`, axis order
/// [`crate::qualia_profile::PCS_AXES`]. Subtractive side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PcsPoint([f32; PCS_DIMS]);

impl PcsPoint {
    /// Clamps to `-1..=1`; a non-finite axis becomes `0`.
    pub fn new(axes: [f32; PCS_DIMS]) -> Self {
        Self(axes.map(|v| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }))
    }

    /// The axis values.
    pub fn axes(&self) -> &[f32; PCS_DIMS] {
        &self.0
    }

    /// Quantised to the table's hundredths.
    pub fn to_pcs(&self) -> Pcs {
        self.0.map(|v| (v * 100.0).round() as i8)
    }
}

impl From<&Pcs> for PcsPoint {
    fn from(pcs: &Pcs) -> Self {
        Self::new(pcs.map(|v| f32::from(v) / 100.0))
    }
}

/// Why a profile or loop was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObserverProfileError {
    /// The palette index is unnamed or reserved.
    UnknownIndex(u8),
    /// The `own` row of this channel is the white point: nothing to express.
    OwnInkIsWhite(usize),
    /// The `own` rows of these channels point the same way from white, so an
    /// expression could not tell them apart.
    CollinearInks(usize, usize),
    /// Feedback outside `0..1`; at `1` or above the loop need not return.
    Feedback(f32),
    /// Time constant not finite or not positive.
    TimeConstant(f32),
}

impl core::fmt::Display for ObserverProfileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownIndex(i) => write!(f, "palette index {i} names no row"),
            Self::OwnInkIsWhite(c) => write!(f, "own row of channel {c} equals the white point"),
            Self::CollinearInks(a, b) => {
                write!(f, "own rows of channels {a} and {b} are collinear")
            }
            Self::Feedback(v) => write!(f, "feedback {v} is outside 0..1"),
            Self::TimeConstant(v) => write!(f, "time constant {v} s is not positive and finite"),
        }
    }
}

impl std::error::Error for ObserverProfileError {}

/// What a state shows, and what it does not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expression<const N: usize> {
    /// The channels an outside eye would read.
    pub shown: Observed<N>,
    /// Length of the part of the state no channel can show, in PCS units.
    pub unshown: f32,
}

/// Observer ⇄ PCS transform for `N` observer channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObserverProfile<const N: usize> {
    white: [f32; PCS_DIMS],
    own: [[f32; PCS_DIMS]; N],
    witness: [[f32; PCS_DIMS]; N],
    gram: [[f32; N]; N],
}

impl<const N: usize> ObserverProfile<N> {
    /// Builds a profile from palette rows. `own[i]` and `witness[i]` answer
    /// channel `i`; `white` is the state with nothing observed.
    pub fn from_palette(
        white: u8,
        own: &[u8; N],
        witness: &[u8; N],
    ) -> Result<Self, ObserverProfileError> {
        let point = |idx: u8| {
            named(idx)
                .map(|row| *PcsPoint::from(&row.pcs).axes())
                .ok_or(ObserverProfileError::UnknownIndex(idx))
        };
        let white = point(white)?;
        let offsets = |rows: &[u8; N]| {
            let mut out = [[0.0f32; PCS_DIMS]; N];
            for (o, &idx) in out.iter_mut().zip(rows) {
                let p = point(idx)?;
                for (v, (a, w)) in o.iter_mut().zip(p.iter().zip(&white)) {
                    *v = a - w;
                }
            }
            Ok(out)
        };
        let own = offsets(own)?;
        let witness = offsets(witness)?;

        let mut gram = [[0.0f32; N]; N];
        for (row, a) in gram.iter_mut().zip(&own) {
            for (g, b) in row.iter_mut().zip(&own) {
                *g = dot(a, b);
            }
        }
        for i in 0..N {
            if gram[i][i] < ZERO_SQ {
                return Err(ObserverProfileError::OwnInkIsWhite(i));
            }
            for j in 0..i {
                if gram[i][j] > COLLINEAR_COS * (gram[i][i] * gram[j][j]).sqrt() {
                    return Err(ObserverProfileError::CollinearInks(j, i));
                }
            }
        }
        Ok(Self {
            white,
            own,
            witness,
            gram,
        })
    }

    /// The state with nothing observed.
    pub fn white(&self) -> PcsPoint {
        PcsPoint(self.white)
    }

    /// Observer → PCS: the state this observation calls up. `distance` is
    /// clamped to `0..=1` (`0` own state, `1` witnessing).
    pub fn experience(&self, observed: &Observed<N>, distance: f32) -> PcsPoint {
        self.at(&self.response(observed, distance))
    }

    /// PCS → observer: what an outside eye reads off this state.
    pub fn express(&self, state: &PcsPoint) -> Expression<N> {
        let mut x = state.0;
        for (v, w) in x.iter_mut().zip(&self.white) {
            *v -= w;
        }
        self.express_offset(&x)
    }

    fn at(&self, offset: &[f32; PCS_DIMS]) -> PcsPoint {
        let mut p = self.white;
        for (v, o) in p.iter_mut().zip(offset) {
            *v += o;
        }
        PcsPoint::new(p)
    }

    fn response(&self, observed: &Observed<N>, distance: f32) -> [f32; PCS_DIMS] {
        let d = if distance.is_finite() {
            distance.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut out = [0.0f32; PCS_DIMS];
        for ((own, witness), &e) in self.own.iter().zip(&self.witness).zip(&observed.0) {
            for (v, (o, w)) in out.iter_mut().zip(own.iter().zip(witness)) {
                *v += e * ((1.0 - d) * o + d * w);
            }
        }
        out
    }

    /// Non-negative least squares by coordinate descent on the Gram matrix,
    /// then the best radial scale. The scale keeps `‖P(x)‖ ≤ ‖x‖` exact by
    /// Cauchy–Schwarz even if the sweeps stopped early.
    fn weights(&self, x: &[f32; PCS_DIMS]) -> [f32; N] {
        let mut b = [0.0f32; N];
        for (v, own) in b.iter_mut().zip(&self.own) {
            *v = dot(own, x);
        }
        let mut w = [0.0f32; N];
        for _ in 0..MAX_SWEEPS {
            let mut change = 0.0f32;
            for i in 0..N {
                let next = (w[i] + (b[i] - dot(&self.gram[i], &w)) / self.gram[i][i]).max(0.0);
                change = change.max((next - w[i]).abs());
                w[i] = next;
            }
            if change < SWEEP_EPS {
                break;
            }
        }
        let p = self.cone_point(&w);
        let pp = dot(&p, &p);
        if pp < ZERO_SQ {
            return [0.0; N];
        }
        let scale = (dot(x, &p) / pp).max(0.0);
        w.map(|v| v * scale)
    }

    fn cone_point(&self, w: &[f32; N]) -> [f32; PCS_DIMS] {
        let mut out = [0.0f32; PCS_DIMS];
        for (own, &wi) in self.own.iter().zip(w) {
            for (v, o) in out.iter_mut().zip(own) {
                *v += wi * o;
            }
        }
        out
    }

    fn express_offset(&self, x: &[f32; PCS_DIMS]) -> Expression<N> {
        let w = self.weights(x);
        let p = self.cone_point(&w);
        let mut rest = *x;
        for (r, v) in rest.iter_mut().zip(&p) {
            *r -= v;
        }
        Expression {
            shown: Observed::new(w),
            unshown: dot(&rest, &rest).sqrt(),
        }
    }
}

/// A state that follows what it observes and feels its own expression.
///
/// Time is passed in; the loop reads no clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirrorLoop<const N: usize> {
    profile: ObserverProfile<N>,
    feedback: f32,
    tau_s: f32,
    offset: [f32; PCS_DIMS],
}

impl<const N: usize> MirrorLoop<N> {
    /// Starts at the profile's white point. `feedback` in `0..1`, `tau_s > 0`.
    /// Without a stimulus the state decays at least as fast as
    /// `tau_s / (1 − feedback)`.
    pub fn new(
        profile: ObserverProfile<N>,
        feedback: f32,
        tau_s: f32,
    ) -> Result<Self, ObserverProfileError> {
        if !(0.0..1.0).contains(&feedback) {
            return Err(ObserverProfileError::Feedback(feedback));
        }
        if !(tau_s.is_finite() && tau_s > 0.0) {
            return Err(ObserverProfileError::TimeConstant(tau_s));
        }
        Ok(Self {
            profile,
            feedback,
            tau_s,
            offset: [0.0; PCS_DIMS],
        })
    }

    /// The profile in use.
    pub fn profile(&self) -> &ObserverProfile<N> {
        &self.profile
    }

    /// Advances by `dt_s` seconds. A step that is not positive and finite
    /// changes nothing. Scale the observation before the call to damp it.
    pub fn step(&mut self, observed: &Observed<N>, distance: f32, dt_s: f32) {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return;
        }
        let a = 1.0 - (-dt_s / self.tau_s).exp();
        let response = self.profile.response(observed, distance);
        let own = self.profile.cone_point(&self.profile.weights(&self.offset));
        for ((x, r), p) in self.offset.iter_mut().zip(&response).zip(&own) {
            let target = (1.0 - self.feedback) * r + self.feedback * p;
            *x += a * (target - *x);
        }
    }

    /// The current state.
    pub fn state(&self) -> PcsPoint {
        self.profile.at(&self.offset)
    }

    /// What the current state shows.
    pub fn expression(&self) -> Expression<N> {
        self.profile.express_offset(&self.offset)
    }

    /// Distance from the white point, in PCS units.
    pub fn displacement(&self) -> f32 {
        dot(&self.offset, &self.offset).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qualia_profile::{index_of, NAMED, UNNAMED};

    /// A test assignment, not a recommendation: five rows that point in
    /// clearly different directions, and five witnessing rows.
    fn profile() -> ObserverProfile<5> {
        let i = |id| index_of(id).unwrap();
        ObserverProfile::from_palette(
            i("witness_present"),
            &[
                i("play_childlike_energy"),
                i("grief_private_weight"),
                i("discovery_unexpected_truth"),
                i("anger_feral_burst"),
                i("anger_clean_no"),
            ],
            &[
                i("witness_joy"),
                i("witness_suffering"),
                i("witness_present"),
                i("witness_truth_uncomfortable"),
                i("witness_truth_uncomfortable"),
            ],
        )
        .unwrap()
    }

    fn one(channel: usize, v: f32) -> Observed<5> {
        let mut e = [0.0; 5];
        e[channel] = v;
        Observed::new(e)
    }

    #[test]
    fn each_channel_survives_the_round_trip() {
        let p = profile();
        for c in 0..5 {
            for v in [0.2, 0.6, 1.0] {
                let e = p.express(&p.experience(&one(c, v), 0.0));
                for (i, &got) in e.shown.channels().iter().enumerate() {
                    let want = if i == c { v } else { 0.0 };
                    assert!((got - want).abs() < 0.02, "channel {c}@{v}: {i} = {got}");
                }
                assert!(e.unshown < 0.02, "channel {c}@{v}: {}", e.unshown);
            }
        }
    }

    #[test]
    fn witnessing_shows_less_and_leaves_a_remainder() {
        let p = profile();
        let near = p.express(&p.experience(&one(1, 1.0), 0.0));
        let far = p.express(&p.experience(&one(1, 1.0), 1.0));
        assert!(far.shown.channels()[1] < 0.5 * near.shown.channels()[1]);
        assert!(far.unshown > near.unshown + 0.1);
    }

    #[test]
    fn white_shows_nothing() {
        let p = profile();
        let e = p.express(&p.white());
        assert_eq!(e.shown, Observed::NONE);
        assert_eq!(e.shown.strongest(), None);
        assert_eq!(e.unshown, 0.0);
    }

    #[test]
    fn projection_never_lengthens_any_table_row() {
        let p = profile();
        let mut shortened = 0;
        for row in NAMED.iter() {
            let mut x = *PcsPoint::from(&row.pcs).axes();
            for (v, w) in x.iter_mut().zip(&p.white) {
                *v -= w;
            }
            let q = p.cone_point(&p.weights(&x));
            let (qq, xx) = (dot(&q, &q).sqrt(), dot(&x, &x).sqrt());
            assert!(qq <= xx + 1e-5, "{}: {qq} > {xx}", row.id);
            if qq < 0.9 * xx {
                shortened += 1;
            }
        }
        // anti-vacuity: many rows lie well outside the cone of five inks
        assert!(shortened > NAMED.len() / 4, "{shortened}");
    }

    #[test]
    fn loop_follows_a_stimulus_and_returns_for_every_feedback() {
        const DT: f32 = 1.0 / 24.0;
        for f in [0.0, 0.3, 0.6, 0.9] {
            for c in 0..5 {
                let mut l = MirrorLoop::new(profile(), f, 1.2).unwrap();
                for _ in 0..(60 * 24) {
                    l.step(&one(c, 0.6), 0.3, DT);
                }
                assert_eq!(l.expression().shown.strongest().unwrap().0, c, "f={f}");
                assert!(l.displacement() > 0.2, "f={f} c={c}");

                let a = 1.0 - (-DT / 1.2f32).exp();
                let bound = 1.0 - a * (1.0 - f);
                for _ in 0..(120 * 24) {
                    let before = l.displacement();
                    l.step(&Observed::NONE, 0.3, DT);
                    assert!(l.displacement() <= bound * before + 1e-6, "f={f} c={c}");
                }
                assert!(l.displacement() < 1e-3, "f={f} c={c}: latched");
            }
        }
    }

    #[test]
    fn feedback_prolongs_the_echo() {
        let echo = |f: f32| {
            let mut l = MirrorLoop::new(profile(), f, 1.2).unwrap();
            for _ in 0..2400 {
                l.step(&one(0, 0.6), 0.0, 1.0 / 24.0);
            }
            let start = l.displacement();
            let mut n = 0;
            while l.displacement() > 0.1 * start {
                l.step(&Observed::NONE, 0.0, 1.0 / 24.0);
                n += 1;
            }
            n
        };
        assert!(echo(0.3) > echo(0.0));
        assert!(echo(0.6) > echo(0.3));
    }

    #[test]
    fn step_size_does_not_change_an_unforced_decay_without_feedback() {
        let mut fine = MirrorLoop::new(profile(), 0.0, 1.2).unwrap();
        fine.step(&one(3, 1.0), 0.0, 10.0);
        let mut coarse = fine;
        for _ in 0..24 {
            fine.step(&Observed::NONE, 0.0, 1.0 / 24.0);
        }
        coarse.step(&Observed::NONE, 0.0, 1.0);
        assert!((fine.displacement() - coarse.displacement()).abs() < 1e-4);
    }

    #[test]
    fn bad_time_steps_change_nothing_and_a_good_one_does() {
        let mut l = MirrorLoop::new(profile(), 0.3, 1.2).unwrap();
        let start = l;
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            l.step(&one(0, 1.0), 0.0, dt);
        }
        assert_eq!(l, start);
        l.step(&one(0, 1.0), 0.0, 0.1);
        assert_ne!(l, start);
    }

    #[test]
    fn unusable_profiles_and_loops_are_refused() {
        let i = |id| index_of(id).unwrap();
        let (w, a, b) = (i("witness_present"), i("anger_tired"), i("witness_joy"));
        assert_eq!(
            ObserverProfile::from_palette(w, &[a, UNNAMED], &[w, w]),
            Err(ObserverProfileError::UnknownIndex(UNNAMED))
        );
        assert_eq!(
            ObserverProfile::from_palette(w, &[a, w], &[w, w]),
            Err(ObserverProfileError::OwnInkIsWhite(1))
        );
        assert_eq!(
            ObserverProfile::from_palette(w, &[a, b, a], &[w, w, w]),
            Err(ObserverProfileError::CollinearInks(0, 2))
        );
        assert!(ObserverProfile::from_palette(w, &[a, b], &[w, w]).is_ok());
        for f in [1.0, 1.5, -0.1, f32::NAN] {
            assert!(MirrorLoop::new(profile(), f, 1.2).is_err(), "{f}");
        }
        for tau in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(MirrorLoop::new(profile(), 0.3, tau).is_err(), "{tau}");
        }
    }

    #[test]
    fn agreement_compares_surfaces() {
        assert_eq!(one(0, 0.3).agreement(&Observed::NONE), None);
        assert!((one(0, 0.3).agreement(&one(0, 0.9)).unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(one(0, 0.5).agreement(&one(1, 0.5)), Some(0.0));
        assert_eq!(Observed::new([f32::NAN, 2.0]).channels(), &[0.0, 1.0]);
    }
}
