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
//! # Evaluation is a sign, intensity is not
//!
//! The palette holds few negative rows: valence spans `-0.40..=0.80` and there
//! is no row for hate, contempt or disgust. Negative states are therefore
//! computed, by reversing the four [`EVALUATIVE_AXES`] and nothing else.
//! Arousal, tension and the other axes keep their value, so a reversed state is
//! as intense as the original. Reversing every axis would remove the intensity
//! with the sign and end near the silent rows.
//!
//! The same sign serves an observation whose surface and meaning differ. A
//! smile that is not meant kindly is the evidence "joy" at polarity `-1`
//! ([`ObserverProfile::experience_as`]). The polarity has to come from another
//! signal, such as tone or wording; this module does not infer it.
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
//! refuses `f ≥ 1`. Polarity only changes `R`, so it does not touch this. The
//! bound holds for the unquantised state; feeding a packed 4-bit state back
//! instead can stall on a code step, so pack outputs only.

use crate::qualia_profile::{named, Pcs, PCS_DIMS};

/// Upper bound on projection sweeps; the loop normally stops far earlier.
const MAX_SWEEPS: usize = 128;

/// Sweep-to-sweep change below which the projection counts as converged.
const SWEEP_EPS: f32 = 1e-6;

/// Cosine above which two `own` offsets are treated as the same direction.
const COLLINEAR_COS: f32 = 0.999;

/// Squared length below which an offset or evidence vector counts as zero.
const ZERO_SQ: f32 = 1e-8;

/// The PCS axes that say good or bad, each with its neutral value: valence and
/// warmth are signed around `0`, brightness and hope run `0..=1` around `0.5`.
pub const EVALUATIVE_AXES: [(usize, f32); 4] = [(0, 0.0), (3, 0.0), (4, 0.5), (14, 0.5)];

/// Playfulness, either way, at which [`PcsPoint::playfulness_u3`] is at its end.
/// The most playful palette row reaches `0.35`.
pub const FULL_PLAYFULNESS: f32 = 0.35;

const AROUSAL: usize = 1;
const TENSION: usize = 5;
const GRIEF: usize = 11;

fn dot<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A distance in `0..=1`; one that is not finite only witnesses.
fn reach(distance: f32) -> f32 {
    if distance.is_finite() {
        distance.clamp(0.0, 1.0)
    } else {
        1.0
    }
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

    /// Two surfaces shown at once: every channel at the stronger of the two.
    /// Neither weakens the other, and showing the same twice changes nothing.
    #[must_use]
    pub fn beside(&self, other: &Self) -> Self {
        let mut out = self.0;
        for (v, o) in out.iter_mut().zip(&other.0) {
            *v = v.max(*o);
        }
        Self(out)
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

/// An unquantised PCS coordinate in `-1..=1`, brightness and hope in `0..=1`,
/// axis order
/// [`crate::qualia_profile::PCS_AXES`]. Subtractive side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PcsPoint([f32; PCS_DIMS]);

impl PcsPoint {
    /// Clamps to `-1..=1`; a non-finite axis becomes `0`. The
    /// [`EVALUATIVE_AXES`] are clamped to the range that is symmetric about
    /// their neutral value, `0..=1` for brightness and hope, so that
    /// [`Self::reversed`] never leaves it.
    pub fn new(axes: [f32; PCS_DIMS]) -> Self {
        let mut p = axes.map(|v| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        });
        for (axis, neutral) in EVALUATIVE_AXES {
            p[axis] = p[axis].max(2.0 * neutral - 1.0);
        }
        Self(p)
    }

    /// The axis values.
    pub fn axes(&self) -> &[f32; PCS_DIMS] {
        &self.0
    }

    /// The same state with its evaluation reversed: each of the
    /// [`EVALUATIVE_AXES`] is mirrored at its neutral value, every other axis is
    /// kept. Applying it twice returns the original.
    #[must_use]
    pub fn reversed(&self) -> Self {
        let mut p = self.0;
        for (axis, neutral) in EVALUATIVE_AXES {
            p[axis] = 2.0 * neutral - p[axis];
        }
        Self::new(p)
    }

    /// The same state with its evaluation removed: the [`EVALUATIVE_AXES`] at
    /// their neutral value. The white point for a signed profile.
    #[must_use]
    pub fn unevaluated(&self) -> Self {
        let mut p = self.0;
        for (axis, neutral) in EVALUATIVE_AXES {
            p[axis] = neutral;
        }
        Self(p)
    }

    /// How good or bad the state is, `-1..=1`: the mean over the
    /// [`EVALUATIVE_AXES`] of the deviation from neutral, each scaled to its
    /// range. [`Self::reversed`] flips the sign.
    pub fn evaluation(&self) -> f32 {
        let sum: f32 = EVALUATIVE_AXES
            .iter()
            .map(|&(axis, neutral)| (self.0[axis] - neutral) / (1.0 - neutral))
            .sum();
        (sum / EVALUATIVE_AXES.len() as f32).clamp(-1.0, 1.0)
    }

    /// [`Self::evaluation`] as a signed 4-bit level, `-7..=7`, for the
    /// activation field of a `CausalEdge64`. `-8` is never produced, so the
    /// levels are symmetric and reversing a state negates its level.
    pub fn evaluation_i4(&self) -> i8 {
        (self.evaluation() * 7.0).round() as i8
    }

    /// How playful the state is: arousal less tension and grief. Negative is
    /// serious. It reads no evaluative axis, so [`Self::reversed`] keeps it and
    /// playful mockery stays apart from bitterness. It is linear on purpose: a
    /// mirrored state is a blend, and a blend never passes the rows it is made
    /// of. A product such as `arousal * (1 - tension)` does.
    pub fn playfulness(&self) -> f32 {
        self.0[AROUSAL] - self.0[TENSION] - self.0[GRIEF]
    }

    /// [`Self::playfulness`] as a 3-bit level: `0` serious, `7` playful, the
    /// ends reached at [`FULL_PLAYFULNESS`] either way.
    pub fn playfulness_u3(&self) -> u8 {
        let level = (self.playfulness() / FULL_PLAYFULNESS + 1.0) * 3.5;
        level.round().clamp(0.0, 7.0) as u8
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

/// One thing that acts on a state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Layer<const N: usize> {
    /// Something seen; see [`ObserverProfile::experience_as`] for `polarity`.
    Seen {
        /// The surface.
        observed: Observed<N>,
        /// How it is meant.
        polarity: f32,
    },
    /// A state known by name, any palette row. It needs no channel of its own;
    /// what of it shows is up to [`ObserverProfile::express`].
    Named {
        /// The state itself.
        own: PcsPoint,
        /// The state of seeing it in somebody else.
        witness: PcsPoint,
        /// How strongly it acts, `0..=1`.
        strength: f32,
    },
}

/// What a state shows, and what it does not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expression<const N: usize> {
    /// The channels an outside eye would read.
    pub shown: Observed<N>,
    /// Length of the part of the state that `shown` does not carry, in PCS
    /// units: what no channel can show, and what a channel at `1` cuts off.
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
                .map(|row| PcsPoint::from(&row.pcs))
                .ok_or(ObserverProfileError::UnknownIndex(idx))
        };
        let points = |rows: &[u8; N]| {
            let mut out = [PcsPoint([0.0; PCS_DIMS]); N];
            for (o, &idx) in out.iter_mut().zip(rows) {
                *o = point(idx)?;
            }
            Ok(out)
        };
        Self::from_points(point(white)?, &points(own)?, &points(witness)?)
    }

    /// Builds a profile from points, for rows that are computed rather than
    /// listed, such as a [`PcsPoint::reversed`] one.
    pub fn from_points(
        white: PcsPoint,
        own: &[PcsPoint; N],
        witness: &[PcsPoint; N],
    ) -> Result<Self, ObserverProfileError> {
        let white = white.0;
        let offsets = |points: &[PcsPoint; N]| {
            points.map(|p| {
                let mut o = p.0;
                for (v, w) in o.iter_mut().zip(&white) {
                    *v -= w;
                }
                o
            })
        };
        let own = offsets(own);
        let witness = offsets(witness);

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
        self.experience_as(observed, distance, 1.0)
    }

    /// [`Self::experience`] for an observation that is not meant as it looks.
    /// `polarity` is clamped to `-1..=1` and scales the shift on the
    /// [`EVALUATIVE_AXES`]: `1` meant as shown, `0` evaluation unknown, `-1`
    /// meant the other way round. A non-finite polarity counts as `0`.
    pub fn experience_as(&self, observed: &Observed<N>, distance: f32, polarity: f32) -> PcsPoint {
        self.at(&self.response(observed, distance, polarity))
    }

    /// The state one [`Layer`] calls up on its own.
    pub fn experience_layer(&self, layer: &Layer<N>, distance: f32) -> PcsPoint {
        self.at(&self.layer(layer, distance))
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

    fn layer(&self, layer: &Layer<N>, distance: f32) -> [f32; PCS_DIMS] {
        match layer {
            Layer::Seen { observed, polarity } => self.response(observed, distance, *polarity),
            Layer::Named {
                own,
                witness,
                strength,
            } => {
                let d = reach(distance);
                let e = Observed::new([*strength]).0[0];
                let mut out = self.white;
                for (v, (o, w)) in out.iter_mut().zip(own.0.iter().zip(&witness.0)) {
                    *v = e * ((1.0 - d) * o + d * w - *v);
                }
                out
            }
        }
    }

    fn response(&self, observed: &Observed<N>, distance: f32, polarity: f32) -> [f32; PCS_DIMS] {
        let d = reach(distance);
        let mut out = [0.0f32; PCS_DIMS];
        for ((own, witness), &e) in self.own.iter().zip(&self.witness).zip(&observed.0) {
            for (v, (o, w)) in out.iter_mut().zip(own.iter().zip(witness)) {
                *v += e * ((1.0 - d) * o + d * w);
            }
        }
        let polarity = if polarity.is_finite() {
            polarity.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for (axis, _) in EVALUATIVE_AXES {
            out[axis] *= polarity;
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
        let shown = Observed::new(self.weights(x));
        // From the bounded evidence, so what a full channel cuts off is unshown.
        let p = self.cone_point(&shown.0);
        let mut rest = *x;
        for (r, v) in rest.iter_mut().zip(&p) {
            *r -= v;
        }
        Expression {
            shown,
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
    /// Without a stimulus one step of `dt` leaves at most the share
    /// `feedback + (1 − feedback)·exp(−dt/tau_s)` of the displacement. Only for
    /// small steps is that a decay with time constant `tau_s / (1 − feedback)`;
    /// a large step decays less than that constant suggests.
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
        self.step_as(observed, distance, 1.0, dt_s);
    }

    /// [`Self::step`] for an observation that is not meant as it looks; see
    /// [`ObserverProfile::experience_as`] for `polarity`.
    pub fn step_as(&mut self, observed: &Observed<N>, distance: f32, polarity: f32, dt_s: f32) {
        let observed = *observed;
        self.step_layer(&Layer::Seen { observed, polarity }, distance, dt_s);
    }

    /// [`Self::step`] for one [`Layer`]. A loop follows one layer. Things that
    /// are felt at once, such as a smile and the longing it covers, are one loop
    /// each: added into one state, opposites would cancel and leave nothing.
    /// What several loops show together is [`Observed::beside`].
    pub fn step_layer(&mut self, layer: &Layer<N>, distance: f32, dt_s: f32) {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return;
        }
        let a = 1.0 - (-dt_s / self.tau_s).exp();
        let response = self.profile.layer(layer, distance);
        let own = self.profile.cone_point(&self.profile.weights(&self.offset));
        for ((x, r), p) in self.offset.iter_mut().zip(&response).zip(&own) {
            let target = (1.0 - self.feedback) * r + self.feedback * p;
            *x += a * (target - *x);
        }
    }

    /// The current state, clipped to the PCS range. Several strong channels can
    /// carry the loop past that range; [`Self::expression`] and
    /// [`Self::displacement`] read the unclipped state.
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
    fn what_a_full_channel_cannot_carry_is_unshown() {
        // Palette row 2 seen from row 1; twice its offset is still a valid state.
        let p = ObserverProfile::from_palette(1, &[2], &[1]).unwrap();
        let ink = p.own[0];
        let state = p.at(&ink.map(|v| 2.0 * v));
        for (s, (w, o)) in state.axes().iter().zip(p.white.iter().zip(&ink)) {
            assert!((s - (w + 2.0 * o)).abs() < 1e-6, "the state was clipped");
        }
        let e = p.express(&state);
        assert_eq!(e.shown.channels(), &[1.0]);
        assert!(
            (e.unshown - dot(&ink, &ink).sqrt()).abs() < 1e-3,
            "{}",
            e.unshown
        );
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
    fn evaluative_axes_are_the_named_ones() {
        let names = EVALUATIVE_AXES.map(|(axis, _)| crate::qualia_profile::PCS_AXES[axis]);
        assert_eq!(names, ["valence", "warmth", "brightness", "hope"]);
    }

    #[test]
    fn reversing_flips_the_evaluation_and_keeps_the_rest() {
        for row in NAMED.iter() {
            let p = PcsPoint::from(&row.pcs);
            let r = p.reversed();
            assert!((r.evaluation() + p.evaluation()).abs() < 1e-5, "{}", row.id);
            assert_eq!(r.reversed().to_pcs(), row.pcs, "{}", row.id);
            assert_eq!(r.evaluation_i4(), -p.evaluation_i4(), "{}", row.id);
            assert!(p.unevaluated().evaluation().abs() < 1e-6);
            for axis in 0..PCS_DIMS {
                if !EVALUATIVE_AXES.iter().any(|&(a, _)| a == axis) {
                    assert_eq!(r.axes()[axis], p.axes()[axis], "{} axis {axis}", row.id);
                }
            }
        }
    }

    #[test]
    fn playfulness_separates_play_from_the_serious_rows() {
        let axes = [AROUSAL, TENSION, GRIEF].map(|a| crate::qualia_profile::PCS_AXES[a]);
        assert_eq!(axes, ["arousal", "tension", "grief"]);
        let level = |prefix: &str| -> Vec<u8> {
            NAMED
                .iter()
                .filter(|r| r.id.starts_with(prefix))
                .map(|r| PcsPoint::from(&r.pcs).playfulness_u3())
                .collect()
        };
        let (play, grief) = (level("play_"), level("grief_"));
        assert!(play.len() > 3 && grief.len() > 3);
        assert!(play.iter().min() > grief.iter().max(), "{play:?} {grief:?}");
        for row in NAMED.iter() {
            let p = PcsPoint::from(&row.pcs);
            assert!(p.playfulness() <= FULL_PLAYFULNESS + 1e-6, "{}", row.id);
            assert_eq!(p.reversed().playfulness(), p.playfulness(), "{}", row.id);
        }
    }

    #[test]
    fn polarity_turns_the_evaluation_and_leaves_the_intensity() {
        let point = |id| PcsPoint::from(&named(index_of(id).unwrap()).unwrap().pcs);
        let own = [
            point("play_childlike_energy"),
            point("grief_private_weight"),
        ];
        let p = ObserverProfile::from_points(point("witness_present").unevaluated(), &own, &own)
            .unwrap();
        let joy = Observed::new([0.8, 0.0]);
        let at = |polarity| p.experience_as(&joy, 0.3, polarity);
        let (meant, open, turned) = (at(1.0), at(0.0), at(-1.0));
        assert_eq!(meant, p.experience(&joy, 0.3));
        assert!(meant.evaluation() > 0.3);
        assert!(open.evaluation().abs() < 1e-5);
        assert!((turned.evaluation() + meant.evaluation()).abs() < 1e-5);
        assert_eq!(turned.axes()[1], meant.axes()[1], "arousal");
        assert_eq!(turned.axes()[5], meant.axes()[5], "tension");
        assert_eq!(at(f32::NAN), open);
        assert_eq!(at(-7.0), turned);
        // Less of it reads as joy once it is not meant that way.
        let joy_shown = |s| p.express(&s).shown.channels()[0];
        assert!(joy_shown(turned) < 0.6 * joy_shown(meant));
    }

    #[test]
    fn layers_felt_at_once_stay_apart_and_show_together() {
        let run = |layer: &Layer<5>| {
            let mut l = MirrorLoop::new(profile(), 0.3, 1.2).unwrap();
            for _ in 0..(20 * 24) {
                l.step_layer(layer, 0.3, 1.0 / 24.0);
            }
            l
        };
        let seen = |channel, polarity| Layer::Seen {
            observed: one(channel, 0.4),
            polarity,
        };
        let (kind, unkind) = (run(&seen(0, 1.0)), run(&seen(0, -1.0)));
        // Opposites: added into one state their evaluation would be gone.
        let from_white = |l: MirrorLoop<5>| l.state().evaluation() - profile().white().evaluation();
        let (good, bad) = (from_white(kind), from_white(unkind));
        assert!(good > 0.0 && bad < 0.0, "{good} {bad}");
        assert!((good + bad).abs() < 0.2 * good, "{good} {bad}");

        let sad = run(&seen(1, 1.0)).expression().shown;
        let glad = kind.expression().shown;
        let both = glad.beside(&sad);
        assert_eq!(
            both.channels()[0],
            glad.channels()[0].max(sad.channels()[0])
        );
        assert!(both.channels()[0] > 0.15 && both.channels()[1] > 0.15);
        assert_eq!(both, sad.beside(&glad));
        assert_eq!(both.beside(&glad), both);

        // A named row that has a channel acts like that channel.
        let point = |id| PcsPoint::from(&named(index_of(id).unwrap()).unwrap().pcs);
        let grief = run(&Layer::Named {
            own: point("grief_private_weight"),
            witness: point("witness_suffering"),
            strength: 0.4,
        });
        let sad = run(&seen(1, 1.0)).state();
        for (a, b) in grief.state().axes().iter().zip(sad.axes()) {
            assert!((a - b).abs() < 1e-5);
        }
        let alone = profile().experience_layer(&seen(1, 1.0), 0.3);
        assert_eq!(alone, profile().experience(&one(1, 0.4), 0.3));
    }

    #[test]
    fn reversal_holds_for_every_value_an_evaluative_axis_accepts() {
        for (axis, neutral) in EVALUATIVE_AXES {
            for v in [-1.0, -0.6, -0.1, 0.0, 0.3, 0.5, 1.0] {
                let mut axes = [0.0; PCS_DIMS];
                for (a, n) in EVALUATIVE_AXES {
                    axes[a] = n;
                }
                axes[axis] = v;
                let p = PcsPoint::new(axes);
                let r = p.reversed();
                assert!(p.axes()[axis] >= 2.0 * neutral - 1.0);
                assert!((r.reversed().axes()[axis] - p.axes()[axis]).abs() < 1e-6);
                assert!((r.evaluation() + p.evaluation()).abs() < 1e-6, "{axis} {v}");
                assert_eq!(r.evaluation_i4(), -p.evaluation_i4(), "{axis} {v}");
            }
        }
    }

    #[test]
    fn a_turned_stimulus_does_not_latch_either() {
        for f in [0.0, 0.3, 0.9] {
            let mut l = MirrorLoop::new(profile(), f, 1.2).unwrap();
            for _ in 0..(30 * 24) {
                l.step_as(&one(0, 0.8), 0.3, -1.0, 1.0 / 24.0);
            }
            assert!(l.displacement() > 0.2, "f={f}");
            for _ in 0..(120 * 24) {
                l.step(&Observed::NONE, 0.3, 1.0 / 24.0);
            }
            assert!(l.displacement() < 1e-3, "f={f}: latched");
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
