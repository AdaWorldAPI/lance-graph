//! Phase-probe numerics: 17 semantic intervention angles `phi_k = 2*pi*k/17`
//! kept separate from physical tile width 16, arms A-F responses, and
//! first/mixed-second susceptibilities validated against exact dual-number
//! analytic derivatives.

use std::f64::consts::TAU;

/// Number of semantic phase worlds (`k = 0..17`, including reference angle 0).
pub const SEMANTIC_PHASE_WORLDS: usize = 17;
/// Physical SIMD/tile batch width — independent of semantic world count.
pub const PHYSICAL_TILE_WIDTH: usize = 16;

/// Fill `out` with `phi_k = 2*pi*k/17`, `k = 0..=16`.
pub fn phase_probe_angles(out: &mut [f64; SEMANTIC_PHASE_WORLDS]) {
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = TAU * (k as f64) / 17.0;
    }
}

/// Numeric trait shared by plain `f64` evaluation and exact forward-mode
/// second-order dual numbers (`D2`), so the ground-truth derivative oracle and
/// finite-difference model evaluate the IDENTICAL expression tree.
pub trait FieldNum: Copy {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn scale(self, c: f64) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
}

impl FieldNum for f64 {
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn sub(self, o: Self) -> Self {
        self - o
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn scale(self, c: f64) -> Self {
        self * c
    }
    fn sin(self) -> Self {
        self.sin()
    }
    fn cos(self) -> Self {
        self.cos()
    }
}

/// Second-order forward dual number over 4 independent variables.
#[derive(Clone, Copy, Debug)]
pub struct D2 {
    pub v: f64,
    pub g: [f64; 4],
    pub h: [[f64; 4]; 4],
}

impl D2 {
    pub fn var(v: f64, idx: usize) -> Self {
        let mut g = [0.0; 4];
        g[idx] = 1.0;
        Self {
            v,
            g,
            h: [[0.0; 4]; 4],
        }
    }

    pub fn constant(v: f64) -> Self {
        Self {
            v,
            g: [0.0; 4],
            h: [[0.0; 4]; 4],
        }
    }

    fn chain_unary(self, f: f64, df: f64, d2f: f64) -> Self {
        let mut g = [0.0; 4];
        let mut h = [[0.0; 4]; 4];
        for i in 0..4 {
            g[i] = df * self.g[i];
            for j in 0..4 {
                h[i][j] = df * self.h[i][j] + d2f * self.g[i] * self.g[j];
            }
        }
        Self { v: f, g, h }
    }
}

impl FieldNum for D2 {
    fn add(self, o: Self) -> Self {
        let mut h = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                h[i][j] = self.h[i][j] + o.h[i][j];
            }
        }
        Self {
            v: self.v + o.v,
            g: std::array::from_fn(|i| self.g[i] + o.g[i]),
            h,
        }
    }

    fn sub(self, o: Self) -> Self {
        let mut h = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                h[i][j] = self.h[i][j] - o.h[i][j];
            }
        }
        Self {
            v: self.v - o.v,
            g: std::array::from_fn(|i| self.g[i] - o.g[i]),
            h,
        }
    }

    fn mul(self, o: Self) -> Self {
        let mut h = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                h[i][j] = self.h[i][j] * o.v
                    + self.g[i] * o.g[j]
                    + self.g[j] * o.g[i]
                    + self.v * o.h[i][j];
            }
        }
        Self {
            v: self.v * o.v,
            g: std::array::from_fn(|i| self.g[i] * o.v + self.v * o.g[i]),
            h,
        }
    }

    fn scale(self, c: f64) -> Self {
        self.mul(D2::constant(c))
    }

    fn sin(self) -> Self {
        self.chain_unary(self.v.sin(), self.v.cos(), -self.v.sin())
    }

    fn cos(self) -> Self {
        self.chain_unary(self.v.cos(), -self.v.sin(), -self.v.cos())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    CoupledOscillators,
    QuadratureNull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeSpace {
    Phase,
    Amplitude,
}

/// Generic 2-output readout over 4 participant amplitudes and 4 phases.
pub fn readout_generic<N: FieldNum>(kind: ModelKind, a: &[N; 4], p: &[N; 4]) -> [N; 2] {
    match kind {
        ModelKind::CoupledOscillators => {
            // O0 = a0*a1*cos(p0-p1) + 0.7*a2*sin(p2) + 0.3*a3^2
            // O1 = 0.8*a0*a2*cos(p0+p2) + a1*sin(1.3*p1)
            let o0 = a[0]
                .mul(a[1])
                .mul(p[0].sub(p[1]).cos())
                .add(a[2].mul(p[2].sin()).scale(0.7))
                .add(a[3].mul(a[3]).scale(0.3));
            let o1 = a[0]
                .mul(a[2])
                .mul(p[0].add(p[2]).cos())
                .scale(0.8)
                .add(a[1].mul(p[1].scale(1.3).sin()));
            [o0, o1]
        }
        ModelKind::QuadratureNull => {
            let o0 = a[0].mul(a[1]).mul(p[0].sub(p[1]).cos());
            [o0, a[0].add(a[1])]
        }
    }
}

#[must_use]
pub fn eval_model(kind: ModelKind, amps: &[f64; 4], phases: &[f64; 4]) -> [f64; 2] {
    readout_generic::<f64>(kind, amps, phases)
}

/// Exact analytic `(O_j, first dO_j/dx_i, second d^2 O_j/dx_i dx_k)` via dual
/// numbers; `x` is phases (with fixed amps) or amplitudes (with fixed phases).
pub type Jet2x4 = ([f64; 2], [[f64; 4]; 2], [[[f64; 4]; 4]; 2]);

pub fn analytic_jet(
    kind: ModelKind,
    amps: &[f64; 4],
    phases: &[f64; 4],
    space: ProbeSpace,
) -> Jet2x4 {
    let (xa, xp) = match space {
        ProbeSpace::Phase => (
            amps.map(D2::constant),
            std::array::from_fn(|i| D2::var(phases[i], i)),
        ),
        ProbeSpace::Amplitude => (
            std::array::from_fn(|i| D2::var(amps[i], i)),
            phases.map(D2::constant),
        ),
    };
    let out = readout_generic(kind, &xa, &xp);
    let vals = [out[0].v, out[1].v];
    let mut first = [[0.0; 4]; 2];
    let mut second = [[[0.0; 4]; 4]; 2];
    for j in 0..2 {
        first[j] = out[j].g;
        second[j] = out[j].h;
    }
    (vals, first, second)
}

/// Circular central finite-difference first derivative at step `h` (rad).
pub fn chi_first_fd(
    kind: ModelKind,
    amps: &[f64; 4],
    phases: &[f64; 4],
    space: ProbeSpace,
    i: usize,
    h: f64,
    out: &mut [f64; 2],
) {
    let mut a_plus = *amps;
    let mut a_minus = *amps;
    let mut p_plus = *phases;
    let mut p_minus = *phases;
    match space {
        ProbeSpace::Phase => {
            p_plus[i] += h;
            p_minus[i] -= h;
        }
        ProbeSpace::Amplitude => {
            a_plus[i] += h;
            a_minus[i] -= h;
        }
    }
    let op = eval_model(kind, &a_plus, &p_plus);
    let om = eval_model(kind, &a_minus, &p_minus);
    out[0] = (op[0] - om[0]) / (2.0 * h);
    out[1] = (op[1] - om[1]) / (2.0 * h);
}

/// Four-point mixed second finite difference `d^2 O / d x_i d x_j`.
#[allow(clippy::too_many_arguments)]
pub fn chi_mixed_fd(
    kind: ModelKind,
    amps: &[f64; 4],
    phases: &[f64; 4],
    space: ProbeSpace,
    i: usize,
    j: usize,
    h: f64,
    out: &mut [f64; 2],
) {
    let mut vals = [[0.0; 2]; 4];
    let signs = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
    for (s_idx, &(si, sj)) in signs.iter().enumerate() {
        let mut a = *amps;
        let mut p = *phases;
        let target_i = match space {
            ProbeSpace::Phase => &mut p,
            ProbeSpace::Amplitude => &mut a,
        };
        target_i[i] += si * h;
        target_i[j] += sj * h;
        vals[s_idx] = eval_model(kind, &a, &p);
    }
    for r in 0..2 {
        out[r] = (vals[0][r] - vals[1][r] - vals[2][r] + vals[3][r]) / (4.0 * h * h);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeArm {
    PassiveObservation,
    TemporalPrediction,
    BooleanRemoval,
    AmplitudePerturbation,
    PhasePerturbation,
    CombinedAmplitudePhase,
}

/// Return `(O_arm - O_base)` for arms A-F on participant `cause`.
/// `temporal_omega` is the per-unit-time phase drift for arm B (`dt = 1`).
#[allow(clippy::too_many_arguments)]
pub fn arm_delta(
    kind: ModelKind,
    amps: &[f64; 4],
    phases: &[f64; 4],
    cause: usize,
    arm: ProbeArm,
    delta_amp_frac: f64,
    delta_phi: f64,
    temporal_omega: &[f64; 4],
) -> [f64; 2] {
    let base = eval_model(kind, amps, phases);
    let mut a = *amps;
    let mut p = *phases;
    match arm {
        ProbeArm::PassiveObservation => return [0.0, 0.0],
        ProbeArm::TemporalPrediction => {
            for i in 0..4 {
                p[i] += temporal_omega[i];
            }
        }
        ProbeArm::BooleanRemoval => a[cause] = 0.0,
        ProbeArm::AmplitudePerturbation => a[cause] *= 1.0 + delta_amp_frac,
        ProbeArm::PhasePerturbation => p[cause] += delta_phi,
        ProbeArm::CombinedAmplitudePhase => {
            a[cause] *= 1.0 + delta_amp_frac;
            p[cause] += delta_phi;
        }
    }
    let pert = eval_model(kind, &a, &p);
    [pert[0] - base[0], pert[1] - base[1]]
}

/// Evaluate a shared-reference phase-modulated field on 16 physical lanes in
/// one logical batch, plus a 17th tail lane, reusing `shared_ref` computed ONCE
/// (never per world). Semantic world count is always 17 regardless of any
/// tile padding; caller scratch is fixed arrays on the stack (`[f64; 16]`).
///
/// Returns the number of logical batches, always 2. `delta_fn` itself is called
/// once per world, 17 times; this does not show a vectorized kernel.
pub fn phase_sweep_16_plus_1<F: Fn(f64) -> f64>(
    shared_ref: f64,
    delta_fn: F,
    lane_out: &mut [f64; SEMANTIC_PHASE_WORLDS],
) -> usize {
    let angles = {
        let mut a = [0.0f64; SEMANTIC_PHASE_WORLDS];
        phase_probe_angles(&mut a);
        a
    };
    // Batch pass of PHYSICAL_TILE_WIDTH lanes (only 1 shared_ref read).
    let mut batch = [0.0f64; PHYSICAL_TILE_WIDTH];
    for (i, slot) in batch.iter_mut().enumerate() {
        *slot = angles[i];
    }
    let mut batches = 0usize;
    for lane in 0..PHYSICAL_TILE_WIDTH {
        lane_out[lane] = shared_ref + delta_fn(batch[lane]);
    }
    batches += 1;
    // Remainder world 16 handled without padding semantic worlds to 32.
    lane_out[PHYSICAL_TILE_WIDTH] = shared_ref + delta_fn(angles[PHYSICAL_TILE_WIDTH]);
    batches += 1;
    batches
}

/// Baseline-centred additive control `H(w) = g(b) + sum_{i in w} [g(b + r_i) - g(b)]`
/// over 4 binary causes (`w` in 0..16) with precomputed single-cause responses
/// `single_delta[i] = g(b + r_i) - g(b)`. Compare `H(w)` against joint `g(w)`
/// (`joint_out` precomputed per subset by the caller's nonlinear oracle) and
/// count mismatches above `tol`.
pub fn baseline_centered_mismatches(
    base_out: f64,
    single_delta: &[f64; 4],
    joint_out: &[f64; 16],
    tol: f64,
) -> usize {
    let mut mismatches = 0usize;
    for (w, &joint) in joint_out.iter().enumerate() {
        let mut h = base_out;
        for (i, &sd) in single_delta.iter().enumerate() {
            if (w >> i) & 1 == 1 {
                h += sd;
            }
        }
        if (h - joint).abs() > tol {
            mismatches += 1;
        }
    }
    mismatches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_reports_two_batches_and_calls_the_kernel_per_world() {
        let calls = std::cell::Cell::new(0);
        let mut out = [0.0; SEMANTIC_PHASE_WORLDS];
        let batches = phase_sweep_16_plus_1(
            1.0,
            |p| {
                calls.set(calls.get() + 1);
                p
            },
            &mut out,
        );
        assert_eq!((batches, calls.get()), (2, SEMANTIC_PHASE_WORLDS));
        let mut angles = [0.0; SEMANTIC_PHASE_WORLDS];
        phase_probe_angles(&mut angles);
        assert_eq!(out, angles.map(|a| 1.0 + a));
    }
}
