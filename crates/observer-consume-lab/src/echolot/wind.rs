//! Twelve deterministic synthetic wind / flow / forcing fields with
//! model-defined ground-truth parcel velocities and ground-truth forcing or
//! delay graphs. Synthetic only; real weather and frozen weather acceptance
//! baselines are NOT touched here.

pub const WIND_W: usize = 32;
pub const WIND_H: usize = 32;
pub const WIND_FRAMES: usize = 40;
pub const N_STATIONS: usize = 8;
pub const STATIONS: [(usize, usize); N_STATIONS] = [
    (9, 10),
    (20, 11),
    (12, 17),
    (24, 17),
    (8, 24),
    (19, 25),
    (26, 24),
    (15, 6),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindCase {
    UniformTranslation = 1,
    RotatingVortex = 2,
    ExpandingVortex = 3,
    TranslatingAsymmetricCyclone = 4,
    TwoInteractingVortices = 5,
    LayeredShearFlow = 6,
    CommonDriverOscillation = 7,
    DelayedResponse = 8,
    HiddenForcing = 9,
    AbruptNonlinearRelease = 10,
    StandingWave = 11,
    /// The fields carry the noise; [`present_at_cell`] gives the missing cells.
    MissingAndNoisy = 12,
}

impl WindCase {
    pub const ALL: [WindCase; 12] = [
        WindCase::UniformTranslation,
        WindCase::RotatingVortex,
        WindCase::ExpandingVortex,
        WindCase::TranslatingAsymmetricCyclone,
        WindCase::TwoInteractingVortices,
        WindCase::LayeredShearFlow,
        WindCase::CommonDriverOscillation,
        WindCase::DelayedResponse,
        WindCase::HiddenForcing,
        WindCase::AbruptNonlinearRelease,
        WindCase::StandingWave,
        WindCase::MissingAndNoisy,
    ];
}

#[inline]
fn pdist(d: f64) -> f64 {
    (d + 16.0).rem_euclid(32.0) - 16.0
}

/// Periodic Gaussian on a 32x32 torus (minimum-image distance), so translating
/// and sheared structures remain in the domain indefinitely instead of leaving
/// a finite box and leaving empty frames.
#[inline]
fn g(dx: f64, dy: f64, s: f64) -> f64 {
    let wx = pdist(dx);
    let wy = pdist(dy);
    (-0.5 * (wx * wx + wy * wy) / (s * s)).exp()
}

/// Stationary spatial background pattern evaluated at back-traced coordinates.
fn base_pattern(px: f64, py: f64) -> f64 {
    1.6 * g(px - 12.0, py - 11.0, 3.2)
        + 1.2 * g(px - 21.0, py - 19.0, 2.8)
        + 0.8 * g(px - 16.0, py - 23.0, 2.4)
}

#[inline]
fn rot(x: f64, y: f64, ang: f64) -> (f64, f64) {
    (x * ang.cos() - y * ang.sin(), x * ang.sin() + y * ang.cos())
}

/// Deterministic hash-based noise in `[-1, 1)` (three-harmonic deterministic
/// function of integer cell and time — no RNG state stored).
fn cell_noise(x: usize, y: usize, t: usize) -> f64 {
    let h = (x as u64).wrapping_mul(73856093)
        ^ (y as u64).wrapping_mul(19349663)
        ^ (t as u64).wrapping_mul(83492791)
        ^ 0x9e3779b97f4a7c15;
    let z = h.wrapping_mul(0xbf58476d1ce4e5b9) ^ (h >> 27);
    let u = ((z >> 11) & ((1u64 << 53) - 1)) as f64 / (1u64 << 53) as f64;
    2.0 * u - 1.0
}

/// Forward parcel map from frame `t` to `t+1` for pure-transport cases (1..=6).
/// Returns `(x', y')` of a parcel currently at `(x, y)`. Returns `None` for
/// non-transport / source-driven cases (7..=12), whose physical transport
/// velocity is zero.
#[must_use]
pub fn forward_parcel(case: WindCase, x: f64, y: f64, t: usize) -> Option<(f64, f64)> {
    let cx = 16.0;
    let cy = 16.0;
    match case {
        WindCase::UniformTranslation => Some((x + 1.1, y + 0.6)),
        WindCase::RotatingVortex => {
            let om = 0.09;
            let (rx, ry) = rot(x - cx, y - cy, om);
            Some((cx + rx, cy + ry))
        }
        WindCase::ExpandingVortex => {
            let om = 0.07;
            let s = 1.022;
            let (rx, ry) = rot(x - cx, y - cy, om);
            Some((cx + s * rx, cy + s * ry))
        }
        WindCase::TranslatingAsymmetricCyclone => {
            let om = 0.11;
            let (ux, uy) = (0.7, 0.35);
            let ctx = cx + ux * t as f64;
            let cty = cy + uy * t as f64;
            let ctx1 = cx + ux * (t + 1) as f64;
            let cty1 = cy + uy * (t + 1) as f64;
            let (rx, ry) = rot(x - ctx, y - cty, om);
            Some((ctx1 + rx, cty1 + ry))
        }
        WindCase::TwoInteractingVortices => {
            // Model-composed effective parcel map near two counter-orbiting
            // vortices: proximity-weighted blend of each vortex's exact local
            // parcel map (documented as effective mixture velocity ground truth).
            let (c1x, c1y, c2x, c2y) = vortex_centers(t);
            let om1 = 0.14;
            let om2 = -0.12;
            let w1 = g(x - c1x, y - c1y, 6.0);
            let w2 = g(x - c2x, y - c2y, 6.0);
            let (nx1, ny1) = {
                let (rx, ry) = rot(x - c1x, y - c1y, om1);
                let (c1nx, c1ny) = vortex_center_a(t + 1);
                (c1nx + rx, c1ny + ry)
            };
            let (nx2, ny2) = {
                let (rx, ry) = rot(x - c2x, y - c2y, om2);
                let (c2nx, c2ny) = vortex_center_b(t + 1);
                (c2nx + rx, c2ny + ry)
            };
            let wsum = (w1 + w2).max(1e-12);
            Some(((w1 * nx1 + w2 * nx2) / wsum, (w1 * ny1 + w2 * ny2) / wsum))
        }
        WindCase::LayeredShearFlow => {
            let u = 0.4 + 0.09 * (y - 16.0);
            Some((x + u, y))
        }
        _ => None,
    }
}

fn vortex_center_a(t: usize) -> (f64, f64) {
    let a = 0.05 * t as f64;
    (16.0 + 5.5 * a.cos(), 16.0 + 3.0 * a.sin())
}

fn vortex_center_b(t: usize) -> (f64, f64) {
    let a = 0.05 * t as f64;
    (16.0 - 5.5 * a.cos(), 16.0 - 3.0 * a.sin())
}

fn vortex_centers(t: usize) -> (f64, f64, f64, f64) {
    let (ax, ay) = vortex_center_a(t);
    let (bx, by) = vortex_center_b(t);
    (ax, ay, bx, by)
}

/// Point-evaluated field `F(x, y, t)` (pure function of time and position).
#[must_use]
pub fn field_at(case: WindCase, x: f64, y: f64, t: usize) -> f64 {
    let cx = 16.0;
    let cy = 16.0;
    match case {
        WindCase::UniformTranslation => {
            let ux = 1.1 * t as f64;
            let uy = 0.6 * t as f64;
            base_pattern(x - ux, y - uy)
        }
        WindCase::RotatingVortex => {
            let (rx, ry) = rot(x - cx, y - cy, -0.09 * t as f64);
            base_pattern(cx + rx, cy + ry)
        }
        WindCase::ExpandingVortex => {
            let s = 1.022f64.powi(-(t as i32));
            let (rx, ry) = rot(x - cx, y - cy, -0.07 * t as f64);
            base_pattern(cx + s * rx, cy + s * ry)
        }
        WindCase::TranslatingAsymmetricCyclone => {
            let (ux, uy) = (0.7 * t as f64, 0.35 * t as f64);
            let ctx = cx + ux;
            let cty = cy + uy;
            // Swirl rotating around translating centre: rotate local vector by -om*t
            // then evaluate pattern anchored to initial centre.
            let (lx, ly) = rot(x - ctx, y - cty, -0.11 * t as f64);
            base_pattern(cx + lx, cy + ly)
        }
        WindCase::TwoInteractingVortices => {
            let (c1x, c1y) = vortex_center_a(t);
            let (c2x, c2y) = vortex_center_b(t);
            let (r1x, r1y) = rot(x - c1x, y - c1y, -0.14 * t as f64);
            let (r2x, r2y) = rot(x - c2x, y - c2y, 0.12 * t as f64);
            0.6 * (1.5 * g(r1x, r1y, 2.5) + 0.9 * g(r1x - 2.0, r1y + 1.0, 2.0))
                + 0.6 * (1.4 * g(r2x, r2y, 2.6) + 0.8 * g(r2x + 2.0, r2y - 1.0, 1.8))
                + 0.05 * g(x - cx, y - cy, 12.0)
        }
        WindCase::LayeredShearFlow => {
            let u = 0.4 + 0.09 * (y - 16.0);
            base_pattern(x - u * t as f64, y)
        }
        WindCase::CommonDriverOscillation => {
            let common = (0.45 * t as f64).sin();
            let mut acc = 0.0;
            for &(sx, sy) in &STATIONS {
                acc += 2.5 * g(x - sx as f64, y - sy as f64, 1.9);
            }
            0.15 * base_pattern(x, y) + common * acc
        }
        WindCase::DelayedResponse => {
            let (s0x, s0y) = STATIONS[0];
            let (s1x, s1y) = STATIONS[1];
            let src = (0.42 * t as f64).sin();
            let delayed = (0.42 * (t as f64 - 5.0)).sin();
            4.0 * src * g(x - s0x as f64, y - s0y as f64, 2.0)
                + 4.0 * delayed * g(x - s1x as f64, y - s1y as f64, 2.0)
                + 0.08 * base_pattern(x, y)
        }
        WindCase::HiddenForcing => {
            let hidden = (0.38 * t as f64 + 0.3).sin();
            let s1 = STATIONS[1];
            let s4 = STATIONS[4];
            let s6 = STATIONS[6];
            4.5 * (0.38 * (t as f64 - 3.0) + 0.3).sin() * g(x - s1.0 as f64, y - s1.1 as f64, 2.1)
                + 4.5
                    * (0.38 * (t as f64 - 6.0) + 0.3).sin()
                    * g(x - s4.0 as f64, y - s4.1 as f64, 2.1)
                + 4.5
                    * (0.38 * (t as f64 - 9.0) + 0.3).sin()
                    * g(x - s6.0 as f64, y - s6.1 as f64, 2.1)
                + 0.05 * hidden * g(x - 16.0, y - 16.0, 1.5)
        }
        WindCase::AbruptNonlinearRelease => {
            let (p, q) = release_state(t);
            let (sx, sy) = STATIONS[3];
            0.12 * p * g(x - sx as f64, y - sy as f64, 2.5)
                + 3.0 * q * g(x - (sx + 3) as f64, y - sy as f64, 3.2)
        }
        WindCase::StandingWave => {
            let spatial = (0.55 * (x - 16.0)).cos() * (0.45 * (y - 16.0)).cos();
            (0.6 * t as f64).cos() * spatial
        }
        WindCase::MissingAndNoisy => {
            // Clean transport + deterministic noise; missing mask applied
            // separately via `present_at_cell`.
            let clean = base_pattern(x - 0.9 * t as f64, y - 0.4 * t as f64);
            clean + 0.25 * cell_noise(x as usize, y as usize, t)
        }
    }
}

/// Deterministic reservoir pressure `p` and release pulse `q` for case 10.
/// Pre-registered constants (fixed before any scoring run).
pub fn release_state(t: usize) -> (f64, f64) {
    let mut p = 2.0f64;
    let mut q_out = 0.0f64;
    for step in 0..=t {
        let inflow = 1.35 + 0.25 * (0.3 * step as f64).sin();
        p = 0.93 * p + inflow;
        q_out = if p > 11.0 { 0.62 * p } else { 0.0 };
        p -= q_out;
    }
    (p, q_out)
}

/// Epistemic presence mask (true = observed) at cell `(x, y, t)`.
#[must_use]
pub fn present_at_cell(case: WindCase, x: usize, y: usize, t: usize) -> bool {
    if case != WindCase::MissingAndNoisy {
        return true;
    }
    let h = (x as u64).wrapping_mul(2685821657736338717)
        ^ (y as u64).wrapping_mul(1099511628211)
        ^ (t as u64).wrapping_mul(0x9e3779b97f4a7c15);
    !h.is_multiple_of(5)
}

/// [`present_at_cell`] for a whole frame of `WIND_W * WIND_H`.
pub fn generate_presence(case: WindCase, t: usize, out: &mut [bool]) {
    assert_eq!(out.len(), WIND_W * WIND_H);
    for (i, p) in out.iter_mut().enumerate() {
        *p = present_at_cell(case, i % WIND_W, i / WIND_W, t);
    }
}

/// Fill dense frame buffer of `WIND_W * WIND_H`.
pub fn generate_frame(case: WindCase, t: usize, out: &mut [f64]) {
    assert_eq!(out.len(), WIND_W * WIND_H);
    for y in 0..WIND_H {
        for x in 0..WIND_W {
            out[y * WIND_W + x] = field_at(case, x as f64, y as f64, t);
        }
    }
}

/// Displacement `(u, v)` of the parcel that ARRIVES at `(x, y)` in frame `t + 1`:
/// `(x, y) - p` with `forward_parcel(p) = (x, y)`. Block matching measures this
/// one, since it fixes the block in the current frame. It differs from
/// [`ground_truth_velocity`] wherever the flow is not uniform. Zero for
/// non-transport source-driven cases.
///
/// Valid 4 or more cells from the border, where the scores are taken. Nearer to
/// it the two-vortex map jumps, and some cells have no single origin.
#[must_use]
pub fn ground_truth_arrival_velocity(case: WindCase, x: f64, y: f64, t: usize) -> (f64, f64) {
    let (mut u, mut v) = ground_truth_velocity(case, x, y, t);
    // p = (x, y) - velocity(p); each map here moves less than it is displaced.
    for _ in 0..200 {
        let (nu, nv) = ground_truth_velocity(case, x - u, y - v, t);
        let step = (nu - u).abs().max((nv - v).abs());
        (u, v) = (nu, nv);
        if step < 1e-13 {
            break;
        }
    }
    (u, v)
}

/// Ground-truth one-frame displacement `(u, v)` of the parcel that LEAVES cell
/// `(x, y)` in frame `t` (velocity times dt=1). Zero for non-transport source-driven cases.
#[must_use]
pub fn ground_truth_velocity(case: WindCase, x: f64, y: f64, t: usize) -> (f64, f64) {
    if case == WindCase::MissingAndNoisy {
        return (0.9, 0.4);
    }
    match forward_parcel(case, x, y, t) {
        Some((nx, ny)) => (nx - x, ny - y),
        None => (0.0, 0.0),
    }
}

/// Point signal at station `s` and time `t` (for lagged coherence). Missing
/// observations are signalled via the companion `present` mask, never by NaN.
#[must_use]
pub fn station_value(case: WindCase, s: usize, t: usize) -> f64 {
    let (sx, sy) = STATIONS[s];
    field_at(case, sx as f64, sy as f64, t)
}

/// Ground-truth directed forcing/delay edges among observed stations and
/// expected positive lags (in samples, `j` responds after `i`).
/// Cases 1..=6 and 10..=12 return `None` for causal-graph ground truth (pure
/// transport or undefined exogenous graph — causal precision/recall NOT
/// scored on undefined graphs). Cases 7 and 9 have an EMPTY observed causal
/// edge set (common / hidden driver, not edges among observed stations).
pub fn forcing_ground_truth(case: WindCase) -> Option<&'static [(usize, usize, i32)]> {
    match case {
        WindCase::DelayedResponse => Some(&[(0, 1, 5)]),
        WindCase::CommonDriverOscillation | WindCase::HiddenForcing => Some(&[]),
        _ => None,
    }
}

/// Small deterministic PRNG (SplitMix64) for test/benchmark shuffles.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) & ((1u64 << 53) - 1)) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_missing_case_hides_cells_and_always_the_same_ones() {
        let mask = |case| -> Vec<bool> {
            (0..WIND_W * WIND_H * 4)
                .map(|i| {
                    present_at_cell(case, i % WIND_W, i / WIND_W % WIND_H, i / (WIND_W * WIND_H))
                })
                .collect()
        };
        let m = mask(WindCase::MissingAndNoisy);
        assert_eq!(m, mask(WindCase::MissingAndNoisy));
        let missing = m.iter().filter(|&&p| !p).count();
        assert!(
            (m.len() / 8..m.len() / 3).contains(&missing),
            "{missing} of {}",
            m.len()
        );
        assert!(mask(WindCase::StandingWave).iter().all(|&p| p));
    }

    #[test]
    fn arrival_velocity_inverts_the_parcel_map() {
        for case in WindCase::ALL {
            for t in [0, 7, WIND_FRAMES - 2] {
                for (x, y) in
                    (4..WIND_H - 4).flat_map(|y| (4..WIND_W - 4).map(move |x| (x as f64, y as f64)))
                {
                    let (u, v) = ground_truth_arrival_velocity(case, x, y, t);
                    let Some((fx, fy)) = forward_parcel(case, x - u, y - v, t) else {
                        assert_eq!((u, v), ground_truth_velocity(case, x, y, t));
                        continue;
                    };
                    assert!((fx - x).hypot(fy - y) < 1e-10, "{case:?} t={t} ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn arrival_and_departure_differ_for_a_rotation() {
        // The parcel that arrives at (24, 16) came from below it, turning about (16, 16).
        let (u, v) = ground_truth_arrival_velocity(WindCase::RotatingVortex, 24.0, 16.0, 0);
        let (dx, dy) = (8.0 * (1.0 - 0.09f64.cos()), 8.0 * 0.09f64.sin());
        assert!((u - dx).abs() < 1e-12 && (v - dy).abs() < 1e-12, "{u} {v}");
        let (lu, _) = ground_truth_velocity(WindCase::RotatingVortex, 24.0, 16.0, 0);
        assert!((lu + dx).abs() < 1e-12);
        let same = ground_truth_arrival_velocity(WindCase::UniformTranslation, 3.0, 4.0, 5);
        assert!((same.0 - 1.1).abs() < 1e-12 && (same.1 - 0.6).abs() < 1e-12);
    }
}
