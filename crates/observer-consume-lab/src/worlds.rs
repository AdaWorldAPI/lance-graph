#![allow(clippy::needless_range_loop)] // explicit (row, world) column indexing mirrors limb layout
//! Worlds16: two independent execution modes (E).
//! Mode 1: physical columns carry COMPLETE world states (exact base-256 limbs).
//! Mode 2: physical columns carry INDEPENDENT basis causes under common
//!         linear propagation; nonlinear observation only at the boundary.

pub const WORLDS: usize = 16;
pub const SUBSETS: usize = 1 << WORLDS;

/// Per-world sorted unique `(row, col, summed_delta)` lists.
pub type MergedEdits = [Vec<(usize, usize, i32)>; WORLDS];

// ---------------------------------------------------------------------------
// Mode 1: complete worlds in columns, exact base-256 two's-complement limbs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edit {
    pub row: usize,
    pub col: usize,
    pub delta: i32,
    pub world_mask: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimbRefusal {
    DuplicateUnmergedEdit {
        world: usize,
        row: usize,
        col: usize,
    },
    MultiplicityOutOfByte {
        world: usize,
        row: usize,
        col: usize,
        value: i64,
    },
    DigitSumOverflowI32 {
        world: usize,
        row: usize,
    },
    DigitCapacity {
        needed: usize,
        held: usize,
    },
    TotalBoundExceeded,
    MergedDeltaOverflow {
        world: usize,
        row: usize,
        col: usize,
        value: i64,
    },
}

/// Merge edits that meet on the same (row, col) of the same world.
/// Returns per-world sorted unique `(row, col, summed_delta)` lists.
pub fn merge_world_edits(n: usize, edits: &[Edit]) -> Result<MergedEdits, LimbRefusal> {
    let mut per_world: [Vec<(usize, usize, i64)>; WORLDS] = Default::default();
    for e in edits {
        for q in 0..WORLDS {
            if e.world_mask & (1 << q) != 0 {
                per_world[q].push((e.row, e.col, i64::from(e.delta)));
            }
        }
    }
    let _ = n;
    let mut out: [Vec<(usize, usize, i32)>; WORLDS] = Default::default();
    for (q, list) in per_world.iter_mut().enumerate() {
        list.sort_unstable_by_key(|&(r, c, _)| (r, c));
        let mut merged64: Vec<(usize, usize, i64)> = Vec::with_capacity(list.len());
        for (r, c, d) in list.drain(..) {
            if let Some(last) = merged64.last_mut() {
                if last.0 == r && last.1 == c {
                    last.2 += d; // i64 cannot overflow for any Vec-length sum of i32 deltas
                    continue;
                }
            }
            merged64.push((r, c, d));
        }
        for (r, c, sum) in merged64 {
            let narrowed = i32::try_from(sum).map_err(|_| LimbRefusal::MergedDeltaOverflow {
                world: q,
                row: r,
                col: c,
                value: sum,
            })?;
            out[q].push((r, c, narrowed));
        }
    }
    Ok(out)
}

/// Digit limbs needed to represent `ub`, matching `worlds.c` `need()`.
fn needed_limbs(ub: i128) -> usize {
    if ub <= 127 {
        return 1;
    }
    let mut l = 1usize;
    let mut c: i128 = 127;
    while c < ub {
        c = c * 256 + 127;
        l += 1;
    }
    l
}

/// `admit()` + `fit()`: verifies merged world cells stay within 0..=255,
/// bounds digit sums well inside i32 accumulators, and checks limb capacity
/// and the <2^62 total bound BEFORE any hop runs.
pub fn admit_worlds(
    base: &[u8],
    n: usize,
    per_world: &[Vec<(usize, usize, i32)>; WORLDS],
    limbs_held: usize,
    current_ub: i128,
) -> Result<i128, LimbRefusal> {
    let mut max_abs_row = 0i128;
    for q in 0..WORLDS {
        // Refuse duplicate source-event coordinate entries anywhere in the edit
        // list, including NON-ADJACENT duplicates. This is distinct from repeated
        // ordinal addressing in a borrowed `positions` bag (which folds legally
        // by occurrence): here two separate delta entries on the same (row, col)
        // passed unmerged to admit_worlds must either be deliberately combined
        // via merge_world_edits first or refused as unverified double-application.
        let mut coord_keys: Vec<(usize, usize)> =
            per_world[q].iter().map(|&(r, c, _)| (r, c)).collect();
        coord_keys.sort_unstable();
        if let Some(pair) = coord_keys.windows(2).find(|w| w[0] == w[1]) {
            return Err(LimbRefusal::DuplicateUnmergedEdit {
                world: q,
                row: pair[0].0,
                col: pair[0].1,
            });
        }
        let mut dmat = vec![0i64; n * n];
        for &(r, c, d) in &per_world[q] {
            dmat[r * n + c] += i64::from(d);
        }
        for t in 0..n {
            let mut row_sum = 0i128;
            for j in 0..n {
                let v = i64::from(base[t * n + j]) + dmat[t * n + j];
                if !(0..=255).contains(&v) {
                    return Err(LimbRefusal::MultiplicityOutOfByte {
                        world: q,
                        row: t,
                        col: j,
                        value: v,
                    });
                }
                row_sum += v as i128;
            }
            max_abs_row = max_abs_row.max(row_sum);
            // Digit-sum plane bound (worlds.c admit()): conservative row*255 headroom.
            let plane_bound = row_sum * 255 + 1;
            if plane_bound > (i32::MAX as i128) / 2 {
                return Err(LimbRefusal::DigitSumOverflowI32 { world: q, row: t });
            }
        }
    }
    let ub_next = current_ub * max_abs_row.max(1);
    if ub_next >= (1i128 << 62) {
        return Err(LimbRefusal::TotalBoundExceeded);
    }
    let need = needed_limbs(ub_next);
    if need > limbs_held {
        return Err(LimbRefusal::DigitCapacity {
            needed: need,
            held: limbs_held,
        });
    }
    Ok(ub_next)
}

/// One Mode-1 hop over 16 complete world state columns.
/// Layout: `state_planes[p][row * 16 + q]` = limb `p` of state element (row, world q).
/// `skip_d_on_hop0` is a negative-control switch; production path passes `false`.
#[allow(clippy::too_many_arguments)]
pub fn mode1_hop(
    base: &[u8],
    n: usize,
    per_world: &[Vec<(usize, usize, i32)>; WORLDS],
    state_planes: &mut Vec<Vec<u8>>,
    limbs_held: usize,
    hop_index: usize,
    skip_d_on_hop0: bool,
) -> Result<(), LimbRefusal> {
    let cur_l = state_planes.len();
    // Partial digit sums per plane (i64 accumulation, checked against admit() i32 bounds).
    let mut sums: Vec<Vec<i64>> = (0..cur_l).map(|_| vec![0i64; n * WORLDS]).collect();
    for q in 0..WORLDS {
        for t in 0..n {
            for j in 0..n {
                let a = i64::from(base[t * n + j]);
                if a == 0 {
                    continue;
                }
                for p in 0..cur_l {
                    sums[p][t * WORLDS + q] += a * i64::from(state_planes[p][j * WORLDS + q]);
                }
            }
        }
        if !(skip_d_on_hop0 && hop_index == 0) {
            for &(r, c, d) in &per_world[q] {
                if d == 0 {
                    continue;
                }
                for p in 0..cur_l {
                    // D[q] applied to digit sums BEFORE carry at every hop.
                    sums[p][r * WORLDS + q] +=
                        i64::from(d) * i64::from(state_planes[p][c * WORLDS + q]);
                }
            }
        }
    }
    let mut carry = vec![0i64; n * WORLDS];
    for p in 0..cur_l {
        for idx in 0..n * WORLDS {
            let x = sums[p][idx] + carry[idx];
            let digit = x.rem_euclid(256) as u8;
            carry[idx] = x.div_euclid(256);
            state_planes[p][idx] = digit;
        }
    }
    // Emit EVERY remaining carry limb (not just its lowest byte), bounded by limbs_held.
    let mut p = cur_l;
    while carry.iter().any(|&c| c != 0) && p < limbs_held {
        let mut next_carry = vec![0i64; n * WORLDS];
        let mut plane = vec![0u8; n * WORLDS];
        for idx in 0..n * WORLDS {
            plane[idx] = carry[idx].rem_euclid(256) as u8;
            next_carry[idx] = carry[idx].div_euclid(256);
        }
        state_planes.push(plane);
        carry = next_carry;
        p += 1;
    }
    if carry.iter().any(|&c| c != 0) {
        return Err(LimbRefusal::DigitCapacity {
            needed: p + 1,
            held: limbs_held,
        });
    }
    Ok(())
}

/// Independent plain-i64 oracle for world `q` over 4 hops, sharing no limb code.
pub fn mode1_oracle_column(
    base: &[u8],
    n: usize,
    per_world: &[Vec<(usize, usize, i32)>; WORLDS],
    q: usize,
    init: &[i64],
    hops: usize,
) -> Vec<Vec<i64>> {
    let mut m = vec![0i64; n * n];
    for t in 0..n {
        for j in 0..n {
            m[t * n + j] = i64::from(base[t * n + j]);
        }
    }
    for &(r, c, d) in &per_world[q] {
        m[r * n + c] += i64::from(d);
    }
    let mut out = Vec::with_capacity(hops + 1);
    let mut cur = init.to_vec();
    out.push(cur.clone());
    for _ in 0..hops {
        let mut nxt = vec![0i64; n];
        for t in 0..n {
            let mut s = 0i64;
            for j in 0..n {
                s = s
                    .checked_add(m[t * n + j] * cur[j])
                    .expect("oracle overflow");
            }
            nxt[t] = s;
        }
        cur = nxt;
        out.push(cur.clone());
    }
    out
}

// ---------------------------------------------------------------------------
// Mode 2: 16 basis causes under common linear propagation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BasisCauses {
    pub n: usize,
    pub hops: usize,
    /// Matrix `A` row-major `i64`, constant across worlds (common propagation).
    pub a: Vec<i64>,
    pub base_x0: Vec<i64>,
    /// Impulse vector for cause m and the hop it is injected at (0..hops).
    pub impulse: Vec<Vec<i64>>,
    pub impulse_hop: Vec<usize>,
    pub obs: Vec<i64>,
    /// Linear consumer baseline b and basis responses r[0..16].
    pub baseline: i64,
    pub responses: [i64; WORLDS],
}

impl BasisCauses {
    /// Prepare 16 basis columns through the common linear propagation A.
    /// Returns (prepared basis, state-vector matrix-multiplication count).
    pub fn prepare(
        n: usize,
        hops: usize,
        a: Vec<i64>,
        base_x0: Vec<i64>,
        impulse: Vec<Vec<i64>>,
        impulse_hop: Vec<usize>,
        obs: Vec<i64>,
    ) -> Self {
        // Baseline state trajectory and 16 basis trajectories (16 columns × n entries).
        let mut x_base = base_x0.clone();
        let mut basis = vec![vec![0i64; n * WORLDS]; hops + 1];
        for h in 0..hops {
            let mut next_cols = vec![0i64; n * WORLDS];
            for m in 0..WORLDS {
                for r in 0..n {
                    let mut acc = 0i64;
                    for j in 0..n {
                        acc += a[r * n + j] * basis[h][j * WORLDS + m];
                    }
                    if impulse_hop[m] == h {
                        acc += impulse[m][r];
                    }
                    next_cols[r * WORLDS + m] = acc;
                }
            }
            basis[h + 1] = next_cols;
            x_base = mat_vec(&a, n, &x_base);
        }
        let baseline = dot(&obs, &x_base);
        let mut responses = [0i64; WORLDS];
        for m in 0..WORLDS {
            let col: Vec<i64> = (0..n).map(|r| basis[hops][r * WORLDS + m]).collect();
            responses[m] = dot(&obs, &col);
        }
        Self {
            n,
            hops,
            a,
            base_x0,
            impulse,
            impulse_hop,
            obs,
            baseline,
            responses,
        }
    }

    /// Combined pre-activation z(w) for subset mask w: linear in causes.
    #[inline]
    pub fn combine(&self, w: u16) -> i64 {
        let mut z = self.baseline;
        let mut bits = w;
        while bits != 0 {
            let m = bits.trailing_zeros() as usize;
            z += self.responses[m];
            bits &= bits - 1;
        }
        z
    }

    /// Nonlinear observation applied ONLY after combination at boundary.
    #[inline]
    pub fn observe(&self, w: u16, g: impl Fn(i64) -> i64) -> i64 {
        g(self.combine(w))
    }

    /// Table of combined z(w) for all 65,536 subsets via low-bit recurrence.
    pub fn combine_all_table(&self, out: &mut [i64; SUBSETS]) {
        out[0] = self.baseline;
        for w in 1..SUBSETS {
            let u = w as u32;
            let lsb = u.trailing_zeros() as usize;
            out[w] = out[w ^ (1 << lsb)] + self.responses[lsb];
        }
    }

    /// Independent scalar per-world propagation with NO basis decomposition.
    /// Also supports nonlinearity inside the loop (`in_loop_relu`) and per-world
    /// matrix deltas (`world_deltas`, shape [WORLDS][n*n] optional) for
    /// invalidation witnesses.
    pub fn oracle_world(
        &self,
        w: u16,
        in_loop_relu: bool,
        world_delta_m: Option<&Vec<i64>>,
    ) -> i64 {
        let mut x = self.base_x0.clone();
        for h in 0..self.hops {
            let mut m = self.a.clone();
            if let Some(dm) = world_delta_m {
                for k in 0..self.n * self.n {
                    m[k] += dm[k];
                }
            }
            let mut nxt = vec![0i64; self.n];
            for r in 0..self.n {
                let mut s = 0i64;
                for j in 0..self.n {
                    s += m[r * self.n + j] * x[j];
                }
                nxt[r] = s;
            }
            for m_idx in 0..WORLDS {
                if w & (1 << m_idx) != 0 && self.impulse_hop[m_idx] == h {
                    for r in 0..self.n {
                        nxt[r] += self.impulse[m_idx][r];
                    }
                }
            }
            if in_loop_relu {
                for r in 0..self.n {
                    if nxt[r] < 0 {
                        nxt[r] = 0;
                    }
                }
            }
            x = nxt;
        }
        dot(&self.obs, &x)
    }
}

pub fn dot(a: &[i64], b: &[i64]) -> i64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn mat_vec(a: &[i64], n: usize, x: &[i64]) -> Vec<i64> {
    let mut out = vec![0i64; n];
    for r in 0..n {
        let mut s = 0i64;
        for j in 0..n {
            s += a[r * n + j] * x[j];
        }
        out[r] = s;
    }
    out
}

/// Nonlinear boundary functions used in tests (integer-exact).
pub fn relu_threshold(z: i64) -> i64 {
    // ReLU above threshold 30 with integer slope 1, else 0.
    if z > 30 {
        z - 30
    } else {
        0
    }
}

/// Saturating nonlinearity (clip to [0, 120] after shift).
pub fn saturate(z: i64) -> i64 {
    z.saturating_add(50).clamp(0, 120)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn saturate_prevents_overflow_at_i64_extremes_and_clip_boundaries() {
        assert_eq!(saturate(i64::MIN), 0);
        assert_eq!(saturate(i64::MAX), 120);
        assert_eq!(saturate(i64::MIN + 100), 0);
        assert_eq!(saturate(i64::MAX - 100), 120);
        assert_eq!(saturate(-51), 0);
        assert_eq!(saturate(-50), 0);
        assert_eq!(saturate(-49), 1);
        assert_eq!(saturate(69), 119);
        assert_eq!(saturate(70), 120);
        assert_eq!(saturate(71), 120);
    }

    #[test]
    fn relu_threshold_literal_boundaries_are_non_identity() {
        assert_eq!(relu_threshold(i64::MIN), 0);
        assert_eq!(relu_threshold(-5), 0);
        assert_eq!(relu_threshold(29), 0);
        assert_eq!(relu_threshold(30), 0);
        assert_eq!(relu_threshold(31), 1);
        assert_eq!(relu_threshold(45), 15);
    }

    #[test]
    fn nonadjacent_duplicate_source_events_refused_unlike_bag_positions() {
        let base = [0u8; 4];
        let mut per_world: [Vec<(usize, usize, i32)>; WORLDS] = Default::default();
        // Non-adjacent duplicate (0,0) separated by (0,1) — CodeRabbit exact case.
        per_world[0] = vec![(0, 0, 1), (0, 1, 1), (0, 0, -1)];
        assert_eq!(
            admit_worlds(&base, 2, &per_world, 4, 1),
            Err(LimbRefusal::DuplicateUnmergedEdit {
                world: 0,
                row: 0,
                col: 0,
            })
        );
        // Deliberate merge_world_edits consolidation combines the two source events
        // into one summed coordinate delta (1 + (-1) = 0) and is then admitted.
        let raw = [
            Edit {
                row: 0,
                col: 0,
                delta: 1,
                world_mask: 1,
            },
            Edit {
                row: 0,
                col: 1,
                delta: 1,
                world_mask: 1,
            },
            Edit {
                row: 0,
                col: 0,
                delta: -1,
                world_mask: 1,
            },
        ];
        let merged = merge_world_edits(2, &raw).unwrap();
        assert_eq!(merged[0], vec![(0, 0, 0), (0, 1, 1)]);
        assert_eq!(admit_worlds(&base, 2, &merged, 4, 1).unwrap(), 1);
    }
}
