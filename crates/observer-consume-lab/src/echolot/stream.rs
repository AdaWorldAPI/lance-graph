//! Streaming attention execution: online `(m, Z, N)` softmax state without
//! materializing full logit or weight vectors, ordinal-addressed factorized
//! logits computed on read, withdrawal semantics, and explicit BF16 / Codec9 /
//! FPU9 K9P9 value-carrier admission under caller error budgets.

use ndarray::hpc::codec8::TiesEven;
use ndarray::hpc::codec9::Codec9Runtime;
use ndarray::hpc::fpu9::{Saturation, K9P9};

/// Exact IEEE round-to-nearest-even BF16 rounding applied to `f64` via `f32`.
#[must_use]
pub fn bf16_round_f64(x: f64) -> f64 {
    let f = x as f32;
    let bits = f.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f64::from(f32::from_bits(rounded))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamRefusal {
    NonFiniteLogit { ordinal: u32 },
    NonFiniteValue { ordinal: u32 },
    OrdinalOutOfRange { ordinal: u32, n_rows: usize },
    ValueLengthMismatch { expected: usize, got: usize },
    EmptyParticipation,
    WithdrawalNeedsReanchor,
    OutputLengthMismatch,
    CarrierEncodeFailure,
}

/// Online softmax state over value vectors of fixed length `d = n.len()`.
/// Resident state is `m`, `z`, `count` plus caller-owned `n` buffer (`d*8`
/// bytes); NO logit vector and NO weight vector are ever stored.
#[derive(Debug)]
pub struct OnlineState<'a> {
    pub m: f64,
    pub z: f64,
    pub n: &'a mut [f64],
    pub count: usize,
}

impl<'a> OnlineState<'a> {
    #[must_use]
    pub fn new(n_buf: &'a mut [f64]) -> Self {
        n_buf.fill(0.0);
        Self {
            m: 0.0,
            z: 0.0,
            n: n_buf,
            count: 0,
        }
    }

    pub fn clear(&mut self) {
        self.m = 0.0;
        self.z = 0.0;
        self.count = 0;
        self.n.fill(0.0);
    }

    /// Push one item with logit `s` and value `v`. Rescaling factors
    /// `exp(m - m_new)` and `exp(s - m_new)` are always `<= 1` in magnitude,
    /// so `exp` never overflows.
    pub fn push(&mut self, s: f64, v: &[f64]) -> Result<(), StreamRefusal> {
        if !s.is_finite() {
            return Err(StreamRefusal::NonFiniteLogit { ordinal: u32::MAX });
        }
        if v.len() != self.n.len() {
            return Err(StreamRefusal::ValueLengthMismatch {
                expected: self.n.len(),
                got: v.len(),
            });
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(StreamRefusal::NonFiniteValue { ordinal: u32::MAX });
        }
        if self.count == 0 {
            self.m = s;
            self.z = 1.0;
            self.n.copy_from_slice(v);
            self.count = 1;
            return Ok(());
        }
        let m_new = self.m.max(s);
        let alpha = (self.m - m_new).exp();
        let beta = (s - m_new).exp();
        self.z = alpha * self.z + beta;
        for (nj, &vj) in self.n.iter_mut().zip(v.iter()) {
            *nj = alpha * *nj + beta * vj;
        }
        self.m = m_new;
        self.count += 1;
        Ok(())
    }

    /// Merge another online state (associative up to floating-point rounding).
    pub fn merge(&mut self, other: &OnlineState<'_>) -> Result<(), StreamRefusal> {
        if other.n.len() != self.n.len() {
            return Err(StreamRefusal::ValueLengthMismatch {
                expected: self.n.len(),
                got: other.n.len(),
            });
        }
        if other.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            self.m = other.m;
            self.z = other.z;
            self.n.copy_from_slice(other.n);
            self.count = other.count;
            return Ok(());
        }
        let m_new = self.m.max(other.m);
        let w_self = (self.m - m_new).exp();
        let w_other = (other.m - m_new).exp();
        self.z = w_self * self.z + w_other * other.z;
        for (nj, &onj) in self.n.iter_mut().zip(other.n.iter()) {
            *nj = w_self * *nj + w_other * onj;
        }
        self.m = m_new;
        self.count += other.count;
        Ok(())
    }

    /// Output `N / Z` (the attention-weighted value). For zero participation
    /// zeroes `out` and returns typed `EmptyParticipation` — never NaN and
    /// never uniform fake weights.
    pub fn write_effect(&self, out: &mut [f64]) -> Result<(), StreamRefusal> {
        if out.len() != self.n.len() {
            return Err(StreamRefusal::OutputLengthMismatch);
        }
        if self.count == 0 || self.z <= 0.0 || !self.z.is_finite() {
            out.fill(0.0);
            return Err(StreamRefusal::EmptyParticipation);
        }
        for (o, &nj) in out.iter_mut().zip(self.n.iter()) {
            *o = nj / self.z;
        }
        Ok(())
    }

    /// Withdraw an item by subtracting its mass `exp(s_j - m)` and numerator
    /// `exp(s_j - m) * v_j` at the UNCHANGED reference maximum `m`.
    ///
    /// If `s_j < m` (non-max removal), `m` remains the exact maximum of the
    /// survivors. If `s_j == m` (max removal), `m` becomes a stale upper bound;
    /// subtraction additionally suffers catastrophic cancellation whenever
    /// the removed max mass dominates `Z`. This method refuses (without
    /// mutating `self`) when the remaining normalization mass falls below
    /// `1e-12 * Z_old`, signaling `WithdrawalNeedsReanchor` instead of
    /// emitting a corrupted state.
    pub fn withdraw_at_reference(&mut self, s_j: f64, v_j: &[f64]) -> Result<(), StreamRefusal> {
        if v_j.len() != self.n.len() {
            return Err(StreamRefusal::ValueLengthMismatch {
                expected: self.n.len(),
                got: v_j.len(),
            });
        }
        if self.count <= 1 {
            return Err(StreamRefusal::WithdrawalNeedsReanchor);
        }
        let w = (s_j - self.m).exp();
        let z_new = self.z - w;
        if !z_new.is_finite() || z_new <= 1e-12 * self.z {
            return Err(StreamRefusal::WithdrawalNeedsReanchor);
        }
        for (nj, &vj) in self.n.iter_mut().zip(v_j.iter()) {
            *nj -= w * vj;
        }
        self.z = z_new;
        self.count -= 1;
        Ok(())
    }
}

/// Direct ordinal-addressed fold over XLOG-style already-authorized ordinal
/// `positions` (bag semantics: a repeated ordinal is folded repeatedly).
/// `logit` is evaluated ON READ per occurrence and never stored; `score_calls`
/// equals `positions.len()` (no scoring of unlisted ordinals). `values` is a
/// row-major `[n_rows, v_len]` matrix; value folds are weighted numerical sums
/// (`presence_native = false`), NOT presence popcounts.
pub fn fold_positions<F>(
    positions: &[u32],
    n_rows: usize,
    values: &[f64],
    v_len: usize,
    state: &mut OnlineState<'_>,
    mut logit: F,
) -> Result<u64, StreamRefusal>
where
    F: FnMut(u32) -> f64,
{
    if state.n.len() != v_len {
        return Err(StreamRefusal::ValueLengthMismatch {
            expected: state.n.len(),
            got: v_len,
        });
    }
    let mut score_calls = 0u64;
    for &p in positions {
        let row = p as usize;
        if row >= n_rows {
            return Err(StreamRefusal::OrdinalOutOfRange { ordinal: p, n_rows });
        }
        let s = logit(p);
        score_calls += 1;
        if !s.is_finite() {
            return Err(StreamRefusal::NonFiniteLogit { ordinal: p });
        }
        let v = &values[row * v_len..(row + 1) * v_len];
        if v.iter().any(|x| !x.is_finite()) {
            return Err(StreamRefusal::NonFiniteValue { ordinal: p });
        }
        state.push(s, v)?;
    }
    Ok(score_calls)
}

/// Two-pass NON-materializing ordinal fold: pass 1 finds `m` over `positions`
/// (no `exp` calls), pass 2 computes `exp(s - m)` once per item and accumulates
/// `Z` and `N` DIRECTLY without ever rescaling `N` per step and without storing
/// logits or weights. Uses `2 * positions.len()` logit evaluations on read and
/// 1 `exp` per item vs online running-max's up-to-2 `exp` plus `d`-vector
/// rescale per item. Resident memory is only `n_buf` (`d*8` bytes); returns
/// `(m, Z, logit_eval_calls)` and leaves `n_buf` holding `N` (unnormalized).
pub fn fold_positions_two_pass<F>(
    positions: &[u32],
    n_rows: usize,
    values: &[f64],
    v_len: usize,
    n_buf: &mut [f64],
    mut logit: F,
) -> Result<(f64, f64, u64), StreamRefusal>
where
    F: FnMut(u32) -> f64,
{
    if n_buf.len() != v_len {
        return Err(StreamRefusal::ValueLengthMismatch {
            expected: n_buf.len(),
            got: v_len,
        });
    }
    n_buf.fill(0.0);
    let mut m = f64::NEG_INFINITY;
    let mut calls = 0u64;
    for &p in positions {
        let row = p as usize;
        if row >= n_rows {
            return Err(StreamRefusal::OrdinalOutOfRange { ordinal: p, n_rows });
        }
        let s = logit(p);
        calls += 1;
        if !s.is_finite() {
            return Err(StreamRefusal::NonFiniteLogit { ordinal: p });
        }
        if s > m {
            m = s;
        }
    }
    if positions.is_empty() {
        return Err(StreamRefusal::EmptyParticipation);
    }
    let mut z = 0.0f64;
    for &p in positions {
        let row = p as usize;
        let s = logit(p);
        calls += 1;
        let w = (s - m).exp();
        z += w;
        let v = &values[row * v_len..(row + 1) * v_len];
        if v.iter().any(|x| !x.is_finite()) {
            return Err(StreamRefusal::NonFiniteValue { ordinal: p });
        }
        for (nd, &vd) in n_buf.iter_mut().zip(v.iter()) {
            *nd += w * vd;
        }
    }
    Ok((m, z, calls))
}

/// Normalize unnormalized numerator `n_buf` by `z` into `out`.
pub fn write_normalized(n_buf: &[f64], z: f64, out: &mut [f64]) -> Result<(), StreamRefusal> {
    if out.len() != n_buf.len() {
        return Err(StreamRefusal::OutputLengthMismatch);
    }
    if z <= 0.0 || !z.is_finite() {
        out.fill(0.0);
        return Err(StreamRefusal::EmptyParticipation);
    }
    for (o, &nv) in out.iter_mut().zip(n_buf.iter()) {
        *o = nv / z;
    }
    Ok(())
}

/// Independent two-pass f64 softmax reference oracle over a dense slice of
/// logits. Used ONLY for verification/budget accounting, never in the
/// online kernel hot path.
pub fn softmax_oracle(logits: &[f64], weights_out: &mut [f64]) {
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0;
    for (w, &s) in weights_out.iter_mut().zip(logits.iter()) {
        *w = (s - max).exp();
        z += *w;
    }
    for w in weights_out.iter_mut() {
        *w /= z;
    }
}

/// Value carrier used for admission experiments before weighted accumulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValueCarrier {
    F64Exact,
    Bf16,
    Codec9 { scale: f32 },
    Fpu9K9P9,
}

/// Fold ordinal positions with values passed through `carrier` via caller
/// scratch `q_scratch` (length >= `v_len`) — zero heap allocations, reusable
/// tile scratch. Logits remain f64 (computed on read). Returns number of
/// value components that saturated to the carrier rail (e.g. magnitude 255
/// for Codec9).
#[allow(clippy::too_many_arguments)]
pub fn fold_positions_carrier<F>(
    positions: &[u32],
    n_rows: usize,
    values: &[f64],
    v_len: usize,
    carrier: ValueCarrier,
    q_scratch: &mut [f64],
    codec9: Option<&Codec9Runtime<TiesEven>>,
    state: &mut OnlineState<'_>,
    mut logit: F,
) -> Result<u64, StreamRefusal>
where
    F: FnMut(u32) -> f64,
{
    if q_scratch.len() < v_len || state.n.len() != v_len {
        return Err(StreamRefusal::ValueLengthMismatch {
            expected: v_len,
            got: q_scratch.len(),
        });
    }
    let mut saturated = 0u64;
    for &p in positions {
        let row = p as usize;
        if row >= n_rows {
            return Err(StreamRefusal::OrdinalOutOfRange { ordinal: p, n_rows });
        }
        let s = logit(p);
        if !s.is_finite() {
            return Err(StreamRefusal::NonFiniteLogit { ordinal: p });
        }
        let v = &values[row * v_len..(row + 1) * v_len];
        match carrier {
            ValueCarrier::F64Exact => state.push(s, v)?,
            ValueCarrier::Bf16 => {
                for (dst, &x) in q_scratch[..v_len].iter_mut().zip(v.iter()) {
                    *dst = bf16_round_f64(x);
                }
                state.push(s, &q_scratch[..v_len])?;
            }
            ValueCarrier::Fpu9K9P9 => {
                for (dst, &x) in q_scratch[..v_len].iter_mut().zip(v.iter()) {
                    *dst = K9P9::from_f64(x, Saturation::Finite).to_f64();
                }
                state.push(s, &q_scratch[..v_len])?;
            }
            ValueCarrier::Codec9 { scale: _ } => {
                let Some(rt) = codec9 else {
                    return Err(StreamRefusal::CarrierEncodeFailure);
                };
                for (dst, &x) in q_scratch[..v_len].iter_mut().zip(v.iter()) {
                    let lane = rt
                        .encode_touched(x as f32)
                        .map_err(|_| StreamRefusal::CarrierEncodeFailure)?;
                    if lane.magnitude() == 255 {
                        saturated += 1;
                    }
                    *dst = f64::from(rt.decode(lane));
                }
                state.push(s, &q_scratch[..v_len])?;
            }
        }
    }
    Ok(saturated)
}

/// Approximate top-K pruning strictly over a caller-supplied slice of
/// ALREADY-AUTHORIZED logits (`logits` = logits of eligible ordinals only).
/// Writes pruned, renormalized weights and returns `(L1_error, dropped_mass)`.
/// Exact identity for non-empty renormalized top-K truncation (`k >= 1`): `L1_error = 2 * dropped_mass`.
/// For `k == 0` (and non-empty `logits`) renormalization is undefined: returns the
/// explicit empty-selection pair `(1.0, 1.0)` (L1 to all-zero weights, dropped mass) without panicking.
pub fn prune_top_k_l1(
    logits: &[f64],
    k: usize,
    keep_scratch: &mut [usize],
    weights_out: &mut [f64],
    exact_scratch: &mut [f64],
) -> (f64, f64) {
    let n = logits.len();
    let k_eff = k.min(n);
    softmax_oracle(logits, weights_out);
    exact_scratch[..n].copy_from_slice(&weights_out[..n]);
    if k_eff == n {
        return (0.0, 0.0);
    }
    if k_eff == 0 {
        weights_out[..n].fill(0.0);
        return (1.0, 1.0);
    }
    // Insertion into caller-provided top-k index buffer (no heap allocation).
    let mut filled = 0usize;
    for i in 0..n {
        if filled < k_eff {
            keep_scratch[filled] = i;
            filled += 1;
            let mut pos = filled - 1;
            while pos > 0 && logits[keep_scratch[pos]] > logits[keep_scratch[pos - 1]] {
                keep_scratch.swap(pos, pos - 1);
                pos -= 1;
            }
        } else if logits[i] > logits[keep_scratch[k_eff - 1]] {
            keep_scratch[k_eff - 1] = i;
            let mut pos = k_eff - 1;
            while pos > 0 && logits[keep_scratch[pos]] > logits[keep_scratch[pos - 1]] {
                keep_scratch.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }
    let mut mass_top = 0.0;
    for w in weights_out[..n].iter_mut() {
        *w = 0.0;
    }
    for &sel in &keep_scratch[..k_eff] {
        weights_out[sel] = exact_scratch[sel];
        mass_top += exact_scratch[sel];
    }
    for w in weights_out[..n].iter_mut() {
        if *w > 0.0 {
            *w /= mass_top;
        }
    }
    let mut l1_exact = 0.0;
    for (wp, &we) in weights_out[..n].iter().zip(exact_scratch[..n].iter()) {
        l1_exact += (wp - we).abs();
    }
    let dropped_mass = (1.0 - mass_top).max(0.0);
    (l1_exact, dropped_mass)
}
