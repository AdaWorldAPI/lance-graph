//! Step 7 continuation experiment: Scan-style recurrence with explicit
//! separation of carried continuation state, observer-demanded output rows,
//! and independently addressable historical trajectory evidence.
//!
//! This is **not** a generic ONNX `Scan` operator implementation, graph-body
//! interpreter, or registry entry. It is a small fixed recurrent cell executed
//! by two physically independent functions:
//!
//! - [`run_full_reference`] (run A): retains the complete per-timestep state
//!   trajectory in its own `Vec<f32>` and selects demanded rows afterwards.
//! - [`run_streaming_continuation`] (run B): carries only current state plus
//!   one hoisted reusable next-state buffer and writes only demanded rows.
//!   No full trajectory is ever allocated inside run B.
//!
//! Three populations with potentially independent physical lifetimes:
//! 1. *State required to continue computation* (`carried_state_bytes`):
//!    `batch * state_width` f32 values. Needed for every remaining step, even
//!    when zero output ordinals are demanded and final state is not requested.
//! 2. *History required by an observer* (`selected_rows`): only demanded
//!    ordinals' rows, materialized into the returned observer buffer. Its
//!    lifetime begins at demand and belongs to the caller after return.
//! 3. *Independently addressable historical evidence* (`trajectory` in run A):
//!    all `t * batch` state rows at arbitrary random-access ordinals. Required
//!    only if a consumer must inspect arbitrary unrequested past timesteps
//!    without replaying from `t = 0`. Run B never materializes this population.

/// Scan traversal direction along logical timestep indices `0..t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanDirection {
    /// Visit logical ordinals `0, 1, ..., T-1`.
    Forward,
    /// Visit logical ordinals `T-1, T-2, ..., 0` (ONNX `direction="reverse"`
    /// sequence scan order, not inverse dynamics).
    Reverse,
}

/// Fixed recurrent cell parameters. Output/state row has `state_width`
/// channels and `batch` batch rows per timestep (`batch` rows of `state_width`).
#[derive(Debug, Clone)]
pub struct ScanCell {
    pub input_width: usize,
    pub state_width: usize,
    pub batch: usize,
    /// `[state_width, input_width]` row-major input weights.
    pub wx: Vec<f32>,
    /// `[state_width, state_width]` row-major recurrent weights.
    pub wh: Vec<f32>,
    /// `[state_width]` channel bias.
    pub bias: Vec<f32>,
}

impl ScanCell {
    pub fn validate(&self) -> Result<(), ScanRefusal> {
        if self.input_width == 0 || self.state_width == 0 || self.batch == 0 {
            return Err(ScanRefusal::ZeroDimension);
        }
        let wx_len = self
            .state_width
            .checked_mul(self.input_width)
            .ok_or(ScanRefusal::Overflow)?;
        let wh_len = self
            .state_width
            .checked_mul(self.state_width)
            .ok_or(ScanRefusal::Overflow)?;
        if self.wx.len() != wx_len {
            return Err(ScanRefusal::Length {
                what: "wx",
                expected: wx_len,
                got: self.wx.len(),
            });
        }
        if self.wh.len() != wh_len {
            return Err(ScanRefusal::Length {
                what: "wh",
                expected: wh_len,
                got: self.wh.len(),
            });
        }
        if self.bias.len() != self.state_width {
            return Err(ScanRefusal::Length {
                what: "bias",
                expected: self.state_width,
                got: self.bias.len(),
            });
        }
        Ok(())
    }

    /// Multiply-accumulates performed per batch row per timestep.
    pub fn macs_per_batch_row(&self) -> usize {
        self.state_width * (self.input_width + self.state_width)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanRefusal {
    Length {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    ZeroDimension,
    Overflow,
    OrdinalOutOfRange {
        ordinal: usize,
        t: usize,
    },
}

/// What an observer asks from the recurrence. Execution demand (how many
/// timesteps must be stepped to obtain valid continuation state or final
/// state) is distinct from output materialization demand (`ordinals`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanDemand {
    /// Requested logical timestep ordinals. Empty = no selected timestep.
    /// Repeated ordinals and out-of-order requests are accepted: the returned
    /// rows are ordered in stream visitation order with `selected_ordinals`
    /// carrying each emitted row's exact logical ordinal.
    pub ordinals: Vec<usize>,
    /// Whether the final carried state after all `T` steps must be returned.
    pub need_final_state: bool,
}

/// Validated execution geometry shared by both runs.
struct ScanShape {
    t: usize,
    state_elems: usize,
    input_step_elems: usize,
}

impl ScanShape {
    fn new(
        cell: &ScanCell,
        x: &[f32],
        t: usize,
        initial_state: &[f32],
    ) -> Result<Self, ScanRefusal> {
        cell.validate()?;
        if t == 0 {
            return Err(ScanRefusal::ZeroDimension);
        }
        let state_elems = cell
            .batch
            .checked_mul(cell.state_width)
            .ok_or(ScanRefusal::Overflow)?;
        let input_step_elems = cell
            .batch
            .checked_mul(cell.input_width)
            .ok_or(ScanRefusal::Overflow)?;
        let expected_x = t
            .checked_mul(input_step_elems)
            .ok_or(ScanRefusal::Overflow)?;
        if x.len() != expected_x {
            return Err(ScanRefusal::Length {
                what: "x",
                expected: expected_x,
                got: x.len(),
            });
        }
        if initial_state.len() != state_elems {
            return Err(ScanRefusal::Length {
                what: "initial_state",
                expected: state_elems,
                got: initial_state.len(),
            });
        }
        Ok(Self {
            t,
            state_elems,
            input_step_elems,
        })
    }

    #[inline]
    fn logical_at_seq(&self, seq_idx: usize, dir: ScanDirection) -> usize {
        match dir {
            ScanDirection::Forward => seq_idx,
            ScanDirection::Reverse => self.t - 1 - seq_idx,
        }
    }

    #[inline]
    fn seq_of_logical(&self, ordinal: usize, dir: ScanDirection) -> usize {
        match dir {
            ScanDirection::Forward => ordinal,
            ScanDirection::Reverse => self.t - 1 - ordinal,
        }
    }
}

/// Returns `(visit_seq_pos, original_request_index)` sorted by stream
/// visitation position (stable for repeated ordinals), after ordinal bounds
/// validation. Sorting the tiny demand list (`O(D log D)` comparisons, no
/// extra per-timestep allocations) lets run B emit in a single forward stream
/// pass even for out-of-order requests, without replay and without history.
fn scheduled_demand(
    shape: &ScanShape,
    demand: &ScanDemand,
    dir: ScanDirection,
) -> Result<Vec<(usize, usize)>, ScanRefusal> {
    let mut pairs = Vec::with_capacity(demand.ordinals.len());
    for (req_idx, &ord) in demand.ordinals.iter().enumerate() {
        if ord >= shape.t {
            return Err(ScanRefusal::OrdinalOutOfRange {
                ordinal: ord,
                t: shape.t,
            });
        }
        pairs.push((shape.seq_of_logical(ord, dir), req_idx));
    }
    pairs.sort_by_key(|&(seq_pos, req_idx)| (seq_pos, req_idx));
    Ok(pairs)
}

fn reduce_selected_into(acc: &mut [f32], row_block: &[f32], state_width: usize) {
    for chunk in row_block.chunks_exact(state_width) {
        for (c, &v) in chunk.iter().enumerate() {
            acc[c] += v;
        }
    }
}

/// Result of run A (full reference). Owns the complete trajectory.
#[derive(Debug, Clone)]
pub struct FullScanResult {
    /// Complete trajectory in stream visitation order:
    /// `[t * batch, state_width]` flattened (`T * batch` rows).
    pub trajectory: Vec<f32>,
    pub selected_ordinals: Vec<usize>,
    pub selected_rows: Vec<f32>,
    pub final_state: Vec<f32>,
    pub selected_channel_sum: Vec<f32>,
    pub steps_executed: usize,
    pub total_macs: usize,
    /// Internally retained trajectory rows (`t * batch`).
    pub retained_trajectory_rows: usize,
    pub retained_trajectory_bytes: usize,
    pub carried_state_bytes: usize,
    pub scratch_bytes: usize,
}

/// Result of run B (streaming continuation). Owns NO reference trajectory.
#[derive(Debug, Clone)]
pub struct StreamingScanResult {
    pub selected_ordinals: Vec<usize>,
    pub selected_rows: Vec<f32>,
    pub final_state: Option<Vec<f32>>,
    pub selected_channel_sum: Vec<f32>,
    pub steps_executed: usize,
    pub total_macs: usize,
    /// Full reference trajectory rows retained internally by run B: always 0.
    pub retained_trajectory_rows: usize,
    pub retained_trajectory_bytes: usize,
    pub carried_state_bytes: usize,
    pub scratch_bytes: usize,
}

/// Run A — full-reference oracle. Retains every timestep state row in its own
/// `trajectory` buffer and materializes demanded rows from it after stepping.
/// If `need_final_state` is false the final state is still computed by the
/// recurrence (and retained in `final_state` for oracle inspection); run B's
/// `need_final_state` flag controls only observer-facing state return.
pub fn run_full_reference(
    cell: &ScanCell,
    x: &[f32],
    t: usize,
    initial_state: &[f32],
    dir: ScanDirection,
    demand: &ScanDemand,
) -> Result<FullScanResult, ScanRefusal> {
    let shape = ScanShape::new(cell, x, t, initial_state)?;
    let sched = scheduled_demand(&shape, demand, dir)?;
    let h = cell.state_width;
    let mut trajectory = vec![0.0f32; shape.t * shape.state_elems];
    let mut state = initial_state.to_vec();
    let mut scratch = vec![0.0f32; shape.state_elems];
    for seq_idx in 0..shape.t {
        let logical = shape.logical_at_seq(seq_idx, dir);
        let x_t = &x[logical * shape.input_step_elems..(logical + 1) * shape.input_step_elems];
        // Step with explicit swap (no temporary allocation per step).
        step_cell(cell, &mut state, &mut scratch, x_t);
        let dst = &mut trajectory[seq_idx * shape.state_elems..(seq_idx + 1) * shape.state_elems];
        dst.copy_from_slice(&state);
    }
    let mut selected_ordinals = Vec::with_capacity(sched.len());
    let mut selected_rows = Vec::with_capacity(sched.len() * shape.state_elems);
    let mut channel_sum = vec![0.0f32; h];
    for &(seq_pos, req_idx) in &sched {
        let src = &trajectory[seq_pos * shape.state_elems..(seq_pos + 1) * shape.state_elems];
        selected_ordinals.push(demand.ordinals[req_idx]);
        selected_rows.extend_from_slice(src);
        reduce_selected_into(&mut channel_sum, src, h);
    }
    let total_macs = shape.t * cell.batch * cell.macs_per_batch_row();
    Ok(FullScanResult {
        trajectory,
        selected_ordinals,
        selected_rows,
        final_state: state,
        selected_channel_sum: channel_sum,
        steps_executed: shape.t,
        total_macs,
        retained_trajectory_rows: shape.t * cell.batch,
        retained_trajectory_bytes: shape.t * shape.state_elems * 4,
        carried_state_bytes: shape.state_elems * 4,
        scratch_bytes: shape.state_elems * 4,
    })
}

/// Run B — streaming continuation. Never allocates a `T`-proportional state
/// trajectory. Allocations before/during the step loop:
/// - `state` (`batch*H` f32): live continuation state, moved out only if
///   `demand.need_final_state` (otherwise dropped on return);
/// - `scratch` (`batch*H` f32): one reusable next-state buffer, hoisted
///   outside the loop and dropped before return;
/// - `selected_ordinals`, `selected_rows`, `selected_channel_sum`: bounded by
///   observer demand size, not by `T`.
pub fn run_streaming_continuation(
    cell: &ScanCell,
    x: &[f32],
    t: usize,
    initial_state: &[f32],
    dir: ScanDirection,
    demand: &ScanDemand,
) -> Result<StreamingScanResult, ScanRefusal> {
    let shape = ScanShape::new(cell, x, t, initial_state)?;
    let sched = scheduled_demand(&shape, demand, dir)?;
    let h = cell.state_width;
    let mut state = initial_state.to_vec();
    let mut scratch = vec![0.0f32; shape.state_elems];
    let mut selected_ordinals = Vec::with_capacity(sched.len());
    let mut selected_rows = Vec::with_capacity(sched.len() * shape.state_elems);
    let mut channel_sum = vec![0.0f32; h];
    let mut cursor = 0usize;
    for seq_idx in 0..shape.t {
        let logical = shape.logical_at_seq(seq_idx, dir);
        let x_t = &x[logical * shape.input_step_elems..(logical + 1) * shape.input_step_elems];
        step_cell(cell, &mut state, &mut scratch, x_t);
        while cursor < sched.len() && sched[cursor].0 == seq_idx {
            selected_ordinals.push(demand.ordinals[sched[cursor].1]);
            selected_rows.extend_from_slice(&state);
            reduce_selected_into(&mut channel_sum, &state, h);
            cursor += 1;
        }
    }
    let total_macs = shape.t * cell.batch * cell.macs_per_batch_row();
    let final_state = if demand.need_final_state {
        Some(state)
    } else {
        None
    };
    drop(scratch);
    Ok(StreamingScanResult {
        selected_ordinals,
        selected_rows,
        final_state,
        selected_channel_sum: channel_sum,
        steps_executed: shape.t,
        total_macs,
        retained_trajectory_rows: 0,
        retained_trajectory_bytes: 0,
        carried_state_bytes: shape.state_elems * 4,
        scratch_bytes: shape.state_elems * 4,
    })
}

/// Shared step body with swap of caller-owned `state` and `next` buffers.
/// After return `state` holds `next` and `next` holds the old `state` (reused
/// and overwritten on the next step, so its stale contents are never read).
fn step_cell(cell: &ScanCell, state: &mut Vec<f32>, next: &mut Vec<f32>, x_t: &[f32]) {
    let h = cell.state_width;
    let k = cell.input_width;
    for b in 0..cell.batch {
        let x_row = &x_t[b * k..(b + 1) * k];
        let h_row = &state[b * h..(b + 1) * h];
        let out_row = &mut next[b * h..(b + 1) * h];
        for c in 0..h {
            let mut z = f64::from(cell.bias[c]);
            let wx_row = &cell.wx[c * k..(c + 1) * k];
            for (j, &xv) in x_row.iter().enumerate() {
                z += f64::from(wx_row[j]) * f64::from(xv);
            }
            let wh_row = &cell.wh[c * h..(c + 1) * h];
            for (j, &hv) in h_row.iter().enumerate() {
                z += f64::from(wh_row[j]) * f64::from(hv);
            }
            out_row[c] = z.tanh() as f32;
        }
    }
    std::mem::swap(state, next);
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn fixture(t: usize, b: usize, k: usize, h: usize) -> (ScanCell, Vec<f32>, Vec<f32>) {
        let cell = ScanCell {
            input_width: k,
            state_width: h,
            batch: b,
            wx: (0..h * k).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect(),
            wh: (0..h * h).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect(),
            bias: (0..h).map(|i| i as f32 * 0.01 - 0.03).collect(),
        };
        let x: Vec<f32> = (0..t * b * k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.03)
            .collect();
        let init: Vec<f32> = (0..b * h).map(|i| (i as f32 - 4.0) * 0.02).collect();
        (cell, x, init)
    }

    fn assert_bits_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn ab_match_across_demand_and_direction_cases() {
        let t = 60;
        let (cell, x, init) = fixture(t, 4, 6, 8);
        let cases: Vec<(Vec<usize>, bool, ScanDirection)> = vec![
            (vec![0, 7, 19, 59], true, ScanDirection::Forward),
            (vec![], false, ScanDirection::Forward),
            (vec![], true, ScanDirection::Forward),
            ((0..60).collect(), true, ScanDirection::Forward),
            (vec![0], true, ScanDirection::Forward),
            (vec![59], true, ScanDirection::Forward),
            (vec![7, 7, 7], true, ScanDirection::Forward),
            (vec![59, 7, 19, 0, 19], true, ScanDirection::Forward),
            (vec![0, 19, 59, 7], false, ScanDirection::Reverse),
            ((0..60).rev().collect(), true, ScanDirection::Reverse),
            (vec![0, 59, 59], true, ScanDirection::Reverse),
        ];
        for (ords, need_final, dir) in cases {
            let demand = ScanDemand {
                ordinals: ords,
                need_final_state: need_final,
            };
            let a = run_full_reference(&cell, &x, t, &init, dir, &demand).unwrap();
            let b = run_streaming_continuation(&cell, &x, t, &init, dir, &demand).unwrap();
            assert_eq!(a.selected_ordinals, b.selected_ordinals);
            assert_bits_eq(&a.selected_rows, &b.selected_rows);
            assert_bits_eq(&a.selected_channel_sum, &b.selected_channel_sum);
            if let Some(bf) = &b.final_state {
                assert_bits_eq(&a.final_state, bf);
            }
            if need_final {
                assert!(b.final_state.is_some());
            } else {
                assert!(b.final_state.is_none());
            }
            assert_eq!(b.final_state.is_some(), need_final);
            assert_eq!(a.steps_executed, b.steps_executed);
            assert_eq!(a.total_macs, b.total_macs);
            assert_eq!(b.retained_trajectory_rows, 0);
            assert_eq!(b.retained_trajectory_bytes, 0);
            assert_eq!(b.selected_ordinals.len(), demand.ordinals.len());
        }
        // Verify every emitted row's ordinal identity directly against A's trajectory.
        for dir in [ScanDirection::Forward, ScanDirection::Reverse] {
            for ords in [vec![0usize, 7, 19, 59], vec![59, 7, 0, 19, 7]] {
                let d = ScanDemand {
                    ordinals: ords,
                    need_final_state: true,
                };
                let a = run_full_reference(&cell, &x, t, &init, dir, &d).unwrap();
                let b = run_streaming_continuation(&cell, &x, t, &init, dir, &d).unwrap();
                for (j, &ord) in b.selected_ordinals.iter().enumerate() {
                    let seq_pos = match dir {
                        ScanDirection::Forward => ord,
                        ScanDirection::Reverse => t - 1 - ord,
                    };
                    assert_bits_eq(
                        &b.selected_rows[j * 32..(j + 1) * 32],
                        &a.trajectory[seq_pos * 32..(seq_pos + 1) * 32],
                    );
                }
            }
        }
    }

    #[test]
    fn refusals_and_can_it_fire_falsifier() {
        let t = 60;
        let (cell, x, init) = fixture(t, 4, 6, 8);
        for dir in [ScanDirection::Forward, ScanDirection::Reverse] {
            let bad = ScanDemand {
                ordinals: vec![3, 60],
                need_final_state: true,
            };
            assert_eq!(
                run_full_reference(&cell, &x, t, &init, dir, &bad).unwrap_err(),
                ScanRefusal::OrdinalOutOfRange { ordinal: 60, t }
            );
            assert_eq!(
                run_streaming_continuation(&cell, &x, t, &init, dir, &bad).unwrap_err(),
                ScanRefusal::OrdinalOutOfRange { ordinal: 60, t }
            );
        }
        assert!(matches!(
            run_streaming_continuation(
                &cell,
                &x[..x.len() - 1],
                t,
                &init,
                ScanDirection::Forward,
                &ScanDemand {
                    ordinals: vec![],
                    need_final_state: false
                }
            ),
            Err(ScanRefusal::Length { what: "x", .. })
        ));
        assert_eq!(
            run_streaming_continuation(
                &cell,
                &x,
                0,
                &init,
                ScanDirection::Forward,
                &ScanDemand {
                    ordinals: vec![],
                    need_final_state: false
                }
            )
            .unwrap_err(),
            ScanRefusal::ZeroDimension
        );

        // Can-it-fire falsifier: a state that is NOT sufficient (dropped and
        // reset to zero after timestep 10) must diverge from run A's selected
        // values and final state — proving the equality tests above are not
        // vacuous. Uses a test-local loop calling the private step directly.
        let d = ScanDemand {
            ordinals: vec![0, 7, 19, 59],
            need_final_state: true,
        };
        let a = run_full_reference(&cell, &x, t, &init, ScanDirection::Forward, &d).unwrap();
        let mut broken_state = init.clone();
        let mut scratch = vec![0.0f32; init.len()];
        let mut broken_rows = Vec::new();
        for seq_idx in 0..t {
            if seq_idx == 56 {
                broken_state.fill(0.0);
            }
            step_cell(
                &cell,
                &mut broken_state,
                &mut scratch,
                &x[seq_idx * 24..(seq_idx + 1) * 24],
            );
            if matches!(seq_idx, 0 | 7 | 19 | 59) {
                broken_rows.extend_from_slice(&broken_state);
            }
        }
        assert_ne!(broken_rows, a.selected_rows);
        assert_ne!(broken_state, a.final_state);
    }
}
