//! Borrowed numerical consumer adapter (research lab, `publish = false`).
//!
//! Every function borrows resident coordinates and writes only return values
//! or caller-owned scratch. Nothing here builds a relation, converts a bag of
//! positions into a mask, stores reciprocal edges or persists a count.

pub mod echolot;
pub mod local;
pub mod validity;
pub mod worlds;

use lance_graph_mask_risc::ir::{LaneRef, Planes};
use lance_graph_mask_risc::sel::{execute_sel, SelFold};
use lance_graph_mask_risc::value::Value;

use lance_graph_dt64::dr::{Focus, Frame, FrameRefusal, FrameStore, GuardRefusal, Guards, Scope};
use ndarray::hpc::gather::gather_rows_f32;
use ndarray::hpc::reduce::ReduceFn;
use ndarray::simd::{count_gt_i32_at, count_set_at, masked_sum_i32, sum_i32_at};
use ndarray::{ArrayD, ArrayView2};

/// Position-list length below which an `i64` sum of `i32` values cannot wrap.
pub const FOLD_POS_BOUND: u64 = 1 << 32;

/// How a lane's `&[u64]` presence words map to epistemic participation.
///
/// `lance_graph_contract::lane_codec` (and `lance-graph-dt64`'s
/// `PresenceSource` doc) define a row as ABSENT iff `bit == 0 && value == 0`.
/// At 9 bits that bit is sign/polarity, so popcounting the raw words alone
/// counts negative values as absent. Epistemic popcount is only valid on a
/// plane where bit 1 means present (`EpistemicBit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenceSemantics {
    /// Bit 1 means epistemically present; value bytes are not read.
    EpistemicBit,
    /// `lane_codec` packing: absent iff `bit == 0 && value == 0`.
    LaneCodecPolarity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsumeRefusal {
    OutOfRange { position: u32 },
    ValueLength { expected: usize, got: usize },
    PlaneLength { expected: usize, got: usize },
    MissingPresence,
    PositionListTooLong { len: usize },
    Frame(FrameRefusal),
    Guard(GuardRefusal),
}

impl From<FrameRefusal> for ConsumeRefusal {
    fn from(e: FrameRefusal) -> Self {
        Self::Frame(e)
    }
}

impl From<GuardRefusal> for ConsumeRefusal {
    fn from(e: GuardRefusal) -> Self {
        Self::Guard(e)
    }
}

/// Borrow-lifetime law: while a `CurrentRead` borrows `frames`, advancing the
/// `FrameStore` (which needs `&mut self`) is refused by the compiler (E0502):
///
/// ```compile_fail
/// use lance_graph_dt64::dr::{FrameRevisions, FrameStore};
/// use observer_consume_lab::CurrentRead;
/// let mut fs = FrameStore::new(FrameRevisions { source: 1, relation_map: 1, coordinates: 1 });
/// let f = fs.seal();
/// let witness = CurrentRead { frames: &fs, under: &f };
/// fs.advance(FrameRevisions { source: 2, relation_map: 1, coordinates: 1 });
/// let _ = witness.check();
/// ```
/// The frame witness a set of borrowed positions was resolved under.
///
/// Checked against `frames` before any fold runs: current for reads of the
/// present (historical replay must be requested explicitly via a historical
/// store API, never silently through a stale current-read adapter).
pub struct CurrentRead<'a> {
    pub frames: &'a FrameStore,
    pub under: &'a Frame,
}

impl<'a> CurrentRead<'a> {
    pub fn check(&self) -> Result<(), ConsumeRefusal> {
        self.frames.check(self.under)?;
        Ok(())
    }
}

/// `Guards` checked against the *observed* world (`now_focus`, `now_scope`),
/// distinct from the focus/scope stamped on the guard set. This is what
/// refuses `FocusChanged` and `ScopeChanged` in production.
pub fn check_guard_set(
    frames: &FrameStore,
    frame: &Frame,
    bound_focus: Focus,
    bound_scope: Scope,
    now: (Focus, Scope),
) -> Result<(), ConsumeRefusal> {
    let guards = Guards {
        frame: frame.clone(),
        focus: bound_focus,
        scope: bound_scope,
    };
    guards.check(frames, now)?;
    Ok(())
}

/// Check every listed position is `< n_rows` (cold walk, also used for error location).
#[inline]
pub fn first_out_of_range(positions: &[u32], n_rows: usize) -> Option<u32> {
    positions.iter().copied().find(|&p| p as usize >= n_rows)
}

/// The minimum borrowed numerical frame for one value lane.
pub struct LaneView<'a> {
    pub values: &'a [i32],
    /// Optional presence words. When present, length must be exactly `n_rows.div_ceil(64)`.
    pub presence: Option<&'a [u64]>,
    pub presence_semantics: PresenceSemantics,
}

impl<'a> LaneView<'a> {
    pub fn n_rows(&self) -> usize {
        self.values.len()
    }

    pub fn check_frame(&self, witness: &CurrentRead<'_>) -> Result<(), ConsumeRefusal> {
        witness.check()
    }

    pub fn check_plane(&self, plane: &[u64]) -> Result<(), ConsumeRefusal> {
        let expected = self.n_rows().div_ceil(64);
        if plane.len() != expected {
            return Err(ConsumeRefusal::PlaneLength {
                expected,
                got: plane.len(),
            });
        }
        Ok(())
    }

    /// Whether the lane row `pos` participates (caller guarantees `pos < n_rows`
    /// and plane length already checked).
    #[inline(always)]
    pub fn participating_at(&self, plane: &[u64], pos: usize) -> bool {
        let bit = (plane[pos / 64] >> (pos % 64)) & 1 != 0;
        match self.presence_semantics {
            PresenceSemantics::EpistemicBit => bit,
            PresenceSemantics::LaneCodecPolarity => bit || self.values[pos] != 0,
        }
    }
}

/// Count of participating rows over an epistemic presence plane, restricted
/// to `observer` participation words, with NO intermediate AND-mask buffer.
///
/// Popcount over the participating presence coordinates at the row grain.
/// Tail bits past `n_rows` are masked off and never counted.
pub fn popcount_participating(
    epistemic: &[u64],
    observer: Option<&[u64]>,
    n_rows: usize,
) -> Result<u64, ConsumeRefusal> {
    let words = n_rows.div_ceil(64);
    if epistemic.len() != words {
        return Err(ConsumeRefusal::PlaneLength {
            expected: words,
            got: epistemic.len(),
        });
    }
    if let Some(o) = observer {
        if o.len() != words {
            return Err(ConsumeRefusal::PlaneLength {
                expected: words,
                got: o.len(),
            });
        }
    }
    let mut total = 0u64;
    for w in 0..words {
        let mut bits = epistemic[w] & observer.map_or(u64::MAX, |o| o[w]);
        if w + 1 == words && !n_rows.is_multiple_of(64) {
            bits &= (1u64 << (n_rows % 64)) - 1;
        }
        total += u64::from(bits.count_ones());
    }
    Ok(total)
}

/// Bag count of listed positions whose presence holds, preserving every
/// repeated ordinal (`count_set_at` on an epistemic bit plane, or per-position
/// participation test for `LaneCodecPolarity`).
///
/// Converting `positions` to a support mask would lose multiplicity; this
/// function never does.
pub fn count_ordinals_participating(
    lane: &LaneView<'_>,
    positions: &[u32],
    current: &CurrentRead<'_>,
) -> Result<u64, ConsumeRefusal> {
    lane.check_frame(current)?;
    let plane = lane.presence.ok_or(ConsumeRefusal::MissingPresence)?;
    lane.check_plane(plane)?;
    match lane.presence_semantics {
        PresenceSemantics::EpistemicBit => count_set_at(plane, lane.n_rows(), positions)
            .ok_or_else(|| out_of_range(positions, lane.n_rows())),
        PresenceSemantics::LaneCodecPolarity => {
            let mut c = 0u64;
            for &p in positions {
                let i = p as usize;
                if i >= lane.n_rows() {
                    return Err(ConsumeRefusal::OutOfRange { position: p });
                }
                c += u64::from(lane.participating_at(plane, i));
            }
            Ok(c)
        }
    }
}

/// Direct ordinal bag sum via `ndarray::simd::sum_i32_at` (unfiltered by
/// presence: the caller's `positions` already name the participating rows).
pub fn sum_ordinals_direct(
    lane: &LaneView<'_>,
    positions: &[u32],
    current: &CurrentRead<'_>,
) -> Result<i64, ConsumeRefusal> {
    lane.check_frame(current)?;
    check_list_len(positions.len())?;
    sum_i32_at(lane.values, positions).ok_or_else(|| out_of_range(positions, lane.n_rows()))
}

/// Ordinal bag sum gated by lane participation without materializing a
/// filtered position list or a support mask: one pass over positions,
/// skipping non-participating occurrences in-register.
pub fn sum_ordinals_participating(
    lane: &LaneView<'_>,
    positions: &[u32],
    current: &CurrentRead<'_>,
) -> Result<i64, ConsumeRefusal> {
    lane.check_frame(current)?;
    check_list_len(positions.len())?;
    let plane = lane.presence.ok_or(ConsumeRefusal::MissingPresence)?;
    lane.check_plane(plane)?;
    let mut acc = 0i64;
    for &p in positions {
        let i = p as usize;
        if i >= lane.n_rows() {
            return Err(ConsumeRefusal::OutOfRange { position: p });
        }
        if lane.participating_at(plane, i) {
            acc = acc.checked_add(i64::from(lane.values[i])).ok_or(
                ConsumeRefusal::PositionListTooLong {
                    len: positions.len(),
                },
            )?;
        }
    }
    Ok(acc)
}

/// Ordinal bag count of positions whose value exceeds `threshold` via
/// `ndarray::simd::count_gt_i32_at`.
pub fn count_gt_ordinals(
    lane: &LaneView<'_>,
    positions: &[u32],
    threshold: i32,
    current: &CurrentRead<'_>,
) -> Result<u64, ConsumeRefusal> {
    lane.check_frame(current)?;
    count_gt_i32_at(lane.values, positions, threshold)
        .ok_or_else(|| out_of_range(positions, lane.n_rows()))
}

/// Distinct support sum over a borrowed mask plane via `masked_sum_i32`.
///
/// Mask is a SET over rows: repeated addressing is intentionally collapsed by
/// the caller choosing set semantics. Dirty tail bits past `values.len()` are
/// ignored by the kernel. Accepts `mask.len() >= values.len().div_ceil(64)`.
pub fn sum_masked_distinct(lane: &LaneView<'_>, mask: &[u64]) -> Result<i64, ConsumeRefusal> {
    let needed = lane.n_rows().div_ceil(64);
    if mask.len() < needed {
        return Err(ConsumeRefusal::PlaneLength {
            expected: needed,
            got: mask.len(),
        });
    }
    Ok(masked_sum_i32(lane.values, mask))
}

/// Distinguish distinct value support from bag of participant occurrences:
/// folds a value-support plane (distinct values) and compares with bag sum.
/// This is the explicit anti-join-collapse check used in C witnesses.
pub fn value_support_vs_bag(values: &[i32], positions: &[u32]) -> (i64, usize) {
    // Reference-side only: builds a support mask in local test memory to show
    // what is LOST when someone collapses positions into a mask. Not part of
    // the consumer path.
    let mut words = vec![0u64; values.len().div_ceil(64)];
    for &p in positions {
        let i = p as usize;
        words[i / 64] |= 1u64 << (i % 64);
    }
    let support_sum = masked_sum_i32(values, &words);
    let support_count = words.iter().map(|w| w.count_ones() as usize).sum();
    (support_sum, support_count)
}

/// Gather-then-reduce over rows (for consumers that genuinely need gathered
/// row vectors downstream). Uses caller scratch and measures the `ReduceFn`
/// output allocation separately from carrier storage.
pub fn gather_rows_then_reduce(
    table: ArrayView2<'_, f32>,
    ids: &[i64],
    scratch: &mut [f32],
    ncols: usize,
    f: ReduceFn,
) -> Result<(ArrayD<f32>, usize), String> {
    let view = ndarray::ArrayViewMut2::from_shape((ids.len(), ncols), scratch)
        .map_err(|e| format!("scratch shape: {e}"))?;
    gather_rows_f32(table, ids, view).map_err(|e| format!("gather refused: {e:?}"))?;
    let view2 = ndarray::ArrayView2::from_shape((ids.len(), ncols), scratch)
        .map_err(|e| format!("scratch shape read: {e}"))?;
    let flat = view2
        .into_shape_with_order(ndarray::IxDyn(&[ids.len() * ncols]))
        .map_err(|e| format!("reshape: {e}"))?;
    Ok((f.apply(&[], flat, &[0]), ids.len() * ncols))
}

/// Bag sum via production `lance_graph_mask_risc::execute_sel` (`SelFold::SumI32`).
/// Delegates to the same `sum_i32_at`; measured against direct call in D.
pub fn sum_ordinals_via_execute_sel(
    lane: &LaneView<'_>,
    positions: &[u32],
    current: &CurrentRead<'_>,
) -> Result<i64, ConsumeRefusal> {
    lane.check_frame(current)?;
    check_list_len(positions.len())?;
    let lanes = [LaneRef::I32(lane.values)];
    let planes = Planes {
        n_rows: lane.n_rows(),
        masks: &[],
        lanes: &lanes,
    };
    match execute_sel(SelFold::SumI32 { lane: 0 }, &planes, positions) {
        Ok(Value::SumI64(s)) => Ok(s),
        _ => Err(out_of_range(positions, lane.n_rows())),
    }
}

/// Bag count over mask plane via production `execute_sel` (`SelFold::CountSet`).
/// Repeated positions with bit set are counted repeatedly.
pub fn count_ordinals_via_execute_sel(
    lane: &LaneView<'_>,
    plane: &[u64],
    positions: &[u32],
    current: &CurrentRead<'_>,
) -> Result<u64, ConsumeRefusal> {
    lane.check_frame(current)?;
    lane.check_plane(plane)?;
    let masks = [plane];
    let planes = Planes {
        n_rows: lane.n_rows(),
        masks: &masks,
        lanes: &[],
    };
    match execute_sel(SelFold::CountSet { plane: 0 }, &planes, positions) {
        Ok(Value::Count(c)) => Ok(c as u64),
        _ => Err(out_of_range(positions, lane.n_rows())),
    }
}

fn check_list_len(len: usize) -> Result<(), ConsumeRefusal> {
    if (len as u64) >= FOLD_POS_BOUND {
        return Err(ConsumeRefusal::PositionListTooLong { len });
    }
    Ok(())
}

fn out_of_range(positions: &[u32], n_rows: usize) -> ConsumeRefusal {
    match first_out_of_range(positions, n_rows) {
        Some(position) => ConsumeRefusal::OutOfRange { position },
        None => ConsumeRefusal::OutOfRange { position: u32::MAX },
    }
}
