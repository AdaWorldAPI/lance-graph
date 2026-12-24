//! Which addresses hold which values, and when: physical register allocation
//! for a straight run of steps.
//!
//! A value is described by nothing but how many cells it needs and the first
//! and last step at which it must be intact ([`Live`]). [`layout`] gives every
//! value an address so that two values that are live at the same step never
//! share a cell; values whose lives do not meet may. The result depends only
//! on the list, never on the machine or on a previous run.
//!
//! This module knows no tensor, no element type, no operator and no model.

/// One value's demand: `len` cells, intact from step `first` to step `last`,
/// both included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Live {
    pub len: usize,
    pub first: usize,
    pub last: usize,
}

impl Live {
    fn meets(&self, other: &Live) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

/// Where every value lies, in cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// The first cell of each value, a multiple of the alignment.
    pub at: Vec<usize>,
    /// Cells the layout needs.
    pub capacity: usize,
    /// The most cells live at one step: no layout can need fewer.
    pub live: usize,
    /// The same with every value rounded up to the alignment, but never more
    /// than the capacity: nothing follows the last value, so its rounding costs
    /// nothing. `aligned - live` is what alignment costs, `capacity - aligned`
    /// is fragmentation, and the three add up to the capacity.
    pub aligned: usize,
}

/// Why a layout is not one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conflict {
    /// Two values share a cell at a step where both are live.
    Overlap(usize, usize),
    /// A value ends past the capacity.
    OutOfBounds(usize),
    /// A value does not start at a multiple of the alignment.
    Misaligned(usize),
    /// A value has no address.
    Missing(usize),
}

/// Place `values` with every address a multiple of `align` (0 counts as 1).
///
/// Two orders are tried, largest value first and earliest value first; each
/// value goes into the smallest hole it fits between the values already placed
/// that are live with it. The smaller result is kept, the first on a tie.
#[must_use]
pub fn layout(values: &[Live], align: usize) -> Layout {
    let align = align.max(1);
    let up = |n: usize| n.next_multiple_of(align);
    let mut by_size: Vec<usize> = (0..values.len()).collect();
    by_size.sort_by_key(|&i| (usize::MAX - values[i].len, values[i].first, i));
    let mut by_time: Vec<usize> = (0..values.len()).collect();
    by_time.sort_by_key(|&i| (values[i].first, usize::MAX - values[i].len, i));

    let place = |order: &[usize]| {
        let mut at = vec![0usize; values.len()];
        let mut placed: Vec<usize> = Vec::new(); // by address
        let mut capacity = 0;
        for &i in order.iter().filter(|&&i| values[i].len > 0) {
            let len = values[i].len;
            let (mut free, mut best) = (0, None::<(usize, usize)>);
            for &p in placed.iter().filter(|&&p| values[p].meets(&values[i])) {
                let hole = at[p].saturating_sub(free);
                if hole >= len && best.is_none_or(|(size, _)| hole < size) {
                    best = Some((hole, free));
                }
                free = free.max(up(at[p] + values[p].len));
            }
            at[i] = best.map_or(free, |(_, start)| start);
            capacity = capacity.max(at[i] + len);
            let rank = placed.partition_point(|&p| at[p] <= at[i]);
            placed.insert(rank, i);
        }
        (at, capacity)
    };
    let (a, b) = (place(&by_size), place(&by_time));
    let (at, capacity) = if b.1 < a.1 { b } else { a };

    // Live cells only grow at a value's first step.
    let most = |size: &dyn Fn(usize) -> usize| {
        let live_at = |step: usize| -> usize {
            values
                .iter()
                .filter(|v| v.first <= step && step <= v.last)
                .map(|v| size(v.len))
                .sum()
        };
        values.iter().map(|v| live_at(v.first)).max().unwrap_or(0)
    };
    Layout {
        at,
        capacity,
        live: most(&|n| n),
        aligned: most(&up).min(capacity),
    }
}

/// Whether `at` gives every value an address and keeps it intact while it is
/// live, aligned and within `capacity`.
///
/// # Errors
/// The first [`Conflict`] in the order of the list.
pub fn check(values: &[Live], at: &[usize], capacity: usize, align: usize) -> Result<(), Conflict> {
    if at.len() < values.len() {
        return Err(Conflict::Missing(at.len()));
    }
    for (i, (v, &a)) in values.iter().zip(at).enumerate() {
        if v.len == 0 {
            continue;
        }
        if a.checked_add(v.len).is_none_or(|end| end > capacity) {
            return Err(Conflict::OutOfBounds(i));
        }
        if a % align.max(1) != 0 {
            return Err(Conflict::Misaligned(i));
        }
        for (j, (w, &b)) in values.iter().zip(at).enumerate().take(i) {
            if w.len > 0 && v.meets(w) && a < b + w.len && b < a + v.len {
                return Err(Conflict::Overlap(j, i));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(len: usize, first: usize, last: usize) -> Live {
        Live { len, first, last }
    }

    #[test]
    fn an_address_is_reused_after_the_last_reader_and_not_before() {
        // A chain: each value is read by the step that writes the next.
        let chain = [live(100, 0, 1), live(100, 1, 2), live(100, 2, 3)];
        let l = layout(&chain, 1);
        assert_eq!((l.capacity, l.live), (200, 200));
        assert_eq!(l.at[0], l.at[2], "the third value takes the first's place");
        assert_ne!(l.at[0], l.at[1]);
        // A residual: the first value is read again at the end.
        let skip = [live(100, 0, 3), live(100, 1, 2), live(100, 2, 3)];
        assert_eq!(layout(&skip, 1).capacity, 300);
    }

    #[test]
    fn alignment_and_fragmentation_are_reported_apart() {
        let l = layout(&[live(10, 0, 0), live(10, 0, 0)], 16);
        assert_eq!((l.live, l.aligned, l.capacity), (20, 26, 26));
        // Nothing follows the last value, so its rounding costs nothing.
        let one = layout(&[live(1, 0, 0)], 16);
        assert_eq!((one.live, one.aligned, one.capacity), (1, 1, 1));
        assert_eq!(l.at, [0, 16]);
        assert_eq!(layout(&[], 16).capacity, 0);
        assert_eq!(layout(&[live(0, 0, 5)], 16).capacity, 0);
    }

    #[test]
    fn random_lives_never_conflict_and_the_same_list_gives_the_same_layout() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n) as usize
        };
        let mut reused = 0;
        for _ in 0..300 {
            let values: Vec<Live> = (0..next(40))
                .map(|_| {
                    let first = next(30);
                    live(next(500), first, first + next(8))
                })
                .collect();
            let align = [1, 8, 16, 64][next(4)];
            let l = layout(&values, align);
            assert_eq!(check(&values, &l.at, l.capacity, align), Ok(()));
            assert!(l.live <= l.aligned && l.aligned <= l.capacity);
            assert_eq!(l, layout(&values, align));
            reused += usize::from(l.capacity < values.iter().map(|v| v.len).sum());
        }
        assert!(reused > 200, "{reused} lists with a reused address");
    }

    #[test]
    fn a_broken_layout_is_named() {
        let v = [live(16, 0, 2), live(16, 2, 3), live(16, 3, 4)];
        assert_eq!(check(&v, &[0, 16, 0], 32, 16), Ok(()));
        assert_eq!(check(&v, &[0, 0, 16], 32, 16), Err(Conflict::Overlap(0, 1)));
        assert_eq!(check(&v, &[0, 15, 0], 32, 1), Err(Conflict::Overlap(0, 1)));
        assert_eq!(check(&v, &[0, 24, 0], 64, 16), Err(Conflict::Misaligned(1)));
        assert_eq!(
            check(&v, &[0, 32, 0], 32, 16),
            Err(Conflict::OutOfBounds(1))
        );
        assert_eq!(check(&v, &[], 32, 16), Err(Conflict::Missing(0)));
        assert_eq!(check(&v, &[0, 16], 32, 16), Err(Conflict::Missing(2)));
    }
}
