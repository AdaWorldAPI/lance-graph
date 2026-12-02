//! Deliberate rebase: thought A over thought B, in memory.
//!
//! Git as the reference: rebasing A onto B gives A′, which holds B's changes
//! with A's behaviour replayed on top of them. Here:
//!
//! - A's behaviour (the participant's recompute hook, as for
//!   [`ThoughtTables::rebase`]) reads B through a [`Checkout`]: a borrowed,
//!   read-only view. Nothing is written while it runs.
//! - A′ is a new thought. Its rows are B's sparse rows plus the rows A's
//!   behaviour concludes over B's view; only rows either touches are written,
//!   and each is stored as a delta over W0 like any other write.
//! - A and B are left as they are. Whether A′ replaces A is the caller's
//!   choice, which is what lets "A over B" be compared with "B over A" before
//!   a squash. The two need not be equal, and that difference is information.
//!
//! Nothing lands. Landing A′ is the ordinary `land` of any thought.

use super::reads::{Checkout, Head};
use super::{Placement, Refusal, RowWrites, ThoughtId, ThoughtTables};

/// What a deliberate rebase did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Onto {
    /// A′ is placed and reads differently from B.
    Kept,
    /// A′ would read exactly as B: A adds nothing over B. Not placed.
    Redundant,
    /// A's behaviour no longer applies over B (`None`), or A′'s placement
    /// refuses a row it would hold. Not placed; for the caller to replan.
    Refused,
}

impl<'a> ThoughtTables<'a> {
    /// Rebase thought `a` onto `b` into the new thought `into`, placed at
    /// `placement`. `behaviour` is A's recompute hook: given A and B's view,
    /// it returns the rows A concludes, or `None` when A's admission
    /// conditions no longer hold over B. `b` may be [`Head::Main`].
    ///
    /// # Errors
    /// [`Refusal::Unplaced`] when `a` or `b` is a thought with no placement;
    /// [`Refusal::AlreadyPlaced`] when `into` is already placed.
    pub fn rebase_onto(
        &mut self,
        a: ThoughtId,
        b: Head,
        into: ThoughtId,
        placement: Placement,
        behaviour: impl FnOnce(ThoughtId, &Checkout<'_, 'a>) -> Option<RowWrites>,
    ) -> Result<Onto, Refusal> {
        self.checkout(Head::Thought(a))?;
        if self.placed(into).is_some() {
            return Err(Refusal::AlreadyPlaced);
        }
        let concluded = behaviour(a, &self.checkout(b)?);
        let Some(concluded) = concluded else {
            return Ok(Onto::Refused);
        };
        // B's own rows, sparse: only the rows B's delta touches.
        let base = self.alloc.base();
        let carried: RowWrites = self
            .delta_ordinals(b)
            .map(|ord| (base[ord as usize].key, self.read_ordinal(b, ord)))
            .collect();
        // One final row per address: A's conclusion replaces B's row, so a
        // placement is judged on what A′ holds, not on B's intermediate row.
        // Addresses resolve to W0 positions and are marked in a bit plane
        // over them; the last conclusion for a position wins. An address
        // outside W0 is kept, so its write refuses as it always did.
        let mut concluded_at = vec![0u64; base.len().div_ceil(64)];
        let mut last: RowWrites = Vec::with_capacity(concluded.len());
        for (addr, row) in concluded.into_iter().rev() {
            if let Ok(o) = self.ordinal(addr) {
                let (w, b) = (o as usize / 64, o % 64);
                if concluded_at[w] >> b & 1 == 1 {
                    continue;
                }
                concluded_at[w] |= 1 << b;
            }
            last.push((addr, row));
        }
        last.reverse();
        let mut rows: RowWrites = carried
            .into_iter()
            .filter(|(addr, _)| {
                self.ordinal(*addr)
                    .is_ok_and(|o| concluded_at[o as usize / 64] >> (o % 64) & 1 == 0)
            })
            .collect();
        rows.extend(last);
        self.place(into, placement)?;
        let wrote = rows
            .iter()
            .all(|(addr, row)| self.write(into, *addr, 0, row).is_ok());
        if !wrote {
            self.discard(into)?;
            return Ok(Onto::Refused);
        }
        if self.diff(b, Head::Thought(into))?.is_empty() {
            self.discard(into)?;
            return Ok(Onto::Redundant);
        }
        Ok(Onto::Kept)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SLOT, TableId, row_bytes};
    use super::*;
    use lance_graph_contract::alpha::AlphaAllocation;
    use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};

    fn thought(index: u8) -> ThoughtId {
        ThoughtId {
            index,
            generation: 0,
        }
    }

    fn base(n: u32) -> Vec<NodeRow> {
        (0..n)
            .map(|i| {
                let mut value = [0u8; 480];
                for (k, b) in value.iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(31).wrapping_add(k as u8);
                }
                NodeRow {
                    key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                    edges: EdgeBlock::default(),
                    value,
                }
            })
            .collect()
    }

    /// Byte 3 of slot `s`.
    fn at(s: usize) -> usize {
        s * SLOT + 3
    }

    fn set(row: &[u8; 512], s: usize, v: u8) -> [u8; 512] {
        let mut r = *row;
        r[at(s)] = v;
        r
    }

    /// Four whole tables: A = 1, B = 2, and two spare for the results.
    fn tables<'a>(alloc: &'a AlphaAllocation<'a>) -> ThoughtTables<'a> {
        let mut tt = ThoughtTables::over(alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        tt.open_table().unwrap();
        tt.open_table().unwrap();
        tt
    }

    /// A's behaviour: in row 1, slot 5 becomes slot 4 + 1, read from the view
    /// it is given. B's behaviour: in row 1, slot 4 becomes slot 5 * 2.
    fn a_rule<'a>(
        rows: &[NodeRow],
    ) -> impl Fn(ThoughtId, &Checkout<'_, 'a>) -> Option<RowWrites> + '_ {
        move |_, view| {
            let r = view.read(rows[1].key).ok()?;
            Some(vec![(rows[1].key, set(&r, 5, r[at(4)].wrapping_add(1)))])
        }
    }
    fn b_rule<'a>(
        rows: &[NodeRow],
    ) -> impl Fn(ThoughtId, &Checkout<'_, 'a>) -> Option<RowWrites> + '_ {
        move |_, view| {
            let r = view.read(rows[1].key).ok()?;
            let r3 = view.read(rows[3].key).ok()?;
            // B also changes row 3, which A's rule never touches.
            Some(vec![
                (rows[1].key, set(&r, 4, r[at(5)].wrapping_mul(2))),
                (rows[3].key, set(&r3, 9, 0x99)),
            ])
        }
    }

    /// Write each thought's own conclusion over W0. Each thought's rows come
    /// from its rule only, so replaying the rule reproduces all of them.
    fn seed(tt: &mut ThoughtTables<'_>, rows: &[NodeRow]) {
        let a = a_rule(rows)(thought(1), &tt.checkout(Head::Main).unwrap()).unwrap();
        for (addr, row) in a {
            tt.write(thought(1), addr, 1, &row).unwrap();
        }
        let b = b_rule(rows)(thought(2), &tt.checkout(Head::Main).unwrap()).unwrap();
        for (addr, row) in b {
            tt.write(thought(2), addr, 1, &row).unwrap();
        }
    }

    /// A over B holds B's rows (row 3 and B's slot 4 of row 1) with A's rule
    /// replayed over B's view; A and B are unchanged.
    #[test]
    fn a_over_b_holds_b_and_replays_a_over_it() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        seed(&mut tt, &rows);
        let before_a = tt.read(thought(1), rows[1].key).unwrap();
        let before_b = tt.read(thought(2), rows[1].key).unwrap();

        let out = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Table(TableId(2)),
                a_rule(&rows),
            )
            .unwrap();
        assert_eq!(out, Onto::Kept);
        let b1 = tt.read(thought(2), rows[1].key).unwrap();
        let expect = set(&b1, 5, b1[at(4)].wrapping_add(1));
        assert_eq!(tt.read(thought(3), rows[1].key).unwrap(), expect);
        assert_eq!(
            tt.read(thought(3), rows[3].key).unwrap(),
            tt.read(thought(2), rows[3].key).unwrap(),
            "A′ carries B's row that A never touched"
        );
        // A′ differs from A over W0: it reads B's slot 4, not W0's.
        assert_ne!(expect, before_a);
        assert_eq!(tt.read(thought(1), rows[1].key).unwrap(), before_a);
        assert_eq!(tt.read(thought(2), rows[1].key).unwrap(), before_b);
        // Rows neither touches still read as W0.
        assert_eq!(
            tt.read(thought(3), rows[0].key).unwrap(),
            row_bytes(&rows[0])
        );
    }

    /// A over B and B over A both carry both changes, but disagree on row 1:
    /// each rule reads the other's slot, so order matters.
    #[test]
    fn a_over_b_and_b_over_a_differ() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        seed(&mut tt, &rows);
        let ab = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Table(TableId(2)),
                a_rule(&rows),
            )
            .unwrap();
        let ba = tt
            .rebase_onto(
                thought(2),
                Head::Thought(thought(1)),
                thought(4),
                Placement::Table(TableId(3)),
                b_rule(&rows),
            )
            .unwrap();
        assert_eq!((ab, ba), (Onto::Kept, Onto::Kept));
        let d = tt
            .diff(Head::Thought(thought(3)), Head::Thought(thought(4)))
            .unwrap();
        assert_eq!(d.materialize_ordinals(), vec![1], "differ on row 1 only");
    }

    /// A concludes nothing B does not already read: redundant, not placed.
    #[test]
    fn a_that_adds_nothing_over_b_is_redundant() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        seed(&mut tt, &rows);
        let out = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Table(TableId(2)),
                |_, view| Some(vec![(rows[3].key, view.read(rows[3].key).ok()?)]),
            )
            .unwrap();
        assert_eq!(out, Onto::Redundant);
        assert_eq!(
            tt.checkout(Head::Thought(thought(3))).err(),
            Some(Refusal::Unplaced)
        );
    }

    /// A's admission fails over B, or A′'s slot placement cannot hold B's
    /// rows: refused, not placed. A over Main is the same call.
    #[test]
    fn refusals_leave_nothing_placed_and_main_is_a_base_too() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        seed(&mut tt, &rows);
        let none = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Table(TableId(2)),
                |_, _| None,
            )
            .unwrap();
        assert_eq!(none, Onto::Refused);
        assert_eq!(
            tt.checkout(Head::Thought(thought(3))).err(),
            Some(Refusal::Unplaced)
        );

        // A slot placement owns slot 5 only; B's row 3 changes slot 9.
        let slot = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Slot(TableId(2), 5),
                a_rule(&rows),
            )
            .unwrap();
        assert_eq!(slot, Onto::Refused);
        assert_eq!(
            tt.checkout(Head::Thought(thought(3))).err(),
            Some(Refusal::Unplaced)
        );

        // Onto main: A′ reads exactly what A reads.
        let main = tt
            .rebase_onto(
                thought(1),
                Head::Main,
                thought(3),
                Placement::Table(TableId(2)),
                a_rule(&rows),
            )
            .unwrap();
        assert_eq!(main, Onto::Kept);
        assert!(
            tt.diff(Head::Thought(thought(1)), Head::Thought(thought(3)))
                .unwrap()
                .is_empty()
        );
    }

    /// A conclusion replaces B's row before placement is checked: A restores
    /// B's rows to W0 and changes only slot 5, so a slot-5 placement keeps it.
    #[test]
    fn a_final_row_inside_the_slot_is_kept_even_when_b_s_row_is_not() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        seed(&mut tt, &rows);
        let w0 = |i: usize| row_bytes(&rows[i]);
        let restore = |_: ThoughtId, _: &Checkout<'_, '_>| {
            Some(vec![
                (rows[1].key, set(&w0(1), 5, 0x55)),
                (rows[3].key, w0(3)),
            ])
        };
        let out = tt
            .rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(3),
                Placement::Slot(TableId(2), 5),
                restore,
            )
            .unwrap();
        assert_eq!(out, Onto::Kept);
        assert_eq!(
            tt.read(thought(3), rows[1].key).unwrap(),
            set(&w0(1), 5, 0x55)
        );
        assert_eq!(tt.read(thought(3), rows[3].key).unwrap(), w0(3));
    }

    /// Unplaced A or B, or an already placed `into`, is an error, not an outcome.
    #[test]
    fn bad_handles_are_errors() {
        let rows = base(6);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = tables(&alloc);
        let p = Placement::Table(TableId(2));
        assert_eq!(
            tt.rebase_onto(
                thought(9),
                Head::Thought(thought(2)),
                thought(3),
                p,
                |_, _| None
            ),
            Err(Refusal::Unplaced)
        );
        assert_eq!(
            tt.rebase_onto(
                thought(1),
                Head::Thought(thought(9)),
                thought(3),
                p,
                |_, _| None
            ),
            Err(Refusal::Unplaced)
        );
        assert_eq!(
            tt.rebase_onto(
                thought(1),
                Head::Thought(thought(2)),
                thought(2),
                p,
                |_, _| None
            ),
            Err(Refusal::AlreadyPlaced)
        );
    }
}
