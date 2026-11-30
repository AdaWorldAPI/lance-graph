//! M2 (cognitive-polyfill reconciliation §9, slice 2): the resident read in
//! place. `ThoughtTables::view` borrows the base row and the delta; `read`,
//! which copies and may allocate, is its oracle.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{
    LANES, Placement, Refusal, RowDelta, SLOT, SLOTS, ThoughtTables, row_bytes,
};

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

/// Counts allocations made on the current thread, so parallel tests do not
/// disturb one another's counts.
struct Counting;

// SAFETY: forwards every call to the system allocator unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same layout contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(f: impl FnOnce()) -> u64 {
    let before = ALLOCS.with(Cell::get);
    f();
    ALLOCS.with(Cell::get) - before
}

fn thought(index: u8, generation: u32) -> Slot {
    Slot { index, generation }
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

fn changed(r: &NodeRow, slots: &[usize], x: u8) -> [u8; 512] {
    let mut b = row_bytes(r);
    for &s in slots {
        b[s * SLOT + 3] ^= x;
        b[s * SLOT + 11] ^= x.rotate_left(3);
    }
    b
}

/// One whole-table thought (1) and two slot thoughts (2, 3) sharing a table,
/// each writing some rows and leaving others untouched.
fn fixture<'a>(alloc: &'a AlphaAllocation<'a>) -> ThoughtTables<'a> {
    let mut tt = ThoughtTables::over(alloc, 1);
    let whole = tt.open_table().unwrap();
    let shared = tt.open_table().unwrap();
    tt.place(thought(1, 0), Placement::Table(whole)).unwrap();
    tt.place(thought(2, 0), Placement::Slot(shared, 5)).unwrap();
    tt.place(thought(3, 0), Placement::Slot(shared, 9)).unwrap();
    let r = alloc.base();
    tt.write(
        thought(1, 0),
        r[1].key,
        1,
        &changed(&r[1], &[1, 4, 31], 0x5A),
    )
    .unwrap();
    tt.write(thought(1, 0), r[3].key, 1, &changed(&r[3], &[2], 0x01))
        .unwrap();
    tt.write(thought(2, 0), r[1].key, 1, &changed(&r[1], &[5], 0x77))
        .unwrap();
    tt.write(thought(3, 0), r[1].key, 1, &changed(&r[1], &[9], 0x33))
        .unwrap();
    tt.write(thought(3, 0), r[2].key, 1, &changed(&r[2], &[9], 0x10))
        .unwrap();
    tt
}

/// Byte-equal to `read` for every thought, row and slot, written or not.
#[test]
fn view_reads_what_read_reads() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    let mut nonzero = 0;
    for t in 1..=3 {
        for r in &rows {
            let read = tt.read(thought(t, 0), r.key).unwrap();
            let view = tt.view(thought(t, 0), r.key).unwrap();
            let mut copied = [0u8; 512];
            view.copy_to(&mut copied);
            assert_eq!(copied, read, "thought {t}");
            for s in 0..SLOTS {
                assert_eq!(
                    view.slot(s).unwrap()[..],
                    read[s * SLOT..(s + 1) * SLOT],
                    "thought {t}, slot {s}"
                );
            }
            assert_eq!(view.slot(SLOTS), None);
            let expected = RowDelta::between(&row_bytes(r), &read).map_or(0, |d| d.slots);
            assert_eq!(view.changed(), expected, "thought {t}");
            nonzero += u32::from(expected != 0);
        }
    }
    // The fixture must exercise changed rows, not only the base.
    // Thought 1 changed rows 1 and 3, thought 2 row 1, thought 3 rows 1 and 2.
    assert_eq!(nonzero, 5);
}

/// A slot thought sees only its own slot of a shared table: thought 2 does
/// not see thought 3's slot 9 on row 1, and the reverse.
#[test]
fn view_keeps_shared_slots_apart() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    assert_eq!(
        tt.view(thought(2, 0), rows[1].key).unwrap().changed(),
        1 << 5
    );
    assert_eq!(
        tt.view(thought(3, 0), rows[1].key).unwrap().changed(),
        1 << 9
    );
}

/// A discarded handle, and the same slot index under a newer generation, are
/// refused; once the new generation is placed it reads the base, not the
/// former thought's deltas.
#[test]
fn view_refuses_stale_and_unplaced_handles() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = fixture(&alloc);
    let addr = rows[1].key;
    assert_ne!(tt.view(thought(1, 0), addr).unwrap().changed(), 0);
    tt.discard(thought(1, 0)).unwrap();
    assert_eq!(tt.view(thought(1, 0), addr).err(), Some(Refusal::Unplaced));
    assert_eq!(tt.view(thought(1, 1), addr).err(), Some(Refusal::Unplaced));
    let t = tt.open_table().unwrap();
    tt.place(thought(1, 1), Placement::Table(t)).unwrap();
    let fresh = tt.view(thought(1, 1), addr).unwrap();
    assert_eq!(fresh.changed(), 0);
    assert!(std::ptr::eq(fresh.base(), &rows[1]));
}

#[test]
fn view_refuses_an_address_outside_the_base() {
    let rows = base(5);
    let other = base(6);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    assert_eq!(
        tt.view(thought(1, 0), other[5].key).err(),
        Some(Refusal::Unallocated)
    );
}

/// The view allocates nothing; `read` on a written row does, which is what
/// makes the zero a measurement and not an artefact of the counter.
#[test]
fn view_allocates_nothing_where_read_allocates() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    let read = allocations_during(|| {
        std::hint::black_box(tt.read(thought(1, 0), rows[1].key).unwrap());
    });
    assert!(read > 0, "the counter must see read's allocation");
    let viewed = allocations_during(|| {
        for t in 1..=3 {
            for r in &rows {
                let v = tt.view(thought(t, 0), r.key).unwrap();
                std::hint::black_box(v.changed());
                for s in 0..SLOTS {
                    std::hint::black_box(v.slot(s));
                }
                let mut out = [0u8; 512];
                v.copy_to(&mut out);
                std::hint::black_box(out);
            }
        }
    });
    assert_eq!(viewed, 0);
}

/// The W word of a row equals the oracle built from `read`: bit `w` set when
/// the thought at lane `w` reads the row differently from the base.
#[test]
fn changed_lanes_is_the_w_word_of_the_row() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    let mut words = 0;
    for r in &rows {
        let oracle = (1..=3u8)
            .filter(|&t| tt.read(thought(t, 0), r.key).unwrap() != row_bytes(r))
            .fold(0u64, |m, t| m | 1 << t);
        assert_eq!(tt.changed_lanes(r.key).unwrap(), oracle);
        words |= oracle;
    }
    assert_eq!(words, 0b1110, "every lane changed some row");
    assert_eq!(tt.changed_lanes(rows[1].key).unwrap(), 0b1110);
    assert_eq!(tt.changed_lanes(rows[0].key).unwrap(), 0);
}

/// A discarded thought leaves the word; an address outside the base is
/// refused, not read as "no lane changed".
#[test]
fn changed_lanes_follows_discard_and_refuses_absent_rows() {
    let rows = base(5);
    let other = base(6);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = fixture(&alloc);
    tt.discard(thought(1, 0)).unwrap();
    assert_eq!(tt.changed_lanes(rows[1].key).unwrap(), 0b1100);
    assert_eq!(tt.changed_lanes(other[5].key), Err(Refusal::Unallocated));
}

/// The W coordinate is 6 bits: a slot index past 63 has no lane.
#[test]
fn a_thought_past_the_last_lane_is_refused() {
    let rows = base(2);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let t = tt.open_table().unwrap();
    assert_eq!(
        tt.place(thought(LANES as u8, 0), Placement::Table(t)),
        Err(Refusal::OverBudget)
    );
    tt.place(thought(LANES as u8 - 1, 0), Placement::Table(t))
        .unwrap();
}

/// The word allocates nothing.
#[test]
fn changed_lanes_allocates_nothing() {
    let rows = base(5);
    let alloc = AlphaAllocation::over(&rows);
    let tt = fixture(&alloc);
    let n = allocations_during(|| {
        for r in &rows {
            std::hint::black_box(tt.changed_lanes(r.key).unwrap());
        }
    });
    assert_eq!(n, 0);
}
