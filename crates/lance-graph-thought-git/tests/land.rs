//! Landing a resident thought through the canonical write path: the casts
//! `ThoughtTables::land` builds go through `persist_cycle` into a `WalSink`
//! (in memory here; `LanceCycleWriter` in production), and the survivors are
//! rebased onto the W0 that results.

use std::collections::BTreeMap;

use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_planner::persist_sink::{
    persist_cycle, CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta,
    LandedSlot, WalSink, WriteFailed,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{row_bytes, Placement, Refusal, ThoughtTables, SLOT};

const OWNER: u32 = 7;

/// The commit semantics the sink contract states: fence on the base, one
/// version per commit, the coalesced image kept per cycle. No payload checks
/// beyond what the test asserts itself.
struct MemWal {
    head: DatasetVersion,
    images: Vec<(CycleId, BTreeMap<u64, Vec<u8>>)>,
}

impl WalSink for MemWal {
    async fn commit_cycle(
        &mut self,
        batch: &DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        if batch.frame.base_version != self.head {
            return Err(CommitError::Fenced {
                current_head: self.head,
            });
        }
        self.head = DatasetVersion(self.head.0 + 1);
        let image = batch.image().map(|(r, p)| (r, p.to_vec())).collect();
        self.images.push((batch.frame.cycle, image));
        Ok(CommitOutcome::Committed {
            version: self.head,
            cycle: batch.frame.cycle,
            batch_hash: batch.batch_hash,
        })
    }

    async fn scan_sealed(
        &self,
        _after_cycle: Option<CycleId>,
    ) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

fn run<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f)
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

fn thought(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

fn changed(r: &NodeRow, slot: usize, x: u8) -> [u8; 512] {
    let mut b = row_bytes(r);
    b[slot * SLOT + 3] ^= x;
    b
}

/// FAILS IF: a landed row's payload is not the full row the thought reads, a
/// row the thought left as W0 is cast, the cycle does not commit exactly once,
/// the landed thought survives, or a surviving thought does not see the land
/// after the rebase.
#[test]
fn a_landed_thought_commits_once_and_survivors_rebase_onto_it() {
    let w0 = base(8);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let (ta, tb) = (tt.open_table().unwrap(), tt.open_table().unwrap());
    tt.place(thought(1), Placement::Table(ta)).unwrap();
    tt.place(thought(2), Placement::Table(tb)).unwrap();
    let a2 = changed(&w0[2], 7, 0x11);
    let a5 = changed(&w0[5], 31, 0x22);
    tt.write(thought(1), w0[2].key, 1, &a2).unwrap();
    tt.write(thought(1), w0[5].key, 1, &a5).unwrap();
    // Written, then written back: nothing to land for row 6.
    tt.write(thought(1), w0[6].key, 1, &changed(&w0[6], 4, 0x33))
        .unwrap();
    tt.write(thought(1), w0[6].key, 1, &row_bytes(&w0[6]))
        .unwrap();
    // Thought 2 changes slot 9 of row 2, which thought 1 also changes.
    tt.write(thought(2), w0[2].key, 1, &changed(&w0[2], 9, 0x44))
        .unwrap();

    let casts = tt.land(thought(1), CycleId(1), OWNER, 100).unwrap();
    assert_eq!(casts.iter().map(|c| c.row).collect::<Vec<_>>(), [2, 5]);
    assert_eq!(
        casts.iter().map(|c| c.stream_position).collect::<Vec<_>>(),
        [100, 101]
    );
    assert_eq!(casts[0].payload, a2.to_vec());
    assert_eq!(casts[1].payload, a5.to_vec());
    // Not discarded before the writer settles.
    assert_eq!(tt.read(thought(1), w0[2].key).unwrap(), a2);

    let mut wal = MemWal {
        head: DatasetVersion(4),
        images: Vec::new(),
    };
    let frame = CycleFrame::new(CycleId(1), wal.head);
    let outcome = run(persist_cycle(&mut wal, frame, casts)).unwrap();
    assert!(
        matches!(outcome, CommitOutcome::Committed { version, .. } if version == DatasetVersion(5)),
        "{outcome:?}"
    );
    assert_eq!(wal.images.len(), 1);
    // Settled: the caller discards the landed thought.
    tt.discard(thought(1)).unwrap();
    assert_eq!(tt.read(thought(1), w0[2].key), Err(Refusal::Unplaced));

    // W0's next version is the sealed image over the old one.
    let mut next_w0 = w0.clone();
    for (&row, payload) in &wal.images[0].1 {
        let r = &mut next_w0[row as usize];
        r.edges.as_bytes_mut().copy_from_slice(&payload[16..32]);
        r.value.copy_from_slice(&payload[32..512]);
    }
    assert_eq!(row_bytes(&next_w0[2]), a2);

    // The survivor is replayed against the new W0: its own slot over the land.
    let alloc2 = AlphaAllocation::over(&next_w0);
    let (next, kept, redundant, refused) = tt.rebase(&alloc2, 2, |t, a| {
        (t.index == 2).then(|| vec![(a.base()[2].key, changed(&a.base()[2], 9, 0x44))])
    });
    assert_eq!((kept, redundant, refused), (1 << 2, 0, 0));
    assert_eq!(
        next.read(thought(2), next_w0[2].key).unwrap(),
        changed(&next_w0[2], 9, 0x44)
    );
}

/// FAILS IF: a thought that ends equal to W0 casts anything, or an empty land
/// reaches the sink.
#[test]
fn a_thought_equal_to_w0_lands_nothing() {
    let w0 = base(4);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let t = tt.open_table().unwrap();
    tt.place(thought(3), Placement::Table(t)).unwrap();
    tt.write(thought(3), w0[1].key, 1, &row_bytes(&w0[1]))
        .unwrap();
    let casts = tt.land(thought(3), CycleId(1), OWNER, 0).unwrap();
    assert!(casts.is_empty());
    let mut wal = MemWal {
        head: DatasetVersion(9),
        images: Vec::new(),
    };
    let frame = CycleFrame::new(CycleId(1), wal.head);
    let outcome = run(persist_cycle(&mut wal, frame, casts)).unwrap();
    assert_eq!(
        outcome,
        CommitOutcome::NoChange {
            head: DatasetVersion(9)
        }
    );
    assert!(wal.images.is_empty());
}

/// FAILS IF: a fenced landing has lost the thought (it must still be placed and
/// read what it wrote), or landing it again at the current head does not
/// commit.
#[test]
fn a_fenced_land_keeps_the_thought_for_a_retry() {
    let w0 = base(4);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let t = tt.open_table().unwrap();
    tt.place(thought(4), Placement::Table(t)).unwrap();
    let a = changed(&w0[1], 5, 0x55);
    tt.write(thought(4), w0[1].key, 1, &a).unwrap();

    // Another landing moved the head: the frame's base is stale.
    let mut wal = MemWal {
        head: DatasetVersion(6),
        images: Vec::new(),
    };
    let stale = CycleFrame::new(CycleId(1), DatasetVersion(5));
    let casts = tt.land(thought(4), CycleId(1), OWNER, 0).unwrap();
    let err = run(persist_cycle(&mut wal, stale, casts)).unwrap_err();
    assert!(format!("{err:?}").contains("Fenced"), "{err:?}");
    assert!(wal.images.is_empty());
    assert_eq!(
        tt.read(thought(4), w0[1].key).unwrap(),
        a,
        "the thought survived"
    );

    // Regenerate against the current head and land again.
    let frame = CycleFrame::new(CycleId(1), wal.head);
    let casts = tt.land(thought(4), CycleId(1), OWNER, 0).unwrap();
    let outcome = run(persist_cycle(&mut wal, frame, casts)).unwrap();
    assert!(
        matches!(outcome, CommitOutcome::Committed { .. }),
        "{outcome:?}"
    );
    assert_eq!(wal.images[0].1[&1], a.to_vec());
}
