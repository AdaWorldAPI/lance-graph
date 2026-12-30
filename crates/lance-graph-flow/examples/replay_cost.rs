//! What one replay costs: a landing moves W0, and the live thoughts are worked
//! out over the new one. The parts are timed apart: writing the landed rows
//! into the W0 in memory, the address index over it, and thinking again. With
//! the `lance` feature also what is only paid at the start of a process or
//! after somebody else's landing: reading the rows from the store.
//!
//! The answer is checked in every round, outside the timed parts.
//!
//! `cargo run --release --features cycle --example replay_cost`

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use causal_edge::CausalEdge64;
use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::method::{method_id, QS};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn as K, KanbanMove};
use lance_graph_contract::revision::RevisionVerdict;
use lance_graph_contract::scheduler::DatasetVersion as V;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_dt64::rubicon::{register_rubicon, RubiconView};
use lance_graph_dt64::MethodRef;
use lance_graph_flow::cycle::{Board, Landing, Rows, Thinking, ThoughtCycle, W0Source};
use lance_graph_flow::resident::{ResidentW0, W0Log};
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, WalSink,
    WriteFailed,
};
use lance_graph_thought_git::spaces::reads::{Checkout, Head};
use lance_graph_thought_git::spaces::row_bytes;

/// The byte a thought writes and the byte a landing changes.
const SAID: usize = 200;
const TAG: usize = 300;

struct Owner(MailboxId, K);

impl MailboxSoaView for Owner {
    fn mailbox_id(&self) -> MailboxId {
        self.0
    }
    fn n_rows(&self) -> usize {
        0
    }
    fn w_slot(&self) -> u8 {
        0
    }
    fn current_cycle(&self) -> u32 {
        0
    }
    fn phase(&self) -> K {
        self.1
    }
    fn energy(&self) -> &[f32] {
        &[]
    }
    fn edges_raw(&self) -> &[u64] {
        &[]
    }
    fn meta_raw(&self) -> &[u32] {
        &[]
    }
    fn entity_type(&self) -> &[u16] {
        &[]
    }
}

impl MailboxSoaOwner for Owner {
    fn advance_phase(&mut self, to: K) -> KanbanMove {
        let from = std::mem::replace(&mut self.1, to);
        KanbanMove {
            mailbox: self.0,
            from,
            to,
            witness_chain_position: 0,
            exec: ExecTarget::Native,
        }
    }
}

/// Nothing is sealed here and nothing is read: the landings are handed over.
struct Nowhere;

impl WalSink for Nowhere {
    async fn commit_cycle(&mut self, _: &DetachedCycleBatch) -> Result<CommitOutcome, CommitError> {
        unreachable!("no thought lands")
    }
    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

impl W0Log for Nowhere {
    type Error = ();
    async fn landed(&mut self, _: V, _: V, _: &mut dyn FnMut(u64, &[u8])) -> Result<(), ()> {
        unreachable!("the board published it")
    }
}

/// Every method changes one byte of the row a landing also changes.
struct Mind(usize, Vec<MethodRef>);

impl Thinking for Mind {
    fn think(&mut self, m: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
        let said = self.1.iter().position(|g| g == m)?;
        let mut row = row_bytes(&w0[self.0]);
        row[SAID] = 100 + said as u8;
        Some(vec![(w0[self.0].key, row)])
    }
    fn observe(
        &mut self,
        _: &MethodRef,
        _: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)> {
        unreachable!("no mailbox is evaluated")
    }
}

fn base(n: usize) -> Vec<NodeRow> {
    let key = |i| NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i);
    (0..n as u32)
        .map(|i| NodeRow {
            key: key(i),
            edges: EdgeBlock::default(),
            value: [0; 480],
        })
        .collect()
}

/// `dirty` rows, evenly spread and the first among them, tagged with `tag`.
fn landing(rows: &[NodeRow], dirty: usize, version: u64, tag: u8) -> Landing {
    let image = |row: usize| {
        let mut b = row_bytes(&rows[row]);
        b[TAG] = tag;
        (row as u64, b.to_vec())
    };
    Landing {
        version: V(version),
        rows: (0..dirty)
            .map(|i| image(i * (rows.len() / dirty)))
            .collect(),
    }
}

/// The lowest and the middle one of the samples, in µs.
fn low_mid(mut ns: Vec<u128>) -> String {
    ns.sort_unstable();
    let us = |n: u128| n as f64 / 1e3;
    format!("{:>9.2} {:>9.2}", us(ns[0]), us(ns[ns.len() / 2]))
}

fn source_rows(rt: &tokio::runtime::Runtime, s: &mut ResidentW0<Nowhere>) -> Arc<[NodeRow]> {
    rt.block_on(s.rows(s.at())).unwrap()
}

fn replay(w: &World, n: usize, dirty: usize, mailboxes: u32, rounds: usize) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let original = base(n);
    let mut source = ResidentW0::new(original.clone(), V(0), Nowhere);
    let w0 = AlphaAllocation::over(&original);
    let methods: Vec<_> = (0..4)
        .map(|item| w.store.method_ref(CLASS, method_id(item, QS[0])).unwrap())
        .collect();
    let fleet: HashMap<_, _> = (0..mailboxes)
        .map(|id| (id, Owner(id, K::Planning)))
        .collect();
    let mut b = Board::new(Nowhere, fleet, V(0), CycleId(0), 0);
    for id in 0..mailboxes {
        let cycle = ThoughtCycle::new(&w.store, &w0, id, methods.clone()).unwrap();
        b = b.with(cycle, Mind(0, methods.clone()));
    }
    let moved = rt.block_on(b.step()).unwrap();
    assert_eq!(moved.len(), mailboxes as usize);
    let mut parked = b.park();
    let mut index = AlphaAllocation::over(&source_rows(&rt, &mut source)).into_index();
    let mut parts: [Vec<u128>; 4] = Default::default();
    for round in 0..rounds {
        let tag = round as u8 ^ 0x5A;
        source.landed(landing(&original, dirty, round as u64 + 1, tag));
        let start = Instant::now();
        let rows = rt.block_on(source.rows(V(round as u64 + 1))).unwrap();
        let written = Instant::now();
        let w0 = AlphaAllocation::with_index(&rows, index);
        let indexed = Instant::now();
        let board = parked.over(&w0).unwrap_or_else(|e| panic!("{e:?}"));
        let thought = Instant::now();
        for (part, t) in parts.iter_mut().zip([
            written - start,
            indexed - written,
            thought - indexed,
            thought - start,
        ]) {
            part.push(t.as_nanos());
        }
        for id in 0..mailboxes {
            let mind = board.mind(id).unwrap();
            assert_eq!(mind.thoughts().len(), methods.len());
            for (said, t) in mind.thoughts().iter().enumerate() {
                let read = mind.tables().checkout(Head::Thought(t.slot)).unwrap();
                let row = read.read(rows[0].key).unwrap();
                assert_eq!((row[SAID], row[TAG]), (100 + said as u8, tag));
            }
        }
        parked = board.park();
        index = w0.into_index();
    }
    let fresh = (0..9).map(|_| {
        let t = Instant::now();
        assert_eq!(AlphaAllocation::over(&original).len(), n);
        t.elapsed().as_nanos()
    });
    let fresh = low_mid(fresh.collect());
    let [write, index, think, all] = parts.map(low_mid);
    let live = mailboxes as usize * methods.len();
    println!("{n:>6} {dirty:>6} {live:>6} | {write} | {index} | {think} | {all} | {fresh}");
}

#[cfg(feature = "lance")]
fn from_lance(n: usize, dirty: usize, versions: u64) {
    use lance_graph::graph::cycle_sink::{LanceCycleWriter, LandedImages};
    use lance_graph_planner::persist_sink::{persist_cycle, CycleFrame, SweepSlot};
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("w0.lance");
    let path = path.to_str().unwrap();
    let original = base(n);
    let mut position = 0;
    let head = rt.block_on(async {
        let mut writer = LanceCycleWriter::open(path).await.unwrap();
        for v in 1..=versions {
            let landing = landing(&original, dirty, v, v as u8);
            let casts = landing.rows.into_iter().map(|(row, payload)| {
                position += 1;
                SweepSlot {
                    cycle: CycleId(v),
                    stream_position: position,
                    owner: 7,
                    row,
                    paired_move: None,
                    payload,
                }
            });
            let frame = CycleFrame::new(CycleId(v), writer.head());
            persist_cycle(&mut writer, frame, casts.collect())
                .await
                .unwrap();
        }
        writer.head()
    });
    let (mut start, mut one) = (Vec::new(), Vec::new());
    for _ in 0..9 {
        for (after, into) in [(0, &mut start), (head.0 - 1, &mut one)] {
            let mut log = LandedImages::new(path);
            if after > 0 {
                // A reader that already runs has read up to here.
                let mut none = |_: u64, _: &[u8]| {};
                rt.block_on(log.read(V(after - 1), V(after), &mut none))
                    .unwrap();
            }
            let mut source = ResidentW0::new(original.clone(), V(after), log);
            let t = Instant::now();
            let rows = rt.block_on(source.rows(head)).unwrap();
            into.push(t.elapsed().as_nanos());
            assert_eq!(row_bytes(&rows[0])[TAG], versions as u8);
        }
    }
    let (start, one) = (low_mid(start), low_mid(one));
    println!("{n:>6} {dirty:>6} {versions:>6} | {start} | {one}");
}

fn main() {
    let mut w = World::new();
    register_rubicon(&mut w.store, &RubiconView::new()).unwrap();
    println!("one replay, µs (lowest, middle)");
    println!("  rows  dirty   live | write the rows      | index               | think again         | all                 | index built anew, only at the start");
    for n in [1024, 65_536] {
        for dirty in [1, n / 64] {
            for mailboxes in [1, 8] {
                replay(&w, n, dirty, mailboxes, 200);
            }
        }
    }
    #[cfg(feature = "lance")]
    {
        println!("read from Lance, µs (lowest, middle); reported, not gates");
        println!("  rows  dirty  versions | at the start        | one landing of somebody else");
        for (n, dirty, versions) in [(1024, 16, 10), (65_536, 1024, 10), (65_536, 16, 200)] {
            from_lance(n, dirty, versions);
        }
    }
}
