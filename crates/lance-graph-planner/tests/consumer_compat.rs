//! A consumer of this crate, written against its public interface at
//! `08b8fe103b41` (before #2574). It must compile and pass there and here,
//! byte for byte the same file: `.claude/tools/consumer_compat.sh` runs both.
//! Change this file only by adding to it.

use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_planner::batch_writer::{BatchWriter, CastId};
use lance_graph_planner::persist_sink::{
    persist_cycle, CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta,
    LandedSlot, SweepSlot, WalSink, WriteFailed,
};

/// A sink from outside: it takes the batch by value and moves its fields out.
#[derive(Default)]
struct Store {
    images: Vec<(CycleId, Vec<(u64, Vec<u8>)>)>,
    landings: Vec<SweepSlot>,
}

impl WalSink for Store {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        let DetachedCycleBatch {
            frame,
            landings,
            image,
            batch_hash,
        } = batch;
        self.images.push((frame.cycle, image.into_iter().collect()));
        self.landings.extend(landings);
        Ok(CommitOutcome::Committed {
            version: DatasetVersion(frame.base_version.0 + 1),
            cycle: frame.cycle,
            batch_hash,
        })
    }
    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

fn slot(stream_position: u64, owner: u32, row: u64, payload: &[u8]) -> SweepSlot {
    SweepSlot {
        cycle: CycleId(3),
        stream_position,
        owner,
        row,
        paired_move: None,
        payload: payload.to_vec(),
    }
}

fn frame() -> CycleFrame {
    CycleFrame::new(CycleId(3), DatasetVersion(9))
}

/// The `image` field: read, indexed, iterated by reference and moved out. The
/// last landing of a row in stream order wins, whatever order they came in.
#[test]
fn the_image_field_holds_the_last_payload_of_each_row() {
    let casts = vec![
        slot(5, 1, 7, b"late"),
        slot(2, 1, 9, b"nine"),
        slot(4, 2, 7, b"early"),
        slot(6, 2, 0, b""),
    ];
    let batch = DetachedCycleBatch::freeze(frame(), casts);
    assert_eq!(batch.image.len(), 3);
    assert_eq!(batch.image[&7], b"late".to_vec());
    assert_eq!(batch.image.get(&8), None);
    for (row, payload) in &batch.image {
        let row: &u64 = row;
        let payload: &Vec<u8> = payload;
        assert_eq!(payload.is_empty(), *row == 0);
    }
    let order: Vec<u64> = batch.landings.iter().map(|s| s.stream_position).collect();
    assert_eq!(order, [2, 4, 5, 6]);
    // Moved out of the batch, and still the tree it was: ordered, with ranges.
    let mut moved = batch.image;
    assert_eq!(
        moved.range(1..).map(|(row, _)| *row).collect::<Vec<_>>(),
        [7, 9]
    );
    assert_eq!(moved.pop_first(), Some((0, Vec::new())));
}

/// A batch built field by field, and the hash a store may have written down.
#[test]
fn a_batch_can_be_built_by_hand_and_its_hash_has_not_moved() {
    let frozen = DetachedCycleBatch::freeze(frame(), vec![slot(1, 7, 2, b"abc")]);
    let by_hand = DetachedCycleBatch {
        frame: frame(),
        landings: vec![slot(1, 7, 2, b"abc")],
        image: [(2, b"abc".to_vec())].into_iter().collect(),
        batch_hash: HASH,
    };
    assert_eq!(by_hand, frozen);
}

/// Written down at `08b8fe103b41`.
const HASH: u64 = 11_367_559_065_473_465_702;

#[test]
fn a_foreign_sink_still_takes_the_batch_by_value() {
    let mut store = Store::default();
    let casts = vec![slot(1, 7, 2, b"a"), slot(2, 7, 4, b""), slot(3, 8, 2, b"b")];
    let done = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(persist_cycle(&mut store, frame(), casts))
        .unwrap();
    assert!(matches!(done, CommitOutcome::Committed { .. }));
    assert_eq!(store.images, [(CycleId(3), vec![(2, b"b".to_vec())])]);
    assert_eq!(store.landings.len(), 2, "the move-only cast is not stored");
}

fn mv(mailbox: u32) -> KanbanMove {
    KanbanMove {
        mailbox,
        from: KanbanColumn::Planning,
        to: KanbanColumn::CognitiveWork,
        witness_chain_position: 0,
        exec: ExecTarget::Native,
    }
}

/// `resolve_owner` (#631): the resolver is asked once per mailbox and writer,
/// the first answer stays, any id and any owner are allowed, and nothing of it
/// reaches a cast.
#[test]
fn resolve_owner_asks_once_and_keeps_the_first_answer() {
    let mut w: BatchWriter<&str> = BatchWriter::default();
    let mut asked = Vec::new();
    let ids = [3u32, 0, u32::MAX, 65_536, 3, 65_535, 0, u32::MAX];
    let mut answers = Vec::new();
    for (nth, id) in ids.into_iter().enumerate() {
        answers.push(w.resolve_owner(id, |mailbox| {
            asked.push(mailbox);
            nth as u32
        }));
    }
    assert_eq!(asked, [3, 0, u32::MAX, 65_536, 65_535]);
    let want = [(0, false), (1, false), (2, false), (3, false)];
    assert_eq!(answers[..4], want);
    assert_eq!(answers[4..], [(0, true), (5, false), (1, true), (2, true)]);
    let cast = w.cast(3, vec![mv(3)], "p");
    assert_eq!(w.on_behalf_of(cast), Some(3), "not the resolved 0");
    drop(w.drain_pending_payloads());
    assert_eq!(w.resolve_owner(3, |_| 99), (0, true), "a drain keeps it");
    let mut other: BatchWriter<&str> = BatchWriter::new();
    assert_eq!(other.resolve_owner(3, |_| 99), (99, false), "per writer");
}

/// A resolver that panics leaves no answer behind.
#[test]
fn a_resolver_that_panics_is_asked_again() {
    let mut w: BatchWriter<()> = BatchWriter::new();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.resolve_owner(5, |_| panic!("no answer"))
    }));
    assert!(failed.is_err());
    assert_eq!(w.resolve_owner(5, |_| 6), (6, false));
}

#[test]
fn casts_are_numbered_read_back_and_drained_in_order() {
    let mut w: BatchWriter<u8> = BatchWriter::new();
    let first = w.cast(7, vec![mv(7), mv(7)], 1);
    let second = w.cast(8, vec![], 2);
    assert_eq!((first, second), (CastId(0), CastId(1)));
    assert_eq!(w.casts(), [first, second]);
    assert_eq!(w.intent_moves(first).map(<[_]>::len), Some(2));
    assert_eq!(w.intent_moves(second), Some(&[][..]));
    let mut half = w.drain_pending_payloads();
    assert_eq!(half.next(), Some((first, 1)));
    drop(half);
    assert_eq!(w.drain_pending_payloads().count(), 0);
    let third = w.cast(9, vec![], 3);
    let drained: Vec<(CastId, u8)> = w.drain_pending_payloads().collect();
    assert_eq!(drained, [(third, 3)]);
    assert_eq!(w.on_behalf_of(CastId(u64::MAX)), None);
}

fn is_send_and_sync<T: Send + Sync + std::panic::UnwindSafe + Unpin>() {}

#[test]
fn the_types_cross_threads() {
    is_send_and_sync::<BatchWriter<Vec<u8>>>();
    is_send_and_sync::<DetachedCycleBatch>();
}
