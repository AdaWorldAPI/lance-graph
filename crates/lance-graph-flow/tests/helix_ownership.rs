//! KIMI-HELIX-WRITER-01-B — Flow ownership, reconstruction, and failure-path
//! witnesses across the complete board -> driver -> sink -> W0-log loop.
//!
//! These tests exercise the shipped `Board` state machine (`cycle.rs`),
//! `ResidentW0` (`resident.rs`), `ThoughtTables::land` re-projection and
//! `RowDelta` — no parallel writer or shadow ledger is introduced.

use std::sync::{Arc, Mutex};

use causal_edge::edge::{CausalEdge64, InferenceType};
use causal_edge::pearl::CausalMask;
use causal_edge::plasticity::PlasticityState;
use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::method::{method_id, QS};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn as K, KanbanMove};
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_contract::scheduler::DatasetVersion as V;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_dt64::rubicon::{register_rubicon, RubiconView};
use lance_graph_dt64::MethodRef;
use lance_graph_flow::cycle::{Board, Rows, StepError, Thinking, ThoughtCycle, W0Source};
use lance_graph_flow::overlay::Overlay;
use lance_graph_flow::resident::{ResidentW0, W0Log};
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot,
    SweepSlot, WalSink, WriteFailed,
};
use lance_graph_supervisor::cycle_driver::{
    seal_cycle, CycleError, MailboxFleet, SealRecovery, SealedCycle,
};
use lance_graph_thought_git::slots::Eviction;
use lance_graph_thought_git::spaces::reads::Checkout;
use lance_graph_thought_git::spaces::{row_bytes, Placement, RowDelta, TableId, ThoughtTables};

const BOX: MailboxId = 7;
const ROW: usize = 2;
const BYTE: usize = 200;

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

struct VecFleet(Vec<(MailboxId, Owner)>);

impl VecFleet {
    fn of(ids: &[MailboxId]) -> Self {
        Self(ids.iter().map(|&id| (id, Owner(id, K::Planning))).collect())
    }

    fn phase(&self, id: MailboxId) -> K {
        self.0
            .iter()
            .find(|(mid, _)| *mid == id)
            .map(|(_, o)| o.1)
            .expect("mailbox registered")
    }
}

impl MailboxFleet for VecFleet {
    type Owner = Owner;

    fn owner(&self, id: MailboxId) -> Option<&Owner> {
        self.0.iter().find(|(mid, _)| *mid == id).map(|(_, o)| o)
    }

    fn owner_mut(&mut self, id: MailboxId) -> Option<&mut Owner> {
        self.0
            .iter_mut()
            .find(|(mid, _)| *mid == id)
            .map(|(_, o)| o)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    IoBeforePublish,
    LoseAckAfterPublish,
}

struct CommitRec {
    cycle: CycleId,
    base: V,
    version: V,
    hash: u64,
    image: Vec<(u64, Vec<u8>)>,
}

#[derive(Default)]
struct WalInner {
    head: u64,
    appends: usize,
    commits: Vec<CommitRec>,
    meta_landings: Vec<LandedSlot>,
    fault: Option<Fault>,
}

/// Cloneable handle to one in-memory store so the caller retains a read handle
/// after moving a clone into `Board` (and even after dropping `Board`).
#[derive(Default, Clone)]
struct SharedWal(Arc<Mutex<WalInner>>);

impl SharedWal {
    fn fail_next(&self, fault: Fault) {
        self.0.lock().unwrap().fault = Some(fault);
    }

    fn appends(&self) -> usize {
        self.0.lock().unwrap().appends
    }
}

impl WalSink for SharedWal {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        let mut st = self.0.lock().unwrap();
        if let Some(rec) = st.commits.iter().find(|r| r.cycle == batch.frame.cycle) {
            return if rec.hash == batch.batch_hash {
                Ok(CommitOutcome::Reconciled {
                    current_head: V(st.head),
                    cycle: batch.frame.cycle,
                    batch_hash: batch.batch_hash,
                })
            } else {
                Err(CommitError::HashConflict {
                    cycle: batch.frame.cycle,
                    stored_hash: rec.hash,
                    offered_hash: batch.batch_hash,
                })
            };
        }
        let fault = st.fault.take();
        if fault == Some(Fault::IoBeforePublish) {
            // Transport drops `batch` here: its payload buffers are gone.
            return Err(CommitError::Io(WriteFailed(
                "transport dropped batch".into(),
            )));
        }
        if batch.frame.base_version != V(st.head) {
            return Err(CommitError::Fenced {
                current_head: V(st.head),
            });
        }
        let image: Vec<(u64, Vec<u8>)> = batch.image().map(|(r, p)| (r, p.to_vec())).collect();
        let cycle = batch.frame.cycle;
        let hash = batch.batch_hash;
        let base = batch.frame.base_version;
        for s in &batch.landings {
            st.meta_landings.push(LandedSlot {
                cycle: s.cycle,
                slot: SweepSlot {
                    payload: Vec::new(),
                    ..s.clone()
                },
            });
        }
        st.head += 1;
        let version = V(st.head);
        st.appends += 1;
        st.commits.push(CommitRec {
            cycle,
            base,
            version,
            hash,
            image,
        });
        if fault == Some(Fault::LoseAckAfterPublish) {
            return Err(CommitError::Ambiguous {
                cycle,
                batch_hash: hash,
                cause: "injected lost acknowledgement after publish".into(),
            });
        }
        Ok(CommitOutcome::Committed {
            version,
            cycle,
            batch_hash: hash,
        })
    }

    async fn scan_sealed(&self, after: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .meta_landings
            .iter()
            .filter(|l| after.is_none_or(|c| l.cycle > c))
            .map(|l| LandedSlot {
                cycle: l.cycle,
                slot: SweepSlot {
                    payload: Vec::new(),
                    ..l.slot.clone()
                },
            })
            .collect())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .commits
            .iter()
            .map(|c| FrameMeta {
                cycle: c.cycle,
                base_version: c.base,
                batch_hash: c.hash,
            })
            .collect())
    }
}

impl W0Log for SharedWal {
    type Error = WriteFailed;

    async fn landed(
        &mut self,
        after: V,
        at: V,
        each: &mut dyn FnMut(u64, &[u8]),
    ) -> Result<(), Self::Error> {
        for c in self.0.lock().unwrap().commits.iter() {
            if c.version > after && c.version <= at {
                for (row, bytes) in &c.image {
                    each(*row, bytes);
                }
            }
        }
        Ok(())
    }
}

struct Mind {
    at: (usize, usize),
    guess: Vec<(MethodRef, u8)>,
    seen: Option<u8>,
}

impl Thinking for Mind {
    fn think(&mut self, m: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
        let (_, byte) = self.guess.iter().find(|(g, _)| g == m)?;
        let (at, b) = self.at;
        let mut row = row_bytes(&w0[at]);
        row[b] = *byte;
        Some(vec![(w0[at].key, row)])
    }

    fn observe(
        &mut self,
        _m: &MethodRef,
        predicted: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)> {
        let key = rows()[self.at.0].key;
        let said = predicted.read(key).ok()?[self.at.1];
        if self.seen.is_some_and(|s| s != said) {
            return None;
        }
        let belief = CausalEdge64::pack(
            0,
            0,
            0,
            200,
            200,
            CausalMask::None,
            Default::default(),
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        );
        Some((
            belief,
            RevisionVerdict {
                effect: EvidentialEffect::IncreaseEligible,
                counterfactual: CounterfactualVerdict::Necessary,
            },
        ))
    }
}

fn rows() -> Vec<NodeRow> {
    (0..8u32)
        .map(|i| NodeRow {
            key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
            edges: EdgeBlock::default(),
            value: [i as u8; 480],
        })
        .collect()
}

fn world() -> World {
    let mut w = World::new();
    register_rubicon(&mut w.store, &RubiconView::new()).unwrap();
    w
}

fn mind(w: &World, guesses: &[u8], seen: Option<u8>) -> Mind {
    Mind {
        at: (ROW, BYTE),
        guess: guesses
            .iter()
            .enumerate()
            .map(|(item, &g)| {
                (
                    w.store.method_ref(CLASS, method_id(item, QS[0])).unwrap(),
                    g,
                )
            })
            .collect(),
        seen,
    }
}

fn mind_guesses(w: &World, guesses: &[u8]) -> Vec<MethodRef> {
    guesses
        .iter()
        .enumerate()
        .map(|(item, _)| w.store.method_ref(CLASS, method_id(item, QS[0])).unwrap())
        .collect()
}

fn make_board<'a>(
    w: &'a World,
    w0: &'a AlphaAllocation<'a>,
    wal: &SharedWal,
) -> Board<'a, 'a, SharedWal, VecFleet, Mind> {
    Board::new(wal.clone(), VecFleet::of(&[BOX]), V(0), CycleId(0), 0).with(
        ThoughtCycle::new(&w.store, w0, BOX, mind_guesses(w, &[50, 60, 70])).unwrap(),
        mind(w, &[50, 60, 70], Some(60)),
    )
}

fn expected_row(base: &[NodeRow], byte: u8) -> [u8; 512] {
    let mut want = row_bytes(&base[ROW]);
    want[BYTE] = byte;
    want
}

// ── 1. Pre-commit transport loss: semantic regeneration + W0 advancement ─────

#[test]
fn transport_drop_regenerates_from_thought_tables_and_advances_w0() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let (w, base, wal) = (world(), rows(), SharedWal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = make_board(&w, &w0, &wal);

    assert_eq!(rt.block_on(b.step()).unwrap()[0].to, K::CognitiveWork);
    assert_eq!(rt.block_on(b.step()).unwrap()[0].to, K::Evaluation);
    assert_eq!(b.fleet().phase(BOX), K::Evaluation);
    assert_eq!(b.head(), V(0));
    assert_eq!(wal.appends(), 0, "intent-only phases wrote nothing");

    // The semantic source (ThoughtTables delta of the single surviving winner)
    // holds the landing payload independently of the writer and the sink.
    let win_slot = {
        let mind_ref = b.mind(BOX).unwrap();
        assert_eq!(
            mind_ref.thoughts().len(),
            1,
            "two refuted thoughts discarded"
        );
        mind_ref.thoughts()[0].slot
    };
    let want = expected_row(&base, 60);

    // Inject a transport failure that destroys the moved DetachedCycleBatch.
    wal.fail_next(Fault::IoBeforePublish);
    let err = rt.block_on(b.step()).expect_err("injected I/O failure");
    let StepError::Cycle(CycleError::Seal(f)) = err else {
        panic!("expected seal error");
    };
    assert_eq!(f.recovery(), SealRecovery::Regenerate);
    assert_eq!(f.casts.len(), 1, "one landing cast failed at transport");
    assert_eq!(
        f.casts[0].payload,
        want.to_vec(),
        "transport delivered the submitted bytes before dropping them"
    );

    // Re-project the row straight from ThoughtTables after the batch is gone.
    let reprojected = b
        .mind(BOX)
        .unwrap()
        .tables()
        .land(win_slot, CycleId(3), BOX, 0)
        .unwrap();
    assert_eq!(reprojected.len(), 1);
    assert_eq!(reprojected[0].payload, want.to_vec());

    // Board applied nothing and published nothing on the failed step; the
    // Regenerate class leaves `unsettled` empty, so SealFailure.casts can be
    // discarded and the next step regenerates from the semantic source.
    assert_eq!(b.fleet().phase(BOX), K::Evaluation);
    assert_eq!(b.head(), V(0));
    assert_eq!(wal.appends(), 0);
    drop(f);

    let applied = rt.block_on(b.step()).expect("regenerated landing commits");
    assert_eq!(applied.len(), 1);
    assert_eq!(applied[0].to, K::Commit);
    assert_eq!(b.fleet().phase(BOX), K::Commit);
    assert_eq!(b.head(), V(1));
    assert_eq!(wal.appends(), 1, "exactly one physical publication");
    let landing = b.take_landed().expect("fresh commit emits Landing once");
    assert_eq!(landing.version, V(1));
    assert_eq!(landing.rows, vec![(ROW as u64, want.to_vec())]);

    // Feed the landing into ResidentW0 and continue the board on the new W0.
    let mut source = ResidentW0::new(base.clone(), V(0), wal.clone());
    source.landed(landing);
    let rows_v1 = rt.block_on(source.rows(V(1))).unwrap();
    assert_eq!(row_bytes(&rows_v1[ROW]), want);
    assert_eq!(
        row_bytes(&rows_v1[0]),
        row_bytes(&base[0]),
        "other rows unchanged"
    );
    let w0_v1 = AlphaAllocation::over(&rows_v1);
    let b_v1 = b.park().over(&w0_v1).expect("board continues on W0 V1");
    assert_eq!(b_v1.head(), V(1));
    assert_eq!(b_v1.mind(BOX).unwrap().at().to, K::Commit);
}

// ── 2. Ambiguous publish: double retention witness + ResubmitFrozen + log reload

#[test]
fn ambiguous_lost_ack_resubmits_unsettled_and_resident_reloads_from_store_log() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let (w, base, wal) = (world(), rows(), SharedWal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = make_board(&w, &w0, &wal);

    assert_eq!(rt.block_on(b.step()).unwrap()[0].to, K::CognitiveWork);
    assert_eq!(rt.block_on(b.step()).unwrap()[0].to, K::Evaluation);

    wal.fail_next(Fault::LoseAckAfterPublish);
    let np_before = b.next_position();
    let err = rt
        .block_on(b.step())
        .expect_err("lost ack surfaces as Ambiguous");
    let StepError::Cycle(CycleError::Seal(f)) = err else {
        panic!("expected seal error");
    };
    assert_eq!(f.recovery(), SealRecovery::ResubmitFrozen);
    // Simultaneous live payload sets: `Board.unsettled` holds its clone and
    // `SealFailure.casts` holds `f.casts` at the same time. Both are live here.
    let frozen_hash = DetachedCycleBatch::freeze(f.frame, f.casts.clone()).batch_hash;
    let committed_hash = wal.0.lock().unwrap().commits[0].hash;
    assert_eq!(
        frozen_hash, committed_hash,
        "retained sets are the published batch"
    );
    assert_eq!(
        wal.appends(),
        1,
        "batch was published before the ack was lost"
    );
    assert_eq!(b.head(), V(0), "board head not advanced on unknown outcome");
    assert!(b.take_landed().is_none());
    assert_eq!(
        b.fleet().phase(BOX),
        K::Evaluation,
        "no owner advanced before settle"
    );
    assert!(
        !f.casts.is_empty(),
        "SealFailure copy live alongside unsettled"
    );

    // Next step resubmits `unsettled` without minting fresh casts or positions.
    let applied = rt.block_on(b.step()).expect("resubmission reconciles");
    assert_eq!(applied.len(), 1, "pending transition applied on reconcile");
    assert_eq!(applied[0].to, K::Commit);
    assert_eq!(b.head(), V(1));
    assert_eq!(
        b.next_position(),
        np_before,
        "resubmit minted no new stream positions"
    );
    assert_eq!(wal.appends(), 1, "no second physical append");
    assert!(
        b.take_landed().is_none(),
        "reconciled retry emits no second Landing"
    );
    drop(f);

    // Because no `Landing` was delivered for V1, `ResidentW0` must read it from
    // the store `W0Log`. Fresh reader with no board state reconstructs W0 too.
    let mut fresh_reader = ResidentW0::new(base.clone(), V(0), wal.clone());
    let rows_v1 = rt.block_on(fresh_reader.rows(V(1))).unwrap();
    assert_eq!(row_bytes(&rows_v1[ROW]), expected_row(&base, 60));
    assert_eq!(fresh_reader.at(), V(1));

    // Durable timeline and scan_sealed metadata reconstruct frame history and
    // applied watermarks, and scan_sealed is payload-free by contract.
    let scanned = rt.block_on(wal.scan_sealed(None)).unwrap();
    assert_eq!(scanned.len(), 1);
    assert!(
        scanned[0].slot.payload.is_empty(),
        "scan_sealed strips payloads"
    );
    let tl = rt.block_on(wal.timeline()).unwrap();
    assert_eq!(tl.len(), 1);
    assert_eq!(tl[0].base_version, V(0));
}

// ── 3. Return-type obstruction + ThoughtTables delta re-projection oracle ────

#[test]
fn sealed_cycle_carries_no_image_and_thought_deltas_reproject_after_drop() {
    // Exhaustive literal (no `..`): pins all five public fields of `SealedCycle`.
    // `seal_cycle` returns no coalesced image rows, so `Board` cannot obtain
    // `Landing.rows` from its return value; `Board` lives in workspace-excluded
    // `lance-graph-flow`, upstream of no supervisor internals it could reach.
    let sealed = SealedCycle {
        outcome: CommitOutcome::Committed {
            version: V(1),
            cycle: CycleId(1),
            batch_hash: 7,
        },
        publication_version: Some(V(1)),
        observed_head: Some(V(1)),
        transitions: Vec::new(),
        next_position_base: 0,
    };
    assert!(sealed.transitions.is_empty());

    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    let method = w.store.method_ref(CLASS, method_id(0, QS[0])).unwrap();
    let mut ov = Overlay::new(Eviction::Fifo);
    let (thought, _) = ov.place(0, None, method).unwrap();
    let mut tables = ThoughtTables::over(&w0, 0);
    tables.open_table().unwrap();
    tables
        .place(
            thought.slot,
            Placement::Table(TableId(thought.slot.index - 1)),
        )
        .unwrap();

    let mut new_row = row_bytes(&base[ROW]);
    new_row[BYTE] = 60;
    new_row[201] = 0x5A;
    tables
        .write(thought.slot, base[ROW].key, 1, &new_row)
        .unwrap();

    let first = tables.land(thought.slot, CycleId(4), BOX, 900).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].row, ROW as u64);
    assert_eq!(first[0].stream_position, 900);
    assert_eq!(first[0].cycle, CycleId(4));
    assert_eq!(first[0].owner, BOX);
    assert_eq!(first[0].payload, new_row.to_vec());
    let kept_hash =
        DetachedCycleBatch::freeze(CycleFrame::new(CycleId(4), V(0)), first.clone()).batch_hash;

    // Destroy the materialised casts; the semantic table delta re-projects
    // byte-identical casts and the identical batch hash on demand.
    drop(first);
    let second = tables.land(thought.slot, CycleId(4), BOX, 900).unwrap();
    assert_eq!(second[0].payload, new_row.to_vec());
    assert_eq!(
        DetachedCycleBatch::freeze(CycleFrame::new(CycleId(4), V(0)), second).batch_hash,
        kept_hash
    );

    // A RowDelta (sparse XOR words) also reconstructs the exact 512-byte image
    // from base W0 after the full row buffer was dropped.
    let base_bytes = row_bytes(&base[ROW]);
    let delta = RowDelta::between(&base_bytes, &new_row).expect("row changed");
    let _ = new_row;
    let rebuilt = delta.apply(&base_bytes);
    assert_eq!(rebuilt, expected_row_with(&base, 60, 0x5A));
}

fn expected_row_with(base: &[NodeRow], byte: u8, second: u8) -> [u8; 512] {
    let mut want = expected_row(base, byte);
    want[201] = second;
    want
}

// ── 4. Coalescing loss pin: overwritten intermediate payloads are not durable ─

#[test]
fn store_keeps_last_row_image_and_scan_keeps_metadata_only() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let wal = SharedWal::default();
    let mut writer_handle = wal.clone();
    let casts = vec![
        SweepSlot {
            cycle: CycleId(1),
            stream_position: 10,
            owner: BOX,
            row: ROW as u64,
            paired_move: None,
            payload: vec![0x11; 512],
        },
        SweepSlot {
            cycle: CycleId(1),
            stream_position: 11,
            owner: BOX,
            row: ROW as u64,
            paired_move: None,
            payload: vec![0x22; 512],
        },
    ];
    let sealed = rt
        .block_on(seal_cycle(
            &mut writer_handle,
            CycleFrame::new(CycleId(1), V(0)),
            casts,
        ))
        .expect("two writes to one row seal");
    match sealed.outcome {
        CommitOutcome::Committed { batch_hash, .. } => assert_ne!(batch_hash, 0),
        other => panic!("expected Committed, got {other:?}"),
    }

    let mut log_handle = wal.clone();
    let mut seen = Vec::new();
    let mut each = |r: u64, bytes: &[u8]| {
        seen.push((r, bytes.to_vec()));
    };
    rt.block_on(W0Log::landed(&mut log_handle, V(0), V(1), &mut each))
        .unwrap();
    assert_eq!(
        seen,
        vec![(ROW as u64, vec![0x22; 512])],
        "coalesced image keeps exactly one entry per row with only the last write"
    );
    let sealed_landings = rt.block_on(wal.scan_sealed(None)).unwrap();
    assert!(sealed_landings.iter().all(|l| l.slot.payload.is_empty()));
}
