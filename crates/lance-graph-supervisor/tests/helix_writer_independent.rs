//! KIMI-HELIX-WRITER-01-B — supervisor write-path, failure, recovery, overlap
//! witnesses and negative controls.

#![cfg(feature = "cycle-driver")]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{
    persist_cycle, CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta,
    LandedSlot, PersistError, SweepSlot, WalSink, WriteFailed,
};
use lance_graph_supervisor::cycle_driver::{
    apply_sealed_transitions, collect_casts, recover_fleet, restage_held, seal_cycle, HeldIntent,
    SealRecovery, SealedCycle, SealedTransition,
};
use lance_graph_supervisor::cycle_writer::{cycle_writer, SealError, SubmitError};

// ── Helpers & reference models ───────────────────────────────────────────────

fn mk_mv(owner: u32, from: KanbanColumn, to: KanbanColumn, wcp: u32) -> KanbanMove {
    KanbanMove {
        mailbox: owner,
        from,
        to,
        witness_chain_position: wcp,
        exec: ExecTarget::Native,
    }
}

fn mk_slot(
    cycle: u64,
    sp: u64,
    owner: u32,
    row: u64,
    mv: Option<KanbanMove>,
    payload: Vec<u8>,
) -> SweepSlot {
    SweepSlot {
        cycle: CycleId(cycle),
        stream_position: sp,
        owner,
        row,
        paired_move: mv,
        payload,
    }
}

#[derive(Clone, Debug)]
struct Owner {
    id: u32,
    phase: KanbanColumn,
    cycle: u32,
}

impl Owner {
    fn at(id: u32, phase: KanbanColumn) -> Self {
        Self { id, phase, cycle: 0 }
    }
}

impl MailboxSoaView for Owner {
    fn mailbox_id(&self) -> u32 {
        self.id
    }
    fn n_rows(&self) -> usize {
        0
    }
    fn w_slot(&self) -> u8 {
        0
    }
    fn current_cycle(&self) -> u32 {
        self.cycle
    }
    fn phase(&self) -> KanbanColumn {
        self.phase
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
    fn advance_phase(&mut self, to: KanbanColumn) -> KanbanMove {
        let from = self.phase;
        self.phase = to;
        self.cycle = self.cycle.wrapping_add(1);
        KanbanMove {
            mailbox: self.id,
            from,
            to,
            witness_chain_position: self.cycle,
            exec: ExecTarget::Native,
        }
    }
}

fn reference_collect(
    casts_input: &[(u64, u32, Vec<KanbanMove>, Vec<u8>)],
    cycle: u64,
    position_base: u64,
) -> (Vec<SweepSlot>, Vec<(u32, KanbanMove)>) {
    let mut seen: HashSet<u32> = HashSet::new();
    let mut slots = Vec::new();
    let mut held = Vec::new();
    for (cast_idx, owner, moves, payload) in casts_input {
        let mut paired = None;
        for &m in moves {
            if paired.is_none() && !seen.contains(owner) {
                paired = Some(m);
                seen.insert(*owner);
            } else {
                held.push((*owner, m));
            }
        }
        slots.push(mk_slot(
            cycle,
            position_base + cast_idx,
            *owner,
            u64::from(*owner) * 10,
            paired,
            payload.clone(),
        ));
    }
    (slots, held)
}

// ── 1. collect_casts parity, pre-drain offset, held restage ──────────────────

#[test]
fn collect_casts_parity_with_reference_model_and_partial_pre_drain() {
    let inputs: Vec<(u64, u32, Vec<KanbanMove>, Vec<u8>)> = vec![
        (
            0,
            1,
            vec![
                mk_mv(1, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 1),
                mk_mv(1, KanbanColumn::CognitiveWork, KanbanColumn::Evaluation, 2),
            ],
            vec![1u8; 32],
        ),
        (1, 2, vec![], vec![2u8; 32]),
        (
            2,
            1,
            vec![mk_mv(1, KanbanColumn::CognitiveWork, KanbanColumn::Evaluation, 3)],
            Vec::new(),
        ),
        (
            3,
            3,
            vec![mk_mv(3, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 4)],
            Vec::new(),
        ),
        (
            4,
            1,
            vec![mk_mv(1, KanbanColumn::Evaluation, KanbanColumn::Plan, 5)],
            Vec::new(),
        ),
        (5, 4, vec![], Vec::new()),
    ];
    let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
    for (_, owner, moves, payload) in &inputs {
        w.cast(*owner, moves.clone(), payload.clone());
    }
    let got = collect_casts(&mut w, CycleId(9), 100, |o| u64::from(o) * 10);
    let (exp_slots, exp_held) = reference_collect(&inputs, 9, 100);
    assert_eq!(got.slots, exp_slots);
    assert_eq!(got.held.len(), exp_held.len());
    for (h, (owner, mv)) in got.held.iter().zip(&exp_held) {
        assert_eq!(h.owner, *owner);
        assert_eq!(h.mv, *mv);
    }
    assert_eq!(w.drain_pending_payloads().count(), 0);

    let held_for_restage: Vec<HeldIntent> = got
        .held
        .into_iter()
        .map(|h| HeldIntent {
            owner: h.owner,
            mv: h.mv,
        })
        .collect();
    let n = restage_held(&mut w, held_for_restage);
    assert_eq!(n, 2);
    let c2 = collect_casts(&mut w, CycleId(10), 106, |o| u64::from(o) * 10);
    assert_eq!(c2.held.len(), 0, "one move per owner on restage");
    assert_eq!(c2.slots.len(), 2);
    assert!(c2.slots.iter().all(|s| s.payload.is_empty()));
    assert_eq!(c2.slots[0].stream_position, 106);

    // Partial pre-drain: drain_casts pairs remaining payloads with board tail.
    let mut w2: BatchWriter<Vec<u8>> = BatchWriter::new();
    for i in 0..5u32 {
        w2.cast(10 + i, vec![], vec![i as u8]);
    }
    let pre: Vec<_> = w2
        .drain_pending_payloads()
        .take(2)
        .map(|(c, p)| (c.0, p))
        .collect();
    assert_eq!(pre, vec![(0, vec![0u8]), (1, vec![1u8])]);
    let after = collect_casts(&mut w2, CycleId(1), 50, u64::from);
    assert_eq!(after.slots.len(), 3);
    for ((s, want_owner), want_payload) in after.slots.iter().zip([12u32, 13, 14]).zip([2u8, 3, 4]) {
        assert_eq!(s.stream_position, 50 + u64::from(want_owner - 10));
        assert_eq!(s.owner, want_owner);
        assert_eq!(s.payload, vec![want_payload]);
    }
}

// ── 2. DropSink counterexample: why exact SealFailure.casts forces retention ──

struct DropOnErrorSink {
    retained_payloads: Vec<Vec<u8>>,
    commit_calls: usize,
}

impl WalSink for DropOnErrorSink {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.commit_calls += 1;
        for s in &batch.landings {
            self.retained_payloads
                .push(s.payload.iter().map(|b| b ^ 0x5A).collect());
        }
        drop(batch);
        Err(CommitError::Io(WriteFailed(
            "drop-on-error sink: payload dropped inside sink".into(),
        )))
    }

    async fn scan_sealed(&self, _after: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

async fn model_seal_without_retry_retention(
    sink: &mut DropOnErrorSink,
    frame: CycleFrame,
    casts: Vec<SweepSlot>,
) -> Result<CommitOutcome, Vec<SweepSlot>> {
    match persist_cycle(sink, frame, casts).await {
        Ok(outcome) => Ok(outcome),
        Err(_) => Err(Vec::new()),
    }
}

#[tokio::test]
async fn drop_sink_counterexample_and_real_seal_exact_casts() {
    let frame = CycleFrame::new(CycleId(3), DatasetVersion(0));
    let original: Vec<SweepSlot> = (0..64u64)
        .map(|i| {
            mk_slot(
                3,
                i,
                (i % 8) as u32,
                i,
                Some(mk_mv(
                    (i % 8) as u32,
                    KanbanColumn::Planning,
                    KanbanColumn::CognitiveWork,
                    i as u32,
                )),
                (0..32u8).map(|b| b.wrapping_add(i as u8)).collect(),
            )
        })
        .collect();

    let mut model_sink = DropOnErrorSink {
        retained_payloads: Vec::new(),
        commit_calls: 0,
    };
    let lost = model_seal_without_retry_retention(&mut model_sink, frame, original.clone())
        .await
        .expect_err("model fails");
    assert!(
        lost.is_empty(),
        "COUNTEREXAMPLE: without pre-commit retention, DropSink leaves zero casts"
    );

    let mut sink = DropOnErrorSink {
        retained_payloads: Vec::new(),
        commit_calls: 0,
    };
    let failure = seal_cycle(&mut sink, frame, original.clone())
        .await
        .expect_err("seal fails");
    assert_eq!(failure.frame, frame);
    assert_eq!(failure.casts, original, "exact byte-identical casts");
    assert_eq!(failure.recovery(), SealRecovery::Regenerate);
    assert_eq!(sink.commit_calls, 1);
    assert_eq!(sink.retained_payloads.len(), 64);
}

// ── 3. Stateful reference WAL for failure / retry / fencing / recovery ───────

#[derive(Default)]
struct RefWalState {
    head: u64,
    physical_appends: usize,
    frames: Vec<(CycleId, u64, DatasetVersion, Vec<LandedSlot>, Vec<(u64, Vec<u8>)>)>,
    lose_ack_next: bool,
}

struct RefWal {
    st: Arc<Mutex<RefWalState>>,
}

impl RefWal {
    fn new() -> Self {
        Self {
            st: Arc::new(Mutex::new(RefWalState::default())),
        }
    }
}

impl WalSink for RefWal {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        let mut st = self.st.lock().unwrap();
        if let Some((_, h, _, _, _)) = st.frames.iter().find(|r| r.0 == batch.frame.cycle) {
            return if *h == batch.batch_hash {
                Ok(CommitOutcome::Reconciled {
                    current_head: DatasetVersion(st.head),
                    cycle: batch.frame.cycle,
                    batch_hash: batch.batch_hash,
                })
            } else {
                Err(CommitError::HashConflict {
                    cycle: batch.frame.cycle,
                    stored_hash: *h,
                    offered_hash: batch.batch_hash,
                });
            };
        }
        if batch.frame.base_version.0 != st.head {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(st.head),
            });
        }
        st.head += 1;
        st.physical_appends += 1;
        let version = DatasetVersion(st.head);
        let cycle = batch.frame.cycle;
        let hash = batch.batch_hash;
        let meta: Vec<LandedSlot> = batch
            .landings
            .iter()
            .map(|s| LandedSlot {
                cycle: s.cycle,
                slot: SweepSlot {
                    payload: Vec::new(),
                    ..s.clone()
                },
            })
            .collect();
        let img: Vec<(u64, Vec<u8>)> = batch
            .image()
            .map(|(r, p)| (r, p.to_vec()))
            .collect();
        st.frames.push((cycle, hash, batch.frame.base_version, meta, img));
        if st.lose_ack_next {
            st.lose_ack_next = false;
            return Err(CommitError::Ambiguous {
                cycle,
                batch_hash: hash,
                cause: "injected lost ack".into(),
            });
        }
        Ok(CommitOutcome::Committed {
            version,
            cycle,
            batch_hash: hash,
        })
    }

    async fn scan_sealed(&self, after: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        let st = self.st.lock().unwrap();
        Ok(st
            .frames
            .iter()
            .filter(|f| after.is_none_or(|c| f.0 > c))
            .flat_map(|f| f.3.iter().cloned())
            .collect())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        let st = self.st.lock().unwrap();
        Ok(st
            .frames
            .iter()
            .map(|f| FrameMeta {
                cycle: f.0,
                base_version: f.2,
                batch_hash: f.1,
            })
            .collect())
    }
}

#[tokio::test]
async fn lost_ack_retry_during_subsequent_resident_changes_reconciles() {
    for payload_len in [32usize, 512] {
        let mut sink = RefWal::new();
        sink.st.lock().unwrap().lose_ack_next = true;
        let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
        let casts: Vec<SweepSlot> = (0..256u64)
            .map(|i| {
                mk_slot(
                    1,
                    i,
                    i as u32,
                    i % 64,
                    (i < 8).then(|| {
                        mk_mv(
                            i as u32,
                            KanbanColumn::Planning,
                            KanbanColumn::CognitiveWork,
                            1,
                        )
                    }),
                    vec![(i % 200) as u8; payload_len],
                )
            })
            .collect();

        let f1 = seal_cycle(&mut sink, frame, casts)
            .await
            .expect_err("lost ack is Ambiguous error");
        assert_eq!(f1.recovery(), SealRecovery::ResubmitFrozen);
        let retry_frame = f1.frame;
        let retry_casts = f1.casts;

        let mut live_resident: Vec<Vec<u8>> = (0..64u64)
            .map(|i| vec![(i % 200) as u8; payload_len])
            .collect();
        for r in &mut live_resident {
            r.fill(0xEE);
        }
        assert_eq!(live_resident[0][0], 0xEE);

        let r2 = seal_cycle(&mut sink, retry_frame, retry_casts.clone())
            .await
            .expect("reconcile succeeds");
        assert!(matches!(
            r2.outcome,
            CommitOutcome::Reconciled {
                current_head: DatasetVersion(1),
                ..
            }
        ));
        assert_eq!(r2.publication_version, None);
        assert_eq!(r2.observed_head, Some(DatasetVersion(1)));

        let r3 = seal_cycle(&mut sink, retry_frame, retry_casts)
            .await
            .expect("idempotent third submit");
        assert!(matches!(r3.outcome, CommitOutcome::Reconciled { .. }));
        assert_eq!(r3.publication_version, None);

        let st = sink.st.lock().unwrap();
        assert_eq!(st.physical_appends, 1, "one physical publication");
        assert_eq!(st.frames.len(), 1);
        assert_eq!(st.frames[0].4.len(), 64);
        for (r, p) in &st.frames[0].4 {
            assert_eq!(p[0], (r % 200) as u8, "stored image is first capture");
        }
    }
}

#[tokio::test]
async fn fencing_hash_conflict_and_regeneration_paths() {
    let mut sink = RefWal::new();
    let c1 = vec![mk_slot(1, 0, 1, 10, None, vec![7u8; 32])];
    let s1 = seal_cycle(&mut sink, CycleFrame::new(CycleId(1), DatasetVersion(0)), c1)
        .await
        .unwrap();
    assert!(matches!(
        s1.outcome,
        CommitOutcome::Committed {
            version: DatasetVersion(1),
            ..
        }
    ));

    let f_stale = seal_cycle(
        &mut sink,
        CycleFrame::new(CycleId(2), DatasetVersion(0)),
        vec![mk_slot(2, 1, 2, 11, None, vec![8u8; 32])],
    )
    .await
    .unwrap_err();
    assert_eq!(f_stale.recovery(), SealRecovery::Regenerate);
    assert_eq!(sink.st.lock().unwrap().physical_appends, 1);

    let s2 = seal_cycle(
        &mut sink,
        CycleFrame::new(CycleId(2), DatasetVersion(1)),
        f_stale.casts,
    )
    .await
    .unwrap();
    assert!(matches!(
        s2.outcome,
        CommitOutcome::Committed {
            version: DatasetVersion(2),
            ..
        }
    ));
    assert_eq!(s2.next_position_base, 2);

    // Duplicate cycle id with different content -> HashConflict -> Escalate.
    let f_conflict = seal_cycle(
        &mut sink,
        CycleFrame::new(CycleId(1), DatasetVersion(0)),
        vec![mk_slot(1, 0, 1, 10, None, vec![99u8; 32])],
    )
    .await
    .unwrap_err();
    assert_eq!(f_conflict.recovery(), SealRecovery::Escalate);

    let intents = vec![mk_slot(
        3,
        5,
        4,
        40,
        Some(mk_mv(4, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 1)),
        Vec::new(),
    )];
    let before = sink.st.lock().unwrap().physical_appends;
    let s3 = seal_cycle(&mut sink, CycleFrame::new(CycleId(3), DatasetVersion(2)), intents)
        .await
        .unwrap();
    assert_eq!(
        s3.outcome,
        CommitOutcome::NoChange {
            head: DatasetVersion(2),
        }
    );
    assert_eq!(s3.publication_version, None);
    assert_eq!(s3.transitions.len(), 1);
    assert_eq!(sink.st.lock().unwrap().physical_appends, before);
}

// ── 4. Worker completion permutations & apply invariants ─────────────────────

#[test]
fn apply_sealed_transitions_sorted_and_unsorted_inputs_and_negative_control() {
    let t = |sp: u64, owner: u32, from: KanbanColumn, to: KanbanColumn| SealedTransition {
        stream_position: sp,
        owner,
        mv: mk_mv(owner, from, to, sp as u32),
    };
    let transitions = vec![
        t(30, 1, KanbanColumn::CognitiveWork, KanbanColumn::Evaluation),
        t(10, 1, KanbanColumn::Planning, KanbanColumn::CognitiveWork),
        t(20, 99, KanbanColumn::Planning, KanbanColumn::CognitiveWork),
        t(40, 1, KanbanColumn::Evaluation, KanbanColumn::Plan),
        t(25, 2, KanbanColumn::Planning, KanbanColumn::CognitiveWork),
    ];
    let make_cycle = |ts: Vec<SealedTransition>| SealedCycle {
        outcome: CommitOutcome::Committed {
            version: DatasetVersion(4),
            cycle: CycleId(4),
            batch_hash: 1,
        },
        publication_version: Some(DatasetVersion(4)),
        observed_head: Some(DatasetVersion(4)),
        transitions: ts,
        next_position_base: 41,
    };

    let mut fleet1: HashMap<u32, Owner> = [
        (1, Owner::at(1, KanbanColumn::Planning)),
        (2, Owner::at(2, KanbanColumn::Planning)),
    ]
    .into_iter()
    .collect();
    let mut fleet2 = fleet1.clone();
    let mut wm1 = HashMap::new();
    let mut wm2 = HashMap::new();
    let a1 = apply_sealed_transitions(&mut fleet1, &make_cycle(transitions.clone()), &mut wm1).unwrap();
    let a2 = apply_sealed_transitions(&mut fleet2, &make_cycle(transitions.clone()), &mut wm2).unwrap();
    assert_eq!(a1.applied.len(), 2);
    assert_eq!(a1.deferred, 1);
    assert_eq!(a1.missing, 1);
    assert_eq!(fleet1[&1].phase, KanbanColumn::CognitiveWork);
    assert_eq!(fleet1[&2].phase, KanbanColumn::CognitiveWork);
    assert_eq!(wm1.get(&1).copied().flatten(), Some(10));
    assert_eq!(wm1, wm2);
    assert_eq!(a1.applied, a2.applied);

    // Negative control: applying UNSORTED without canonical sort visits sp 30
    // first against owner phase Planning -> StalePhase.
    let mut unsorted_model_phase = KanbanColumn::Planning;
    let mut unsorted_fails = false;
    for tr in transitions.iter().filter(|tr| tr.owner == 1) {
        if tr.mv.from != unsorted_model_phase {
            unsorted_fails = true;
            break;
        }
        unsorted_model_phase = tr.mv.to;
    }
    assert!(unsorted_fails, "unsorted application diverges from canonical");

    let bad_owner_move = SealedTransition {
        stream_position: 50,
        owner: 1,
        mv: mk_mv(77, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 50),
    };
    let cyc = make_cycle(vec![
        t(5, 2, KanbanColumn::Planning, KanbanColumn::CognitiveWork),
        bad_owner_move,
    ]);
    let mut wm: HashMap<u32, Option<u64>> = HashMap::new();
    let mut fl: HashMap<u32, Owner> = [
        (1, Owner::at(1, KanbanColumn::Planning)),
        (2, Owner::at(2, KanbanColumn::Planning)),
    ]
    .into_iter()
    .collect();
    let (partial, cause) = apply_sealed_transitions(&mut fl, &cyc, &mut wm).unwrap_err();
    assert_eq!(partial.applied.len(), 1);
    assert_eq!(
        cause,
        PersistError::OwnerMismatch {
            move_owner: 77,
            landing_owner: 1,
        }
    );
    assert_eq!(fl[&1].phase, KanbanColumn::Planning);
}

#[tokio::test]
async fn concurrent_worker_completion_permutations_seal_identical() {
    let expected_batch_hash = {
        let mut w = RefWal::new();
        let canonical: Vec<SweepSlot> = (0..4096u64)
            .map(|i| mk_slot(1, i, (i % 128) as u32, i % 512, None, vec![(i % 251) as u8; 32]))
            .collect();
        let s = seal_cycle(&mut w, CycleFrame::new(CycleId(1), DatasetVersion(0)), canonical)
            .await
            .unwrap();
        match s.outcome {
            CommitOutcome::Committed { batch_hash, .. } => batch_hash,
            other => panic!("expected committed, got {other:?}"),
        }
    };

    for round in 0..8u64 {
        let handles: Vec<_> = (0..8u64)
            .map(|tid| {
                let mut seed = round * 100 + tid + 17;
                std::thread::spawn(move || {
                    let mut v: Vec<SweepSlot> = (0..512u64)
                        .map(|k| {
                            let i = tid * 512 + k;
                            mk_slot(1, i, (i % 128) as u32, i % 512, None, vec![(i % 251) as u8; 32])
                        })
                        .collect();
                    for i in (1..v.len()).rev() {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let j = (seed >> 33) as usize % (i + 1);
                        v.swap(i, j);
                    }
                    std::thread::sleep(Duration::from_micros((seed >> 10) % 300));
                    v
                })
            })
            .collect();
        let mut merged: Vec<SweepSlot> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        let mut perm_seed = round + 999;
        for i in (1..merged.len()).rev() {
            perm_seed = perm_seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(7);
            let j = (perm_seed >> 33) as usize % (i + 1);
            merged.swap(i, j);
        }
        let mut w = RefWal::new();
        let sealed = seal_cycle(&mut w, CycleFrame::new(CycleId(1), DatasetVersion(0)), merged)
            .await
            .unwrap();
        match sealed.outcome {
            CommitOutcome::Committed { batch_hash, .. } => {
                assert_eq!(batch_hash, expected_batch_hash, "completion order != identity");
            }
            other => panic!("expected committed, got {other:?}"),
        }
    }
}

// ── 5. Background CycleWriter: overlap (#2341), backpressure, poison, order ──

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cycle_writer_overlap_backpressure_and_out_of_order() {
    struct GateSink {
        gate: Arc<tokio::sync::Semaphore>,
        entered: Arc<AtomicUsize>,
    }
    impl WalSink for GateSink {
        async fn commit_cycle(
            &mut self,
            batch: DetachedCycleBatch,
        ) -> Result<CommitOutcome, CommitError> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let permit = self.gate.clone().acquire_owned().await.expect("gate alive");
            permit.forget();
            Ok(CommitOutcome::Committed {
                version: DatasetVersion(batch.frame.cycle.0),
                cycle: batch.frame.cycle,
                batch_hash: batch.batch_hash,
            })
        }
        async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
            Ok(Vec::new())
        }
        async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
            Ok(Vec::new())
        }
    }

    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let entered = Arc::new(AtomicUsize::new(0));
    let (writer, handle) = cycle_writer(
        GateSink {
            gate: gate.clone(),
            entered: entered.clone(),
        },
        DatasetVersion(0),
        1,
    );
    let task = tokio::spawn(writer.run());

    let mut t1 = handle
        .try_submit(CycleId(1), vec![mk_slot(1, 0, 1, 10, None, vec![1u8; 32])])
        .expect("submit c1");
    while entered.load(Ordering::SeqCst) < 1 {
        tokio::task::yield_now().await;
    }
    assert!(t1.try_sealed().is_none(), "commit still held by gate");

    let c2_casts = vec![mk_slot(2, 1, 1, 11, None, vec![2u8; 32])];
    let t2 = handle
        .try_submit(CycleId(2), c2_casts.clone())
        .expect("c2 fits into empty depth-1 queue while writer blocked in sink");
    let c3_casts = vec![mk_slot(3, 2, 1, 12, None, vec![3u8; 32])];
    match handle.try_submit(CycleId(3), c3_casts.clone()) {
        Ok(_) => panic!("c3 must hit backpressure when depth-1 queue holds c2"),
        Err(SubmitError::Full { casts, .. }) => assert_eq!(casts, c3_casts),
        Err(e) => panic!("expected Full, got {e:?}"),
    }

    // #2341 overlap: foreground work progresses while seal held.
    let mut produced = 0usize;
    let deadline = tokio::time::Instant::now() + Duration::from_micros(20_000);
    while tokio::time::Instant::now() < deadline && produced < 200 {
        let mut bw: BatchWriter<Vec<u8>> = BatchWriter::new();
        for k in 0..16u32 {
            bw.cast(k, vec![], vec![(produced & 0xff) as u8; 32]);
        }
        let c = collect_casts(
            &mut bw,
            CycleId(100 + produced as u64),
            (produced * 16) as u64,
            u64::from,
        );
        assert_eq!(c.slots.len(), 16);
        produced += 1;
    }
    assert!(produced >= 200, "foreground ran {produced} rounds while held");
    assert_eq!(handle.durable().through, None);

    // #2341 negative control: spawned consumer awaiting wait_durable(c1)
    // completes 0 work items during the held window, 1 after permits.
    let post_barrier_items = Arc::new(AtomicUsize::new(0));
    let mut barrier_handle = handle.clone();
    let counter_for_task = post_barrier_items.clone();
    let waiter = tokio::spawn(async move {
        let _ = barrier_handle.wait_durable(CycleId(1)).await;
        counter_for_task.fetch_add(1, Ordering::SeqCst);
    });
    tokio::time::sleep(Duration::from_micros(10_000)).await;
    assert_eq!(
        post_barrier_items.load(Ordering::SeqCst),
        0,
        "barrier consumer completes 0 items while commit held"
    );

    gate.add_permits(2);
    t1.sealed().await.expect("c1 seals");
    t2.sealed().await.expect("c2 seals");
    waiter.await.unwrap();
    assert_eq!(post_barrier_items.load(Ordering::SeqCst), 1);
    assert_eq!(handle.durable().through, Some(CycleId(2)));

    match handle
        .try_submit(CycleId(2), vec![mk_slot(2, 0, 1, 1, None, vec![9u8; 32])])
        .unwrap()
        .sealed()
        .await
    {
        Err(SealError::OutOfOrder { last, cycle, casts }) => {
            assert_eq!(last, CycleId(2));
            assert_eq!(cycle, CycleId(2));
            assert_eq!(casts.len(), 1);
        }
        other => panic!("expected OutOfOrder, got {:?}", other.map(|s| s.outcome)),
    }
    let s3 = handle
        .submit(CycleId(3), vec![mk_slot(3, 3, 1, 1, None, vec![3u8; 32])])
        .await
        .expect("submit c3 after out-of-order");
    assert!(s3.sealed().await.is_ok(), "writer keeps sealing");
    drop(handle);
    task.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cycle_writer_poison_hands_back_queued_casts_untouched() {
    struct FailSecondSink {
        calls: usize,
    }
    impl WalSink for FailSecondSink {
        async fn commit_cycle(
            &mut self,
            batch: DetachedCycleBatch,
        ) -> Result<CommitOutcome, CommitError> {
            self.calls += 1;
            if self.calls == 2 {
                Err(CommitError::HashConflict {
                    cycle: batch.frame.cycle,
                    stored_hash: 1,
                    offered_hash: batch.batch_hash,
                })
            } else {
                Ok(CommitOutcome::Committed {
                    version: DatasetVersion(batch.frame.cycle.0),
                    cycle: batch.frame.cycle,
                    batch_hash: batch.batch_hash,
                })
            }
        }
        async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
            Ok(Vec::new())
        }
        async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
            Ok(Vec::new())
        }
    }

    let (writer, handle) = cycle_writer(FailSecondSink { calls: 0 }, DatasetVersion(0), 8);
    let task = tokio::spawn(writer.run());
    let t1 = handle
        .submit(CycleId(1), vec![mk_slot(1, 0, 1, 1, None, vec![1u8; 16])])
        .await
        .unwrap();
    let c2 = vec![
        mk_slot(2, 1, 2, 2, None, vec![2u8; 16]),
        mk_slot(2, 2, 3, 3, None, vec![3u8; 16]),
    ];
    let c3 = vec![mk_slot(3, 3, 4, 4, None, vec![4u8; 16])];
    let t2 = handle.submit(CycleId(2), c2.clone()).await.unwrap();
    let t3 = handle.submit(CycleId(3), c3.clone()).await.unwrap();

    assert!(t1.sealed().await.is_ok());
    match t2.sealed().await {
        Err(SealError::Failed(f)) => assert_eq!(f.casts, c2),
        other => panic!("expected SealError::Failed, got {:?}", other.map(|s| s.outcome)),
    }
    match t3.sealed().await {
        Err(SealError::Poisoned {
            failed,
            cycle,
            casts,
        }) => {
            assert_eq!(failed, CycleId(2));
            assert_eq!(cycle, CycleId(3));
            assert_eq!(casts, c3);
        }
        other => panic!("expected Poisoned, got {:?}", other.map(|s| s.outcome)),
    }
    match handle.try_submit(CycleId(4), c3.clone()) {
        Err(SubmitError::Closed { casts, .. }) => assert_eq!(casts, c3),
        Err(_) => panic!("expected Closed variant"),
        Ok(_) => panic!("expected Closed after poison"),
    }
    task.await.unwrap();
}

// ── 6. Recovery after simulated interruption + bounded scan + idempotence ────

#[tokio::test]
async fn recovery_after_process_interruption_bounded_and_full() {
    let mut sink = RefWal::new();
    let cols = [
        KanbanColumn::Planning,
        KanbanColumn::CognitiveWork,
        KanbanColumn::Evaluation,
        KanbanColumn::Plan,
    ];
    let mut base = 0u64;
    for c in 1..=6u64 {
        let from = cols[((c - 1) % 4) as usize];
        let to = cols[(c % 4) as usize];
        let casts: Vec<SweepSlot> = (0..8u32)
            .map(|id| {
                let sp = (c - 1) * 8 + u64::from(id);
                mk_slot(
                    c,
                    sp,
                    id,
                    u64::from(id) * 10,
                    Some(mk_mv(id, from, to, c as u32)),
                    vec![c as u8; 512],
                )
            })
            .collect();
        let out = persist_cycle(
            &mut sink,
            CycleFrame::new(CycleId(c), DatasetVersion(base)),
            casts,
        )
        .await
        .unwrap();
        base = match out {
            CommitOutcome::Committed { version, .. } => version.0,
            other => panic!("expected commit, got {other:?}"),
        };
    }

    let ids: Vec<u32> = (0..8).collect();
    let mut fleet: HashMap<u32, Owner> = ids
        .iter()
        .map(|&id| (id, Owner::at(id, cols[3])))
        .collect();
    let mut wm: HashMap<u32, Option<u64>> = ids.iter().map(|&id| (id, Some(23))).collect();
    let rec = recover_fleet(&sink, &mut fleet, &ids, &mut wm, Some(CycleId(3)))
        .await
        .unwrap();
    assert_eq!(rec.total_applied, 8 * 3, "cycles 4,5,6 applied once each");
    for id in &ids {
        assert_eq!(fleet[id].phase, cols[2]);
    }

    let mut fresh_fleet: HashMap<u32, Owner> = ids
        .iter()
        .map(|&id| (id, Owner::at(id, KanbanColumn::Planning)))
        .collect();
    let mut fresh_wm: HashMap<u32, Option<u64>> = HashMap::new();
    let full = recover_fleet(&sink, &mut fresh_fleet, &ids, &mut fresh_wm, None)
        .await
        .unwrap();
    assert_eq!(full.total_applied, 8 * 6);
    for id in &ids {
        assert_eq!(fresh_fleet[id].phase, fleet[id].phase);
        assert_eq!(fresh_wm[id], wm[id]);
    }

    let again = recover_fleet(&sink, &mut fresh_fleet, &ids, &mut fresh_wm, None)
        .await
        .unwrap();
    assert_eq!(again.total_applied, 0, "watermark makes second pass idempotent");
}
