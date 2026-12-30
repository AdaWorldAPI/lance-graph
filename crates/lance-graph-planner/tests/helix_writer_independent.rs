//! KIMI-HELIX-WRITER-01-B — planner write-path witnesses and negative controls.
//!
//! Public-API integration tests plus exhaustive struct literals that fail to
//! compile if a public field is removed or a private field is added to
//! `SweepSlot` or `DetachedCycleBatch`.

use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_planner::batch_writer::{BatchWriter, CastId};
use lance_graph_planner::persist_sink::{
    persist_cycle, recover_and_apply, CommitError, CommitOutcome, CycleFrame, CycleId,
    DetachedCycleBatch, FrameMeta, LandedSlot, PersistError, SweepSlot, WalSink, WriteFailed,
};

// ── Independent reference models (not calls into the crate under test) ───────

fn naive_fnv1a(frame: CycleFrame, landings: &[SweepSlot]) -> u64 {
    fn feed(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h = (*h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    feed(&mut h, &frame.cycle.0.to_le_bytes());
    feed(&mut h, &frame.base_version.0.to_le_bytes());
    for s in landings {
        feed(&mut h, &s.stream_position.to_le_bytes());
        feed(&mut h, &s.owner.to_le_bytes());
        feed(&mut h, &s.row.to_le_bytes());
        if let Some(m) = &s.paired_move {
            feed(&mut h, &[1, m.from as u8, m.to as u8, m.exec as u8]);
            feed(&mut h, &m.mailbox.to_le_bytes());
            feed(&mut h, &m.witness_chain_position.to_le_bytes());
        } else {
            feed(&mut h, &[0]);
        }
        feed(&mut h, &(s.payload.len() as u64).to_le_bytes());
        feed(&mut h, &s.payload);
    }
    h
}

fn naive_image(b: &DetachedCycleBatch) -> Vec<(u64, Vec<u8>)> {
    let mut out: Vec<(u64, Vec<u8>)> = Vec::new();
    for s in &b.landings {
        if let Some(entry) = out.iter_mut().find(|(r, _)| *r == s.row) {
            entry.1 = s.payload.clone();
        } else {
            out.push((s.row, s.payload.clone()));
        }
    }
    out.sort_by_key(|(r, _)| *r);
    out
}

fn mk_slot(
    cycle: u64,
    sp: u64,
    owner: u32,
    row: u64,
    mv: Option<KanbanMove>,
    payload: Vec<u8>,
) -> SweepSlot {
    // Exhaustive literal: no `..` spread on purpose.
    SweepSlot {
        cycle: CycleId(cycle),
        stream_position: sp,
        owner,
        row,
        paired_move: mv,
        payload,
    }
}

fn mk_move(owner: u32, from: KanbanColumn, to: KanbanColumn, wcp: u32) -> KanbanMove {
    KanbanMove {
        mailbox: owner,
        from,
        to,
        witness_chain_position: wcp,
        exec: ExecTarget::Jit,
    }
}

#[derive(Clone, Debug)]
struct TestOwner {
    id: u32,
    phase: KanbanColumn,
    cycle: u32,
}

impl TestOwner {
    fn new(id: u32, phase: KanbanColumn) -> Self {
        Self {
            id,
            phase,
            cycle: 0,
        }
    }
}

impl MailboxSoaView for TestOwner {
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

impl MailboxSoaOwner for TestOwner {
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

fn landed(cycle: u64, slot: SweepSlot) -> LandedSlot {
    LandedSlot {
        cycle: CycleId(cycle),
        slot: SweepSlot {
            payload: Vec::new(),
            ..slot
        },
    }
}

fn permuted<T: Clone>(items: &[T], seed: u64) -> Vec<T> {
    let mut out = items.to_vec();
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    for i in (1..out.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((state >> 33) as usize) % (i + 1);
        out.swap(i, j);
    }
    out
}

#[derive(Default)]
struct MemWal {
    calls: usize,
    committed: Vec<DetachedCycleBatch>,
    head: u64,
}

impl WalSink for MemWal {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.calls += 1;
        if batch.frame.base_version.0 != self.head {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(self.head),
            });
        }
        self.head += 1;
        let version = DatasetVersion(self.head);
        let cycle = batch.frame.cycle;
        let batch_hash = batch.batch_hash;
        self.committed.push(batch);
        Ok(CommitOutcome::Committed {
            version,
            cycle,
            batch_hash,
        })
    }

    async fn scan_sealed(&self, _after: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

// ── 1. Golden FNV-1a identity (durable idempotency key) ──────────────────────

#[test]
fn golden_fnv1a_values_are_byte_identical_to_independent_reference() {
    // Golden constants computed by an independent Python FNV-1a encoder over
    // the documented byte stream (exec = Jit = 1 in the second slot).
    let f0 = CycleFrame::new(CycleId(0), DatasetVersion(0));
    let b0 = DetachedCycleBatch::freeze(f0, Vec::new());
    assert_eq!(b0.batch_hash, 0x8820_1fb9_60ff_6465);
    assert_eq!(b0.batch_hash, naive_fnv1a(f0, &b0.landings));

    let frame = CycleFrame::new(CycleId(7), DatasetVersion(42));
    let s_a = mk_slot(7, 3, 11, 100, None, b"abc".to_vec());
    let s_b = mk_slot(
        7,
        9,
        12,
        100,
        Some(mk_move(
            12,
            KanbanColumn::Planning,
            KanbanColumn::CognitiveWork,
            77,
        )),
        (0..512u32).map(|i| (i % 256) as u8).collect(),
    );
    assert_eq!(s_b.paired_move.unwrap().exec, ExecTarget::Jit);
    let b1 = DetachedCycleBatch::freeze(frame, vec![s_a.clone(), s_b.clone()]);
    assert_eq!(b1.batch_hash, 0xb4fe_d401_f206_5934);
    assert_eq!(b1.batch_hash, naive_fnv1a(frame, &b1.landings));

    // Unsorted physical order hashes differently (hash runs after sort).
    let unsorted_seq = vec![
        mk_slot(
            7,
            9,
            12,
            100,
            Some(mk_move(
                12,
                KanbanColumn::Planning,
                KanbanColumn::CognitiveWork,
                77,
            )),
            (0..512u32).map(|i| (i % 256) as u8).collect(),
        ),
        s_a,
    ];
    assert_ne!(naive_fnv1a(frame, &unsorted_seq), b1.batch_hash);

    for len in [0usize, 1, 2, 31, 32, 33, 511, 512, 513, 4097] {
        for with_move in [false, true] {
            let mv = with_move
                .then(|| mk_move(99, KanbanColumn::Evaluation, KanbanColumn::Prune, u32::MAX));
            let payload: Vec<u8> = (0..len).map(|i| (i * 31) as u8).collect();
            let s = mk_slot(123, 456, 99, u64::MAX - 5, mv, payload);
            let b = DetachedCycleBatch::freeze(frame, vec![s.clone()]);
            assert_eq!(
                b.batch_hash,
                naive_fnv1a(frame, &[s]),
                "len={len} move={with_move}"
            );
        }
    }
}

// ── 2. Freeze canonical ordering + image oracle parity ───────────────────────

#[test]
fn freeze_canonicalizes_worker_completion_permutations() {
    let frame = CycleFrame::new(CycleId(5), DatasetVersion(11));
    let base: Vec<SweepSlot> = (0..128u64)
        .map(|i| {
            mk_slot(
                5,
                1_000 + i,
                (i % 16) as u32,
                (i * 37) % 64,
                (i % 3 == 0).then(|| {
                    mk_move(
                        (i % 16) as u32,
                        KanbanColumn::Planning,
                        KanbanColumn::CognitiveWork,
                        i as u32,
                    )
                }),
                vec![(i % 251) as u8; (i % 4) as usize * 16 + 1],
            )
        })
        .collect();
    let reference = DetachedCycleBatch::freeze(frame, base.clone());
    for seed in 1..=32 {
        let shuffled = permuted(&base, seed);
        let b = DetachedCycleBatch::freeze(frame, shuffled);
        assert_eq!(
            b.landings, reference.landings,
            "canonical landings equal for seed {seed}"
        );
        assert_eq!(b.batch_hash, reference.batch_hash);
        assert_eq!(b.batch_hash, naive_fnv1a(frame, &b.landings));
    }
}

#[test]
fn freeze_equal_stream_positions_keep_arrival_order() {
    let frame = CycleFrame::new(CycleId(2), DatasetVersion(1));
    let a = mk_slot(2, 10, 1, 7, None, vec![1]);
    let b = mk_slot(2, 10, 1, 7, None, vec![2]);
    let c = mk_slot(2, 10, 1, 7, None, vec![3]);
    let first_key = mk_slot(2, 1, 1, 1, None, vec![9]);
    let frozen = DetachedCycleBatch::freeze(frame, vec![a, b, first_key, c]);
    let p: Vec<u8> = frozen.landings.iter().map(|s| s.payload[0]).collect();
    assert_eq!(p, vec![9, 1, 2, 3], "ties keep arrival order");
}

#[test]
fn image_matches_last_wins_vec_oracle_and_negative_control() {
    let frame = CycleFrame::new(CycleId(3), DatasetVersion(2));
    for seed in 0..60u64 {
        let n = (seed % 97) as usize;
        let mut slots = Vec::with_capacity(n);
        for i in 0..n {
            let row = ((i as u64).wrapping_mul(40_503).wrapping_add(seed * 7)) % 19;
            slots.push(mk_slot(
                3,
                (i as u64) ^ (seed << 20),
                (i % 8) as u32,
                row,
                None,
                vec![(seed + i as u64) as u8; i % 3 + 1],
            ));
        }
        let mut s = slots;
        if seed % 2 != 0 {
            for (i, slot) in s.iter_mut().enumerate() {
                slot.stream_position = (n - i) as u64;
            }
        }
        let b = DetachedCycleBatch::freeze(frame, s);
        let got: Vec<(u64, &[u8])> = b.image().collect();
        let expect = naive_image(&b);
        assert_eq!(got.len(), expect.len());
        assert_eq!(
            b.image().len(),
            expect.len(),
            "ExactSizeIterator::len exact"
        );
        assert!(
            got.windows(2).all(|w| w[0].0 < w[1].0),
            "ascending distinct rows"
        );
        for ((gr, gp), (er, ep)) in got.iter().zip(&expect) {
            assert_eq!(gr, er);
            assert_eq!(*gp, ep.as_slice());
            assert_eq!(b.image_of(*gr), Some(ep.as_slice()));
        }
        if b.landings.is_empty() {
            assert!(b.image().next().is_none());
        } else {
            assert_eq!(b.image_of(u64::MAX), None);
        }
    }

    // Negative control: first-write-wins coalescing diverges on duplicate rows.
    let multi = DetachedCycleBatch {
        frame,
        landings: vec![
            mk_slot(3, 0, 1, 5, None, vec![10]),
            mk_slot(3, 1, 2, 9, None, vec![90]),
            mk_slot(3, 2, 3, 5, None, vec![11]),
        ],
        batch_hash: 0,
    };
    let mut fw: Vec<(u64, &[u8])> = Vec::new();
    for s in &multi.landings {
        if fw.iter().all(|(r, _)| *r != s.row) {
            fw.push((s.row, s.payload.as_slice()));
        }
    }
    fw.sort_by_key(|(r, _)| *r);
    let lw: Vec<(u64, &[u8])> = multi.image().collect();
    assert_ne!(fw, lw, "first-write-wins diverges on multi-write rows");
    assert_eq!(lw, vec![(5u64, &[11u8][..]), (9u64, &[90u8][..])]);

    // Exhaustive public struct literal for DetachedCycleBatch.
    let manual = DetachedCycleBatch {
        frame,
        landings: vec![
            mk_slot(3, 20, 1, 5, None, vec![1, 2]),
            mk_slot(3, 10, 2, 5, None, vec![3, 4]),
            mk_slot(3, 30, 1, 5, None, vec![5, 6]),
        ],
        batch_hash: 12345,
    };
    assert_eq!(manual.image().next(), Some((5u64, &[5u8, 6u8][..])));
    assert_eq!(manual.image().len(), 1);
    assert_eq!(manual.batch_hash, 12345);
}

// ── 3. BatchWriter::drain_casts contract ─────────────────────────────────────

#[test]
fn drain_casts_matches_board_records_and_drain_semantics() {
    let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
    assert_eq!(w.cast_count(), 0);
    let mv1 = mk_move(7, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 1);
    let mv2 = mk_move(8, KanbanColumn::Planning, KanbanColumn::CognitiveWork, 2);
    w.cast(7, vec![mv1], vec![10, 11]);
    w.cast(8, vec![], vec![20]);
    w.cast(7, vec![], vec![]);
    assert_eq!(w.cast_count(), 3);
    assert_eq!(w.casts(), vec![CastId(0), CastId(1), CastId(2)]);

    {
        let mut it = w.drain_casts();
        assert_eq!(it.len(), 3, "ExactSizeIterator length before consuming");
        let first = it.next().unwrap();
        assert_eq!(first.0, CastId(0));
        assert_eq!(first.1, 7);
        assert_eq!(first.2, &[mv1]);
        assert_eq!(first.3, vec![10, 11]);
        // Drop mid-iteration: remaining pending payloads must drain too.
    }
    assert_eq!(w.drain_casts().count(), 0, "drop mid-iteration drains all");
    assert_eq!(w.cast_count(), 3, "board records survive payload drain");
    assert_eq!(w.intent_moves(CastId(0)), Some(&[mv1][..]));
    assert_eq!(w.on_behalf_of(CastId(2)), Some(7));

    let c3 = w.cast(9, vec![mv2], vec![99]);
    assert_eq!(c3, CastId(3), "CastId continues without gap after drain");
    let all: Vec<_> = w
        .drain_casts()
        .map(|(c, o, m, p)| (c, o, m.to_vec(), p))
        .collect();
    assert_eq!(all, vec![(CastId(3), 9, vec![mv2], vec![99])]);
}

// ── 4. persist_cycle validation gates + NoChange fence bypass ────────────────

#[tokio::test]
async fn persist_cycle_rejects_wrong_owner_and_cycle_before_sink_call() {
    let mut sink = MemWal::default();
    let frame = CycleFrame::new(CycleId(4), DatasetVersion(0));
    let bad_owner = mk_slot(
        4,
        0,
        7,
        1,
        Some(mk_move(
            8,
            KanbanColumn::Planning,
            KanbanColumn::CognitiveWork,
            1,
        )),
        vec![1; 32],
    );
    let err = persist_cycle(&mut sink, frame, vec![bad_owner])
        .await
        .unwrap_err();
    assert_eq!(
        err,
        PersistError::OwnerMismatch {
            move_owner: 8,
            landing_owner: 7,
        }
    );
    assert_eq!(sink.calls, 0, "validation runs before commit_cycle");

    let bad_cycle = mk_slot(5, 0, 7, 1, None, vec![1; 32]);
    let err = persist_cycle(&mut sink, frame, vec![bad_cycle])
        .await
        .unwrap_err();
    assert!(matches!(err, PersistError::CycleMismatch { .. }));
    assert_eq!(sink.calls, 0);
    assert!(
        sink.committed.is_empty(),
        "nothing committed on rejected cycles"
    );

    let intent = mk_slot(
        4,
        0,
        7,
        1,
        Some(mk_move(
            7,
            KanbanColumn::Planning,
            KanbanColumn::CognitiveWork,
            1,
        )),
        Vec::new(),
    );
    let out = persist_cycle(
        &mut sink,
        CycleFrame::new(CycleId(4), DatasetVersion(999)),
        vec![intent],
    )
    .await
    .unwrap();
    assert_eq!(
        out,
        CommitOutcome::NoChange {
            head: DatasetVersion(999),
        }
    );
    assert_eq!(sink.calls, 0);
}

// ── 5. recover_and_apply ordered fast path vs sorted fallback oracle ─────────

#[test]
fn recover_and_apply_ordered_and_permuted_slices_agree() {
    // Owner 5 moves form a contiguous legal chain in (cycle, stream_position):
    // sp 0 P->CW, sp 5 None, sp 10 CW->E, sp 20 E->Plan, sp 25 None,
    // sp 30 Plan->P, sp 40 P->CW, sp 45 None, sp 50 CW->E, sp 60 E->Plan, sp 65 None, sp 70 Plan->P.
    let chain = [
        (KanbanColumn::Planning, KanbanColumn::CognitiveWork),
        (KanbanColumn::CognitiveWork, KanbanColumn::Evaluation),
        (KanbanColumn::Evaluation, KanbanColumn::Plan),
        (KanbanColumn::Plan, KanbanColumn::Planning),
    ];
    let mut stream = Vec::new();
    for step in 0..8usize {
        let (from, to) = chain[step % 4];
        let sp = (step as u64) * 10;
        let cycle = step / 3 + 1;
        stream.push(landed(
            cycle as u64,
            mk_slot(
                cycle as u64,
                sp,
                5,
                50,
                Some(mk_move(5, from, to, step as u32 + 1)),
                Vec::new(),
            ),
        ));
        stream.push(landed(1, mk_slot(1, sp + 1, 6, 60, None, Vec::new())));
        if step % 2 == 0 {
            stream.push(landed(
                cycle as u64,
                mk_slot(cycle as u64, sp + 5, 5, 50, None, Vec::new()),
            ));
        }
    }

    // Verify (cycle, stream_position) sort keeps the chain contiguous for phase.
    let mut ref_sorted: Vec<LandedSlot> = stream
        .iter()
        .filter(|ls| ls.slot.owner == 5)
        .cloned()
        .collect();
    ref_sorted.sort_by_key(|ls| (ls.cycle, ls.slot.stream_position));
    // Walk full chain from Planning (no watermark) to check chain legality.
    let mut full_owner = TestOwner::new(5, KanbanColumn::Planning);
    let full = recover_and_apply(&mut full_owner, &ref_sorted, None).expect("full chain legal");
    assert_eq!(full.applied.len(), 8);
    assert_eq!(full.watermark, Some(70));
    assert_eq!(full_owner.phase, KanbanColumn::Planning);

    // Phase after applying through watermark 25: P->CW (0), CW->E (10), E->Plan (20) -> Plan.
    let mut ref_owner = TestOwner::new(5, KanbanColumn::Plan);
    let expected = recover_and_apply(&mut ref_owner, &ref_sorted, Some(25)).expect("tail legal");
    assert_eq!(expected.watermark, Some(70));

    for seed in 0..40u64 {
        let physical = permuted(&stream, seed);
        let mut owner = TestOwner::new(5, KanbanColumn::Plan);
        let got = recover_and_apply(&mut owner, &physical, Some(25)).expect("permuted recovers");
        assert_eq!(got.watermark, expected.watermark);
        assert_eq!(
            got.applied, expected.applied,
            "identical applied order seed {seed}"
        );
        assert_eq!(owner.phase, ref_owner.phase);
    }

    // Idempotent second pass from earned watermark.
    let mut already = ref_owner.clone();
    let second = recover_and_apply(&mut already, &ref_sorted, expected.watermark).unwrap();
    assert_eq!(second.applied.len(), 0);
    assert_eq!(second.watermark, expected.watermark);

    // Negative control: replaying an applied 4-item prefix from earned phase
    // WITHOUT watermark fails StalePhase on the very first move and applies 0 moves.
    let prefix: Vec<LandedSlot> = ref_sorted.iter().take(4).cloned().collect();
    let mut mid_owner = TestOwner::new(5, KanbanColumn::Planning);
    recover_and_apply(&mut mid_owner, &prefix, None).unwrap();
    assert_eq!(mid_owner.phase, KanbanColumn::Plan);
    let mut without_watermark = mid_owner.clone();
    let wrong = recover_and_apply(&mut without_watermark, &prefix, None);
    let (bad_partial, bad_cause) = wrong.expect_err("replay without watermark rejected");
    assert!(matches!(bad_cause, PersistError::StalePhase { .. }));
    assert_eq!(bad_partial.applied.len(), 0);
    assert_eq!(without_watermark.phase, mid_owner.phase);

    // Partial error return on ordered slice (exercises already_ordered path):
    // wrong-owner move after 1 move + 1 intent-only landing.
    let bad_tail = vec![
        landed(
            1,
            mk_slot(
                1,
                100,
                5,
                1,
                Some(mk_move(
                    5,
                    KanbanColumn::Planning,
                    KanbanColumn::CognitiveWork,
                    1,
                )),
                Vec::new(),
            ),
        ),
        landed(1, mk_slot(1, 101, 5, 1, None, Vec::new())),
        landed(
            1,
            mk_slot(
                1,
                102,
                5,
                1,
                Some(mk_move(
                    99,
                    KanbanColumn::CognitiveWork,
                    KanbanColumn::Evaluation,
                    2,
                )),
                Vec::new(),
            ),
        ),
        landed(
            1,
            mk_slot(
                1,
                103,
                5,
                1,
                Some(mk_move(
                    5,
                    KanbanColumn::CognitiveWork,
                    KanbanColumn::Evaluation,
                    3,
                )),
                Vec::new(),
            ),
        ),
    ];
    let mut o = TestOwner::new(5, KanbanColumn::Planning);
    let (partial, cause) = recover_and_apply(&mut o, &bad_tail, None).unwrap_err();
    assert_eq!(
        cause,
        PersistError::OwnerMismatch {
            move_owner: 99,
            landing_owner: 5,
        }
    );
    assert_eq!(partial.applied.len(), 1);
    assert_eq!(
        partial.watermark,
        Some(101),
        "None landing advances watermark"
    );
    assert_eq!(o.phase, KanbanColumn::CognitiveWork);

    // Illegal transition (Planning -> Evaluation) returns Illegal with empty prefix.
    let illegal = vec![landed(
        1,
        mk_slot(
            1,
            7,
            5,
            1,
            Some(mk_move(
                5,
                KanbanColumn::Planning,
                KanbanColumn::Evaluation,
                1,
            )),
            Vec::new(),
        ),
    )];
    let mut o2 = TestOwner::new(5, KanbanColumn::Planning);
    let (partial2, cause2) = recover_and_apply(&mut o2, &illegal, None).unwrap_err();
    assert!(matches!(cause2, PersistError::Illegal(_)));
    assert_eq!(partial2.applied.len(), 0);
    assert_eq!(partial2.watermark, None);
    assert_eq!(o2.phase, KanbanColumn::Planning);
}
