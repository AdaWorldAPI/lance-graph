//! D-LNC-5d — EXO-511 probes P1, P2, P6 and G10 against the PRODUCTION writer.
//!
//! Spec: `.claude/plans/exo511-compaction-middle-ground-v1.md` §5 (G2, G3, G4,
//! G9, G10). PROBES ONLY: nothing here is the D-LNC-5e implementation. The
//! receipt rule (R2), the commit-time check (R3) and a maintenance step (R4,
//! R7, R8) are modelled as probe-local helpers in this test-only module. It is
//! a child of `cycle_sink` so the probes can reach the writer's held handle
//! and its cycle counter, which an integration test cannot.
//!
//! Lance behaviour is a 14.0.2 OBSERVATION, not a contract (lance #3465).
//!
//! Disable runs: `PROBE_DISABLE=<guard>`; each sabotage prints
//! `DISABLE <guard> APPLIED`. Guards: `g2_rule`, `g3_fire`, `g4_adopt`,
//! `g9_counter`, `g10_idempotent`, `g10_projection`, `g10_recover`.
//!
//! Timings: the maintenance step and the next seal's stall are reported in µs,
//! labelled "reported, not gates". Nothing on the seal, scan or query path is
//! timed here.
//!
//! Run: `cargo test -p lance-graph --lib exo511 -- --nocapture --test-threads=1`

use super::*;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use lance::dataset::optimize::{compact_files, CompactionMetrics, CompactionOptions};
use lance::index::DatasetIndexExt;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_planner::persist_sink::{
    persist_cycle, recover_and_apply, CycleFrame, PersistError,
};
use lance_graph_planner::temporal::{classify, QueryReference, TemporalStatus};

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

fn report_cold(label: &str, t: Duration) {
    eprintln!("COLD {label}: {} µs (reported, not gates)", t.as_micros());
}

// ── fixture ─────────────────────────────────────────────────────────────────

const OWNER: MailboxId = 42;
const OTHER: MailboxId = 7;

/// The owner's lifecycle walks Planning → CognitiveWork → Evaluation → Plan →
/// Planning, one step per cycle, so `recover_and_apply` has a legal chain.
fn lifecycle_move(cycle: u64) -> KanbanMove {
    use KanbanColumn::*;
    let (from, to) = match cycle % 4 {
        0 => (Planning, CognitiveWork),
        1 => (CognitiveWork, Evaluation),
        2 => (Evaluation, Plan),
        _ => (Plan, Planning),
    };
    KanbanMove {
        mailbox: OWNER,
        from,
        to,
        witness_chain_position: cycle as u32,
        exec: ExecTarget::Native,
    }
}

/// Two artifact casts per cycle; `variant` changes the payload, so the batch
/// hash differs while the cycle id stays the same.
fn casts(cycle: u64, variant: u8) -> Vec<SweepSlot> {
    let payload = |tag: u64| {
        let mut p = vec![variant; EPISODIC_WITNESS_BYTES];
        p[..8].copy_from_slice(&tag.to_le_bytes());
        p
    };
    vec![
        SweepSlot {
            cycle: CycleId(cycle),
            stream_position: cycle * 10,
            owner: OWNER,
            row: cycle % 5,
            paired_move: Some(lifecycle_move(cycle)),
            payload: payload(cycle * 10),
        },
        SweepSlot {
            cycle: CycleId(cycle),
            stream_position: cycle * 10 + 1,
            owner: OTHER,
            row: 100 + cycle % 3,
            paired_move: None,
            payload: payload(cycle * 10 + 1),
        },
    ]
}

/// Seal `cycle` framed on `base`; returns the outcome.
async fn seal(
    w: &mut LanceCycleWriter,
    cycle: u64,
    base: u64,
    variant: u8,
) -> Result<CommitOutcome, PersistError> {
    persist_cycle(
        w,
        CycleFrame::new(CycleId(cycle), DatasetVersion(base)),
        casts(cycle, variant),
    )
    .await
}

/// Seal cycles `range` in order, each framed on the head the previous one
/// published (the `CycleWriter` framing). Returns `cycle → version`.
async fn seal_run(w: &mut LanceCycleWriter, range: std::ops::Range<u64>) -> BTreeMap<u64, u64> {
    let mut out = BTreeMap::new();
    for c in range {
        let base = w.head().0;
        match seal(w, c, base, 0).await.expect("seal") {
            CommitOutcome::Committed { version, .. } => {
                out.insert(c, version.0);
            }
            other => panic!("cycle {c}: expected Committed, got {other:?}"),
        }
    }
    out
}

struct Owner {
    phase: KanbanColumn,
    cycle: u32,
}
impl MailboxSoaView for Owner {
    fn mailbox_id(&self) -> MailboxId {
        OWNER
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
            mailbox: OWNER,
            from,
            to,
            witness_chain_position: self.cycle,
            exec: ExecTarget::Native,
        }
    }
}

// ── R2 / R3, probe-local ────────────────────────────────────────────────────

/// R2: the derived anchor of a cycle that committed under the fence.
fn publication_version(f: &FrameMeta) -> u64 {
    f.base_version.0 + 1
}

/// R3: the commit-time check. Only `Committed` is checked.
fn receipt_holds_on_commit(base: u64, out: &CommitOutcome) -> bool {
    match out {
        CommitOutcome::Committed { version, .. } => version.0 == base + 1,
        _ => true,
    }
}

/// The operation that produced the version `ds` is checked out at.
async fn op_name(ds: &Dataset) -> String {
    ds.read_transaction()
        .await
        .ok()
        .flatten()
        .map(|t| {
            format!("{:?}", t.operation)
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_else(|| "<none>".into())
}

/// Rows of the frame of `f` visible at `ds` (a count terminal, no decode).
async fn frame_rows(ds: &Dataset, f: &FrameMeta) -> usize {
    ds.count_rows(Some(format!(
        "kind = {KIND_FRAME} AND cycle = {} AND batch_hash = {}",
        f.cycle.0, f.batch_hash
    )))
    .await
    .expect("count")
}

/// R2's check, as the spec states it: version `base+1` exists, its
/// transaction is an Append, and it contains the cycle's frame row. Returns
/// `(holds, op at base+1)`.
async fn receipt_holds(w: &LanceCycleWriter, f: &FrameMeta) -> (bool, String) {
    let ds = w.ds.as_ref().expect("store exists");
    let Ok(at) = ds.checkout_version(publication_version(f)).await else {
        return (false, "<missing>".into());
    };
    let op = op_name(&at).await;
    (op == "Append" && frame_rows(&at, f).await > 0, op)
}

/// R3's recorded fallback: the first version whose manifest holds the frame.
async fn first_version_containing(w: &LanceCycleWriter, f: &FrameMeta) -> Option<u64> {
    let ds = w.ds.as_ref()?;
    for v in f.base_version.0 + 1..=ds.version().version {
        let at = ds.checkout_version(v).await.ok()?;
        if frame_rows(&at, f).await > 0 {
            return Some(v);
        }
    }
    None
}

// ── R4 / R7 / R8, probe-local maintenance ───────────────────────────────────

#[derive(Debug)]
struct Maintained {
    pre_head: u64,
    new_head: u64,
    metrics: CompactionMetrics,
    ops: Vec<(u64, String)>,
    elapsed: Duration,
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    NotAPrefix,
    Indexed,
    NothingToCompact,
}

impl LanceCycleWriter {
    /// The probe's model of `maintain`: compact the fragments of
    /// `checkout(v_cut)` on the HELD handle iff they are the first `k` of the
    /// current manifest and the store has no index (R7), classify every new
    /// version (R8), resync the clock, and hand back the new head. The caller
    /// decides whether to adopt it — that is what G4 tests.
    async fn probe_maintain(&mut self, v_cut: u64) -> Result<Maintained, Refusal> {
        let t = Instant::now();
        let ds = self.ds.as_mut().expect("store exists");
        let old: Vec<u64> = ds
            .checkout_version(v_cut)
            .await
            .expect("checkout v_cut")
            .get_fragments()
            .iter()
            .map(|f| f.id() as u64)
            .collect();
        let current: Vec<u64> = ds.get_fragments().iter().map(|f| f.id() as u64).collect();
        if old.is_empty() || old.len() > current.len() || current[..old.len()] != old[..] {
            return Err(Refusal::NotAPrefix);
        }
        if !ds.load_indices().await.expect("indices").is_empty() {
            return Err(Refusal::Indexed);
        }
        let excluded = current[old.len()..].iter().map(|&f| f as u32).collect();
        let pre_head = ds.version().version;
        let metrics = compact_files(
            ds,
            CompactionOptions {
                excluded_fragment_ids: excluded,
                defer_index_remap: false,
                // Serial tasks: Lance runs rewrite tasks `buffer_unordered`
                // and reserves new fragment ids in completion order, so
                // concurrent groups can land permuted under the id sort.
                num_threads: Some(1),
                ..Default::default()
            },
            None,
        )
        .await
        .expect("compact");
        let new_head = ds.version().version;
        let mut ops = Vec::new();
        for v in pre_head + 1..=new_head {
            let at = ds.checkout_version(v).await.expect("checkout");
            ops.push((v, op_name(&at).await));
        }
        assert!(
            ops.iter()
                .all(|(_, op)| op == "Rewrite" || op == "ReserveFragments"),
            "R8: a non-maintenance op in the compaction window: {ops:?}"
        );
        self.sync_clock();
        if new_head == pre_head {
            return Err(Refusal::NothingToCompact);
        }
        Ok(Maintained {
            pre_head,
            new_head,
            metrics,
            ops,
            elapsed: t.elapsed(),
        })
    }
}

fn tmp_store() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir
        .path()
        .join("cycles.lance")
        .to_string_lossy()
        .to_string();
    (dir, path)
}

// ── P1 / G2 ─────────────────────────────────────────────────────────────────

/// Cycles 0..16, a compaction of an age prefix, then cycles 16 and 17: the
/// derived anchor `base + 1` is the version every append returned, and Lance's
/// own data confirms it. Disable `g2_rule` switches to the T0.3 `base(N+1)`
/// reading, which must go red at exactly the cycle pair around the compaction.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p1_g2_receipt_rule_holds_across_a_compaction() {
    let (_dir, path) = tmp_store();
    let mut w = LanceCycleWriter::open(&path).await.expect("open");
    let mut returned = seal_run(&mut w, 0..16).await;

    // Age prefix: the fragments of cycles 0..=7.
    let m = w.probe_maintain(returned[&7]).await.expect("maintain");
    eprintln!(
        "G2 maintenance: v{} -> v{} ({} versions, ops {:?}); fragments removed {}, added {}",
        m.pre_head,
        m.new_head,
        m.new_head - m.pre_head,
        m.ops,
        m.metrics.fragments_removed,
        m.metrics.fragments_added
    );
    assert_eq!(
        w.head().0,
        m.new_head,
        "the held handle is at the maintenance head"
    );
    returned.extend(seal_run(&mut w, 16..18).await);

    let timeline = w.timeline().await.expect("timeline");
    assert_eq!(timeline.len(), 18, "anti-vacuity: 18 frames");
    let mut strict_failures = Vec::new();
    for f in &timeline {
        let c = f.cycle.0;
        assert_eq!(
            publication_version(f),
            returned[&c],
            "G2 FAIL: cycle {c}: base+1 = {} but the append returned {}",
            publication_version(f),
            returned[&c]
        );
        let (holds, op) = receipt_holds(&w, f).await;
        if !holds {
            strict_failures.push((c, op));
        }
    }
    eprintln!("G2 receipt_holds (strict spec text: op == Append) fails for {strict_failures:?}");
    // The first cycle CREATES the dataset; lance 14.0.2 records that as an
    // Overwrite, not an Append. Every other cycle must hold strictly.
    assert!(
        strict_failures
            .iter()
            .all(|(c, op)| *c == 0 && op == "Overwrite"),
        "G2 FAIL: receipt_holds false beyond the creating cycle: {strict_failures:?}"
    );

    // The T0.3 reading, pub(N) = base(N+1), against the same returned versions.
    let by_cycle: BTreeMap<u64, &FrameMeta> = timeline.iter().map(|f| (f.cycle.0, f)).collect();
    let mut t03_wrong = Vec::new();
    for (&c, f) in &by_cycle {
        let next = by_cycle.get(&(c + 1)).map(|n| n.base_version.0);
        let predicted = if disabled("g2_rule") {
            next
        } else {
            Some(publication_version(f))
        };
        if let Some(p) = predicted {
            if p != returned[&c] {
                t03_wrong.push((c, p, returned[&c]));
            }
        }
    }
    assert!(
        t03_wrong.is_empty(),
        "G2 rule FAIL: (cycle, predicted, returned) {t03_wrong:?}"
    );
    eprintln!("G2 PASS: base+1 == returned version for all 18 cycles, including cycle 16 after the compaction");
}

/// The T0.3 reading is wrong at exactly one cycle in this fixture — measured
/// directly, so the disable run above is not the only witness.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p1_g2_t03_reading_is_wrong_exactly_around_the_compaction() {
    let (_dir, path) = tmp_store();
    let mut w = LanceCycleWriter::open(&path).await.expect("open");
    let mut returned = seal_run(&mut w, 0..16).await;
    w.probe_maintain(returned[&7]).await.expect("maintain");
    returned.extend(seal_run(&mut w, 16..18).await);
    let timeline = w.timeline().await.expect("timeline");
    // Paired by cycle id: after the compaction the stored order is not cycle
    // order (the G5 finding), so neighbours in `timeline()` are not N, N+1.
    let stored: Vec<u64> = timeline.iter().map(|f| f.cycle.0).collect();
    eprintln!("G2 timeline() stored cycle order after the compaction: {stored:?}");
    let base_of: BTreeMap<u64, u64> = timeline
        .iter()
        .map(|f| (f.cycle.0, f.base_version.0))
        .collect();
    let wrong: Vec<u64> = base_of
        .keys()
        .filter(|&&c| base_of.get(&(c + 1)).is_some_and(|&b| b != returned[&c]))
        .copied()
        .collect();
    eprintln!(
        "G2 T0.3 base(N+1) reading is wrong for cycles {wrong:?} (read off the next cycle's base)"
    );
    assert_eq!(
        wrong,
        vec![15],
        "the T0.3 reading must fail only for the cycle before the compaction"
    );
}

// ── P1 / G3 ─────────────────────────────────────────────────────────────────

/// G3 can-fire: a foreign append between the writer's fence and its append.
/// The writer's held head is stale, the fence passes, Lance rebases the append
/// and publishes it at `base + k`, `k > 1`.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p1_g3_foreign_append_moves_the_publication_off_the_anchor() {
    let (_dir, path) = tmp_store();
    let mut w = LanceCycleWriter::open(&path).await.expect("open");
    seal_run(&mut w, 0..4).await;
    let base = w.head().0;

    if !disabled("g3_fire") {
        // A second writer, outside the registry, appends a well-formed frame.
        let foreign = LanceCycleWriter::build_batch(&DetachedCycleBatch::freeze(
            CycleFrame::new(CycleId(900), DatasetVersion(base)),
            casts(900, 9),
        ))
        .expect("batch");
        let mut other = Dataset::open(&path).await.expect("foreign open");
        other
            .append(
                RecordBatchIterator::new(vec![Ok(foreign)], cycle_store_schema()),
                None,
            )
            .await
            .expect("foreign append");
    }

    let out = seal(&mut w, 4, base, 0).await.expect("seal");
    let CommitOutcome::Committed { version, .. } = out else {
        panic!("expected Committed, got {out:?}");
    };
    let k = version.0 - base;
    let frame = w
        .timeline()
        .await
        .expect("timeline")
        .into_iter()
        .find(|f| f.cycle == CycleId(4))
        .expect("frame");
    let (holds, op) = receipt_holds(&w, &frame).await;
    let real = first_version_containing(&w, &frame).await;
    eprintln!(
        "G3 can-fire: base v{base}, published v{} (k = {k}); anchor base+1 = v{} has op {op}; \
         receipt_holds = {holds}; first version holding the frame = {real:?}; commit-time check = {}",
        version.0,
        publication_version(&frame),
        receipt_holds_on_commit(base, &out)
    );
    assert!(
        k > 1,
        "G3 can-fire FAIL: the append published at base + {k}"
    );
    assert!(
        !receipt_holds_on_commit(base, &out),
        "G3 FAIL: the R3 check stayed silent"
    );
    assert_ne!(
        publication_version(&frame),
        version.0,
        "G3: the anchor is not the publication"
    );
    assert!(!holds, "G3 FAIL: receipt_holds accepted a broken anchor");
    assert_eq!(
        real,
        Some(version.0),
        "G3: the manifest walk recovers the real version"
    );
}

/// G3 can-stay-silent: 1000 ordinary cycles, then a compaction and a seal.
/// The commit-time check is run on every cycle; the I/O check on every 100th
/// cycle and on the cycle sealed after the compaction. Evidence, not proof.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p1_g3_silent_over_1000_cycles_and_a_compaction() {
    let (_dir, path) = tmp_store();
    let mut w = LanceCycleWriter::open(&path).await.expect("open");
    let mut returned = BTreeMap::new();
    let mut fired = Vec::new();
    for c in 0..1000u64 {
        let base = w.head().0;
        let out = seal(&mut w, c, base, 0).await.expect("seal");
        if !receipt_holds_on_commit(base, &out) {
            fired.push(c);
        }
        if let CommitOutcome::Committed { version, .. } = out {
            returned.insert(c, version.0);
        }
    }
    let m = w.probe_maintain(returned[&499]).await.expect("maintain");
    let base = w.head().0;
    let out = seal(&mut w, 1000, base, 0).await.expect("seal");
    if !receipt_holds_on_commit(base, &out) {
        fired.push(1000);
    }
    let timeline = w.timeline().await.expect("timeline");
    let mut io_failures = Vec::new();
    for f in timeline
        .iter()
        .filter(|f| f.cycle.0 % 100 == 1 || f.cycle.0 == 1000)
    {
        let (holds, op) = receipt_holds(&w, f).await;
        if !holds {
            io_failures.push((f.cycle.0, op));
        }
    }
    eprintln!(
        "G3 silence: commit-time check fired for {fired:?} over 1001 commits (maintenance v{} -> v{} \
         between cycles 999 and 1000); receipt_holds failures among checked frames: {io_failures:?}",
        m.pre_head, m.new_head
    );
    assert!(fired.is_empty(), "G3 silence FAIL: {fired:?}");
    assert!(
        io_failures.is_empty(),
        "G3 silence FAIL (I/O check): {io_failures:?}"
    );
}

// ── P2 / G4 ─────────────────────────────────────────────────────────────────

/// Maintenance on the held handle, the caller adopts the new head, the next
/// seal commits. Skipping the adoption fences. A compaction through a foreign
/// handle never yields a silent `Committed` with the wrong base.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p2_g4_adoption_fence_and_foreign_compaction() {
    // Arm A: adopt.
    let (_d1, p1) = tmp_store();
    let mut w = LanceCycleWriter::open(&p1).await.expect("open");
    let r = seal_run(&mut w, 0..5).await;
    let old_head = w.head().0;
    let t = Instant::now();
    let m = w.probe_maintain(r[&3]).await.expect("maintain");
    let adopted = if disabled("g4_adopt") {
        old_head
    } else {
        m.new_head
    };
    let out = seal(&mut w, 5, adopted, 0).await;
    let stall = t.elapsed();
    report_cold("G4 maintain (plan+rewrite+commit, held handle)", m.elapsed);
    report_cold("G4 stall: maintain + the next seal", stall);
    eprintln!(
        "G4 adopt: maintenance v{old_head} -> v{} ops {:?}; next seal -> {out:?}",
        m.new_head, m.ops
    );
    match out {
        Ok(CommitOutcome::Committed { version, .. }) => {
            assert_eq!(
                version.0,
                m.new_head + 1,
                "G4: the seal after adoption lands at new_head + 1"
            )
        }
        other => {
            panic!("G4 FAIL: after adopting the maintenance head the seal must commit: {other:?}")
        }
    }

    // Arm B (always runs, the can-fire): skip the adoption.
    let (_d2, p2) = tmp_store();
    let mut w = LanceCycleWriter::open(&p2).await.expect("open");
    let r = seal_run(&mut w, 0..5).await;
    let old_head = w.head().0;
    let m = w.probe_maintain(r[&3]).await.expect("maintain");
    let out = seal(&mut w, 5, old_head, 0).await;
    eprintln!(
        "G4 skip-adoption: framed on v{old_head}, store at v{} -> {out:?}",
        m.new_head
    );
    assert!(
        matches!(
            out,
            Err(PersistError::Commit(CommitError::Fenced { current_head })) if current_head.0 == m.new_head
        ),
        "G4 FAIL: skipping the adoption must fence: {out:?}"
    );
    assert_eq!(w.head().0, m.new_head, "G4: a fenced seal writes nothing");

    // Arm C: compaction through a foreign handle. The writer's head is stale.
    let (_d3, p3) = tmp_store();
    let mut w = LanceCycleWriter::open(&p3).await.expect("open");
    seal_run(&mut w, 0..5).await;
    let stale = w.head().0;
    let mut other = Dataset::open(&p3).await.expect("foreign open");
    let young: Vec<u32> = other.get_fragments()[4..]
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    let fm = compact_files(
        &mut other,
        CompactionOptions {
            excluded_fragment_ids: young,
            ..Default::default()
        },
        None,
    )
    .await
    .expect("foreign compact");
    let foreign_head = other.version().version;
    let out = seal(&mut w, 5, stale, 0).await;
    eprintln!(
        "G4 foreign compaction: v{stale} -> v{foreign_head} (removed {}); the writer framed on its \
         stale v{stale} -> {out:?}; commit-time check = {:?}",
        fm.fragments_removed,
        out.as_ref().map(|o| receipt_holds_on_commit(stale, o))
    );
    if let Ok(o @ CommitOutcome::Committed { version, .. }) = &out {
        assert!(
            version.0 == stale + 1 || !receipt_holds_on_commit(stale, o),
            "G4 FAIL: a silent Committed with the wrong base"
        );
        assert_ne!(
            version.0,
            stale + 1,
            "G4: observed — the append rebased over the foreign compaction"
        );
    }
}

// ── P6 / G9 ─────────────────────────────────────────────────────────────────

/// A reopened writer seeds its counter from the durable maximum and never
/// re-publishes a durable cycle. Arm (a): a batch for an old cycle framed on
/// the CURRENT head (how a restarted `CycleWriter` frames) is `HashConflict`;
/// that arm is the one the counter guards, because with `base == head` the
/// fence passes. Arm (b): a true replay — the SAME frozen frame, original
/// base included (the hash covers it, `persist_sink.rs:394-400`) — is
/// `Reconciled`. Disable `g9_counter` forces the counter back to 0.
#[tokio::test(flavor = "multi_thread")]
async fn exo511_p6_g9_reopened_writer_never_reuses_a_durable_cycle() {
    let (_dir, path) = tmp_store();
    let first = {
        let mut w = LanceCycleWriter::open(&path).await.expect("open");
        seal_run(&mut w, 0..6).await
    };
    let mut w = LanceCycleWriter::open(&path).await.expect("reopen");
    assert_eq!(
        w.committed_through,
        Some(CycleId(5)),
        "G9: seeded from the durable maximum"
    );
    if disabled("g9_counter") {
        w.committed_through = Some(CycleId(0));
    }
    let head = w.head().0;
    for c in 1..6u64 {
        let out = seal(&mut w, c, head, 1).await;
        assert!(
            matches!(out, Err(PersistError::Commit(CommitError::HashConflict { cycle, .. })) if cycle.0 == c),
            "G9 FAIL: cycle {c} framed on the current head must be HashConflict, got {out:?}"
        );
    }
    for c in 0..6u64 {
        let original_base = first[&c] - 1;
        let out = seal(&mut w, c, original_base, 0).await;
        assert!(
            matches!(out, Ok(CommitOutcome::Reconciled { cycle, .. }) if cycle.0 == c),
            "G9 FAIL: replaying cycle {c} with its original frame must reconcile, got {out:?}"
        );
    }
    let timeline = w.timeline().await.expect("timeline");
    let mut per_cycle: BTreeMap<u64, usize> = BTreeMap::new();
    for f in &timeline {
        *per_cycle.entry(f.cycle.0).or_default() += 1;
    }
    eprintln!(
        "G9 frames per cycle after 5 conflicts + 6 replays: {per_cycle:?}; head v{head} -> v{}",
        w.head().0
    );
    assert!(
        per_cycle.values().all(|&n| n == 1),
        "G9 FAIL: a durable cycle was published twice"
    );
    assert_eq!(w.head().0, head, "G9: conflicts and replays add no version");
    eprintln!("G9 PASS: 5 HashConflict, 6 Reconciled, one frame per cycle, head unchanged");
}

// ── G10 ─────────────────────────────────────────────────────────────────────

/// Folded counts and sums over the lanes; never decoded rows.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Fold {
    rows_by_kind: [u64; 3],
    sum_cycle: u64,
    sum_stream_position: u64,
    sum_row: u64,
}

/// Fold over `ds`. With `q`, a row is admitted iff its derived version
/// (`base_version + 1`, the R2 anchor) classifies Contemporary at `q` — the
/// `QueryReference::at` projection over one scan.
async fn fold(ds: &Dataset, q: Option<&QueryReference>, off_by_one: bool) -> Fold {
    let mut sc = ds.scan();
    sc.project(&["kind", "cycle", "base_version", "stream_position", "row"])
        .expect("project");
    let mut s = sc.try_into_stream().await.expect("scan");
    let mut f = Fold::default();
    while let Some(b) = s.try_next().await.expect("batch") {
        let kind: &UInt8Array = b
            .column_by_name("kind")
            .and_then(|c| c.as_any().downcast_ref())
            .expect("kind");
        let u = |n: &str| -> &UInt64Array {
            b.column_by_name(n)
                .and_then(|c| c.as_any().downcast_ref())
                .expect(n)
        };
        let (cycle, base, sp, row) = (
            u("cycle"),
            u("base_version"),
            u("stream_position"),
            u("row"),
        );
        for i in 0..b.num_rows() {
            if let Some(q) = q {
                let v = base.value(i) + if off_by_one { 0 } else { 1 };
                if classify(v, 0, q) != TemporalStatus::Contemporary {
                    continue;
                }
            }
            f.rows_by_kind[kind.value(i) as usize] += 1;
            f.sum_cycle += cycle.value(i);
            f.sum_stream_position += sp.value(i);
            f.sum_row += row.value(i);
        }
    }
    f
}

#[tokio::test(flavor = "multi_thread")]
async fn exo511_g10_idempotent_recover_invariant_projection_invariant() {
    let (_dir, path) = tmp_store();
    let mut w = LanceCycleWriter::open(&path).await.expect("open");
    let pubs = seal_run(&mut w, 0..10).await;

    // Before: recovery and the projections at every cycle anchor.
    let sealed_pre = w.scan_sealed(None).await.expect("scan_sealed");
    let rec_pre = recover_and_apply(
        &mut Owner {
            phase: KanbanColumn::Planning,
            cycle: 0,
        },
        &sealed_pre,
        None,
    )
    .expect("recover");
    assert_eq!(
        rec_pre.applied.len(),
        10,
        "anti-vacuity: one applied move per cycle"
    );
    let latest_pre = w.ds.clone().expect("ds");
    let mut checkout_pre = BTreeMap::new();
    let mut at_pre = BTreeMap::new();
    for &v in pubs.values() {
        checkout_pre.insert(
            v,
            fold(
                &latest_pre.checkout_version(v).await.expect("co"),
                None,
                false,
            )
            .await,
        );
        at_pre.insert(
            v,
            fold(&latest_pre, Some(&QueryReference::at(v, 0)), false).await,
        );
    }

    // Compact the prefix of cycles 0..=5.
    let m = w.probe_maintain(pubs[&5]).await.expect("maintain");
    eprintln!(
        "G10 maintenance v{} -> v{} ops {:?}",
        m.pre_head, m.new_head, m.ops
    );

    // (1) The same compaction again: 0 fragments removed, 0 versions added.
    let ds = w.ds.as_mut().expect("ds");
    let young: Vec<u32> = ds.get_fragments()[1..]
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    let mut again = CompactionOptions {
        excluded_fragment_ids: young,
        ..Default::default()
    };
    if disabled("g10_idempotent") {
        again.excluded_fragment_ids.clear();
    }
    let pre2 = ds.version().version;
    let m2 = compact_files(ds, again, None).await.expect("compact again");
    let added = ds.version().version - pre2;
    eprintln!(
        "G10 second compaction: removed {}, added {} fragments, {added} versions",
        m2.fragments_removed, m2.fragments_added
    );
    assert_eq!(
        (m2.fragments_removed, added),
        (0, 0),
        "G10 FAIL: compaction is not idempotent"
    );
    // R7 as written refuses a second maintain with the same V_cut: the
    // fragments of checkout(V_cut) are no longer in the current manifest.
    let second = w.probe_maintain(pubs[&5]).await;
    eprintln!(
        "G10 second maintain with the same V_cut -> {:?}",
        second.as_ref().map(|m| m.new_head)
    );
    assert_eq!(
        second.err(),
        Some(Refusal::NotAPrefix),
        "G10: R7 refuses, it does not recompact"
    );

    // (2) recover_and_apply: same input order, same result.
    let mut sealed_post = w.scan_sealed(None).await.expect("scan_sealed");
    if disabled("g10_recover") {
        sealed_post.remove(0);
    }
    let rec_post = recover_and_apply(
        &mut Owner {
            phase: KanbanColumn::Planning,
            cycle: 0,
        },
        &sealed_post,
        None,
    );
    let order = |v: &[LandedSlot]| v.iter().map(|l| l.cycle.0).collect::<Vec<_>>();
    eprintln!(
        "G10 scan_sealed cycle order before {:?} after {:?}",
        order(&sealed_pre),
        order(&sealed_post)
    );
    // Pinned 14.0.2 observation (the G5 finding): the stored order changes,
    // the multiset does not. `recover_and_apply` sorts by (cycle,
    // stream_position) on the restart path, so its result must not change.
    let key = |l: &LandedSlot| (l.cycle.0, l.slot.stream_position);
    let mut a: Vec<_> = sealed_pre.iter().map(key).collect();
    let mut b: Vec<_> = sealed_post.iter().map(key).collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(
        a, b,
        "G10 FAIL: scan_sealed lost or gained landings across compaction"
    );
    assert_ne!(
        sealed_post, sealed_pre,
        "G10 pin: scan_sealed stored order did not change"
    );
    assert_eq!(
        rec_post.as_ref().ok(),
        Some(&rec_pre),
        "G10 FAIL: recover_and_apply changed"
    );

    // (3) Projections at every cycle anchor and at the maintenance versions.
    seal_run(&mut w, 10..12).await;
    let latest_post = w.ds.clone().expect("ds");
    let sabotage = disabled("g10_projection");
    for &v in pubs.values() {
        let co = fold(
            &latest_post.checkout_version(v).await.expect("co"),
            None,
            false,
        )
        .await;
        let at = fold(&latest_post, Some(&QueryReference::at(v, 0)), sabotage).await;
        assert_eq!(
            co, checkout_pre[&v],
            "G10 FAIL: checkout(v{v}) fold changed across compaction"
        );
        assert_eq!(
            at, at_pre[&v],
            "G10 FAIL: at(v{v}) projection changed across compaction"
        );
        assert_eq!(
            at, co,
            "G10 FAIL: at(v{v}) over the latest scan != checkout(v{v})"
        );
    }
    let last_cycle_pub = pubs[&9];
    for &(vm, ref op) in &m.ops {
        let co = fold(
            &latest_post.checkout_version(vm).await.expect("co"),
            None,
            false,
        )
        .await;
        let at = fold(&latest_post, Some(&QueryReference::at(vm, 0)), sabotage).await;
        assert_eq!(
            co, checkout_pre[&last_cycle_pub],
            "G10 FAIL: maintenance v{vm} ({op}) adds rows"
        );
        assert_eq!(at, co, "G10 FAIL: at(v{vm}) != checkout(v{vm})");
    }
    eprintln!(
        "G10 PASS: second compaction 0/0; recover_and_apply identical ({} moves); folds at {} cycle \
         anchors and {} maintenance versions identical before/after",
        rec_pre.applied.len(),
        pubs.len(),
        m.ops.len()
    );
}
