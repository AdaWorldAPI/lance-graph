#![cfg(feature = "cycle-driver")]
//! W0 (EXO-584): resident work keeps running while the seal is held at the sink.
//!
//! Real `MailboxSoA` owners cast through `cast_on_behalf` into the real
//! `BatchWriter`; `collect_casts` partitions; the background `CycleWriter`
//! (which owns the sink) seals. The sink is an in-file fake whose commit waits
//! on a gate the test controls, so "the sink is slow" is a fact of the test,
//! not a timing.
//!
//! No production code is added or changed. `MailboxFleet` is not used: each
//! sealed transition is applied with the owner's own `try_advance_phase`.
//!
//! **PARTIAL.** The payload is an owned `Vec<u8>` copy of the resident value
//! taken at cast time (`SweepSlot::payload`), not a descriptor resolved against
//! the live store at flush. The last test pins that difference. Closing it is
//! EXO-558 / EXO-561.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cognitive_shader_driver::mailbox_soa::MailboxSoA;
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, WalSink,
    WriteFailed,
};
use lance_graph_supervisor::cycle_driver::{collect_casts, restage_held, SealedCycle};
use lance_graph_supervisor::cycle_writer::cycle_writer;
use tokio::sync::Semaphore;

type Owner = MailboxSoA<16>;

const IDS: [MailboxId; 4] = [3, 5, 7, 9];
/// The resident row every owner writes (one row per owner: `collect_casts`
/// takes the row from the owner, not from the cast).
const ROW: usize = 2;

fn owners() -> Vec<Owner> {
    IDS.iter()
        .map(|&id| MailboxSoA::new(id, (id & 0x3F) as u8, 1.0))
        .collect()
}

fn mv(mailbox: MailboxId, from: KanbanColumn, to: KanbanColumn) -> KanbanMove {
    KanbanMove {
        mailbox,
        from,
        to,
        witness_chain_position: 0,
        exec: ExecTarget::Native,
    }
}

/// One-writer fake: commits wait on `gate` (when set), every committed batch
/// is kept so the test can read the image the store received.
struct GatedSink {
    head: u64,
    gate: Option<Arc<Semaphore>>,
    entered: Arc<AtomicUsize>,
    batches: Vec<DetachedCycleBatch>,
}

impl WalSink for GatedSink {
    async fn commit_cycle(
        &mut self,
        batch: &DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.acquire().await.expect("gate open").forget();
        }
        if batch.frame.base_version.0 != self.head {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(self.head),
            });
        }
        self.head += 1;
        let out = CommitOutcome::Committed {
            version: DatasetVersion(self.head),
            cycle: batch.frame.cycle,
            batch_hash: batch.batch_hash,
        };
        self.batches.push(batch.clone());
        Ok(out)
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

fn gated_sink() -> (GatedSink, Arc<Semaphore>, Arc<AtomicUsize>) {
    let gate = Arc::new(Semaphore::new(0));
    let entered = Arc::new(AtomicUsize::new(0));
    let sink = GatedSink {
        head: 0,
        gate: Some(gate.clone()),
        entered: entered.clone(),
        batches: Vec::new(),
    };
    (sink, gate, entered)
}

async fn yield_until(mut done: impl FnMut() -> bool) {
    for _ in 0..10_000 {
        if done() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("condition never became true");
}

/// One eligible resident operation: owner `i` writes `value` into its own row
/// and casts the new value on its own behalf. Returns the cast value.
fn resident_op(
    o: &mut Owner,
    w: &mut BatchWriter<Vec<u8>>,
    value: u64,
    moves: Vec<KanbanMove>,
) -> u64 {
    o.set_temporal(ROW, value);
    let live = o.temporal_at(ROW);
    o.cast_on_behalf(w, moves, live.to_le_bytes().to_vec());
    live
}

/// The independent reference: per row (= owner id), the last value cast in
/// this cycle. Built from the test's own record, never from the writer.
fn reference_image(record: &[(MailboxId, u64)]) -> BTreeMap<u64, Vec<u8>> {
    let mut image = BTreeMap::new();
    for &(owner, v) in record {
        image.insert(u64::from(owner), v.to_le_bytes().to_vec());
    }
    image
}

/// Apply a sealed cycle's transitions owner by owner, in stream order, with
/// the owner's own checked mutator.
fn apply(owners: &mut [Owner], sealed: &SealedCycle) -> Vec<(MailboxId, KanbanColumn)> {
    let mut out = Vec::new();
    for t in &sealed.transitions {
        let o = owners
            .iter_mut()
            .find(|o| o.mailbox_id() == t.owner)
            .expect("sealed owner is resident");
        assert_eq!(o.phase(), t.mv.from, "sealed move starts at the live phase");
        o.try_advance_phase(t.mv.to).expect("legal sealed step");
        out.push((t.owner, t.mv.to));
    }
    out
}

/// How the producer treats the writer: hand off and keep going, or wait for
/// durability before the next piece of work (the negative control).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Overlap,
    Barrier,
}

/// What a run observed.
#[derive(Debug)]
struct Run {
    /// Resident operations completed while cycle 1's commit was held.
    ops_while_held: usize,
    /// Owner phases at the moment the held commit was released.
    phases_while_held: Vec<KanbanColumn>,
    /// Images the store received, one per committed cycle.
    images: Vec<BTreeMap<u64, Vec<u8>>>,
    /// Reference images built from the producer's own record.
    reference: Vec<BTreeMap<u64, Vec<u8>>>,
    /// Transitions applied after each seal, in order.
    applied: Vec<Vec<(MailboxId, KanbanColumn)>>,
    /// Final phases.
    final_phases: Vec<KanbanColumn>,
    /// `energy` column addresses before and after: equal = never reloaded.
    columns_moved: bool,
}

/// Two cycles over four resident owners.
///
/// Cycle 1: every owner casts twice (stacked: last state wins), and owner 7
/// casts TWO moves, so one is sealed and one is held. Cycle 2 is the work done
/// while cycle 1's commit is held, plus the re-staged held move.
fn drive(mode: Mode) -> Run {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        let (sink, gate, entered) = gated_sink();
        let (writer, handle) = cycle_writer(sink, DatasetVersion(0), 2);
        let ops = Rc::new(Cell::new(0usize));
        let held_snapshot = Rc::new(Cell::new(usize::MAX));
        let phases_snapshot: Rc<std::cell::RefCell<Vec<KanbanColumn>>> = Rc::default();

        let producer_ops = ops.clone();
        let producer_entered = entered.clone();
        let phase_probe = phases_snapshot.clone();
        let producer = async move {
            let mut owners = owners();
            let before: Vec<*const f32> = owners.iter().map(|o| o.energy().as_ptr()).collect();
            let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
            let mut reference = Vec::new();
            let mut applied = Vec::new();

            // ── cycle 1 ──
            let mut rec1 = Vec::new();
            for (i, o) in owners.iter_mut().enumerate() {
                let id = o.mailbox_id();
                let first = vec![mv(id, KanbanColumn::Planning, KanbanColumn::CognitiveWork)];
                rec1.push((id, resident_op(o, &mut w, 100 + i as u64, first)));
                // Stacked second cast; owner 7 also casts a second move.
                let extra = if id == 7 {
                    vec![mv(
                        id,
                        KanbanColumn::CognitiveWork,
                        KanbanColumn::Evaluation,
                    )]
                } else {
                    vec![]
                };
                rec1.push((id, resident_op(o, &mut w, 200 + i as u64, extra)));
            }
            reference.push(reference_image(&rec1));
            let c1 = collect_casts(&mut w, CycleId(1), 0, u64::from);
            assert_eq!(c1.held.len(), 1, "owner 7's second move is held");
            let mut t1 = handle.try_submit(CycleId(1), c1.slots).expect("submit 1");
            match mode {
                // Start the next work only once the writer is inside the held
                // commit, so the work below genuinely overlaps it.
                Mode::Overlap => yield_until(|| producer_entered.load(Ordering::SeqCst) == 1).await,
                Mode::Barrier => {
                    let mut h = handle.clone();
                    h.wait_durable(CycleId(1)).await.expect("cycle 1 durable");
                }
            }

            // ── resident work while cycle 1 may still be at the sink ──
            restage_held(&mut w, c1.held);
            let mut rec2 = Vec::new();
            for (i, o) in owners.iter_mut().enumerate() {
                let id = o.mailbox_id();
                rec2.push((id, resident_op(o, &mut w, 300 + i as u64, vec![])));
                producer_ops.set(producer_ops.get() + 1);
            }
            *phase_probe.borrow_mut() = owners.iter().map(|o| o.phase()).collect();
            if mode == Mode::Overlap {
                assert!(t1.try_sealed().is_none(), "cycle 1 is still at the sink");
                assert_eq!(handle.durable().through, None, "nothing durable yet");
            }
            reference.push(reference_image(&rec2));
            let c2 = collect_casts(&mut w, CycleId(2), 1_000, u64::from);
            let t2 = handle.try_submit(CycleId(2), c2.slots).expect("submit 2");

            // ── apply each cycle only after its ticket resolves ──
            let s1 = t1.wait().await.expect("cycle 1 seals");
            applied.push(apply(&mut owners, &s1));
            let s2 = t2.sealed().await.expect("cycle 2 seals");
            applied.push(apply(&mut owners, &s2));
            drop(handle);

            let after: Vec<*const f32> = owners.iter().map(|o| o.energy().as_ptr()).collect();
            (
                reference,
                applied,
                owners.iter().map(|o| o.phase()).collect::<Vec<_>>(),
                before != after,
            )
        };

        let opener_ops = ops.clone();
        let snapshot = held_snapshot.clone();
        let opener = async move {
            yield_until(|| entered.load(Ordering::SeqCst) == 1).await;
            // Give the producer every chance to run while the commit is held.
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            snapshot.set(opener_ops.get());
            gate.add_permits(8);
        };

        let (exit, (reference, applied, final_phases, columns_moved), ()) =
            tokio::join!(writer.run(), producer, opener);
        Run {
            ops_while_held: held_snapshot.get(),
            phases_while_held: phases_snapshot.take(),
            images: exit
                .sink
                .batches
                .iter()
                .map(|b| b.image().map(|(r, p)| (r, p.to_vec())).collect())
                .collect(),
            reference,
            applied,
            final_phases,
            columns_moved,
        }
    })
}

/// FAILS IF: resident work stops progressing while the sink holds cycle 1, an
/// owner's phase moves before its cycle's ticket resolves, an owner's columns
/// are reloaded, or the store image differs from the reference built from the
/// producer's own record.
#[test]
fn resident_work_progresses_while_the_seal_is_held() {
    let run = drive(Mode::Overlap);
    assert_eq!(
        run.ops_while_held,
        IDS.len(),
        "every op ran during the hold"
    );
    assert!(
        run.phases_while_held
            .iter()
            .all(|&p| p == KanbanColumn::Planning),
        "no phase moved before cycle 1's ticket: {:?}",
        run.phases_while_held
    );
    assert!(!run.columns_moved, "owners were never reloaded");
    assert_eq!(run.images.len(), 2, "one commit per cycle");
    assert_eq!(run.images, run.reference, "store image == reference");
    // Stacked casts coalesced: cycle 1 holds the SECOND value of each owner.
    assert_eq!(run.images[0][&7], 202u64.to_le_bytes().to_vec());
}

/// FAILS IF: more than one move per owner is sealed in a cycle, a held move is
/// dropped instead of sealing next cycle, or moves apply out of order.
#[test]
fn one_sealed_move_per_owner_and_the_held_move_lands_next_cycle() {
    let run = drive(Mode::Overlap);
    let cw = KanbanColumn::CognitiveWork;
    assert_eq!(
        run.applied[0],
        vec![(3, cw), (5, cw), (7, cw), (9, cw)],
        "cycle 1: one move per owner, in cast order"
    );
    assert_eq!(
        run.applied[1],
        vec![(7, KanbanColumn::Evaluation)],
        "cycle 2: owner 7's held move, and nothing else"
    );
    assert_eq!(run.final_phases, vec![cw, cw, KanbanColumn::Evaluation, cw]);
}

/// Negative control. FAILS IF: a producer that waits for durability after
/// each submit still gets work done while the commit is held (the overlap
/// assertion above would then prove nothing), or the barrier changes the
/// result.
#[test]
fn a_durability_barrier_loses_the_overlap_but_not_the_result() {
    let barrier = drive(Mode::Barrier);
    assert_eq!(barrier.ops_while_held, 0, "nothing ran during the hold");
    let overlap = drive(Mode::Overlap);
    assert_eq!(barrier.images, overlap.images, "same store content");
    assert_eq!(barrier.applied, overlap.applied, "same transitions");
    assert_eq!(barrier.final_phases, overlap.final_phases);
}

/// FAILS IF: the writer starts reading the LIVE store at flush (the module
/// doc's stated contract) — then this test must be re-pinned.
///
/// Pins a GAP: `batch_writer.rs` says the sink reads the live backing store at
/// flush, so one flush coalesces to the latest state. The code copies the
/// value into `SweepSlot::payload` at cast time; a resident write after the
/// last cast is not in the image.
#[test]
fn finding_the_image_is_the_cast_time_copy_not_the_live_row() {
    let mut owners = owners();
    let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
    let o = &mut owners[0];
    resident_op(o, &mut w, 41, vec![]);
    o.set_temporal(ROW, 42); // resident write after the last cast
    let c = collect_casts(&mut w, CycleId(1), 0, u64::from);
    let batch = DetachedCycleBatch::freeze(
        lance_graph_planner::persist_sink::CycleFrame::new(CycleId(1), DatasetVersion(0)),
        c.slots,
    );
    assert_eq!(
        batch.image_of(3),
        Some(&41u64.to_le_bytes()[..]),
        "cast-time value"
    );
    assert_eq!(o.temporal_at(ROW), 42, "the live row moved on");
}

/// FAILS IF: the writer's intent board starts being pruned after a drain.
///
/// Pins a GAP: `drain_pending_payloads` clears the payloads, but `board` (the
/// cast → moves map that `collect_casts` reads back) is never cleared, so a
/// long-lived writer grows by one entry per cast for its whole life.
#[test]
fn finding_the_intent_board_grows_across_cycles() {
    let mut owners = owners();
    let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
    let mut sizes = Vec::new();
    for cycle in 1..=3u64 {
        for o in owners.iter_mut() {
            resident_op(o, &mut w, cycle, vec![]);
        }
        let _ = collect_casts(&mut w, CycleId(cycle), cycle * 100, u64::from);
        sizes.push(w.casts().len());
    }
    assert_eq!(sizes, vec![4, 8, 12], "one entry per cast, never pruned");
}

/// Cost report, not a gate. Release:
/// `cargo test -p lance-graph-supervisor --features cycle-driver --release
///  --test w0_batchwriter_overlap cost_report -- --ignored --nocapture`
#[test]
#[ignore = "timing report; run in release"]
fn cost_report() {
    use std::time::Instant;
    const N: usize = 16;
    const CASTS: usize = 4096;
    let mut owners: Vec<MailboxSoA<N>> = (0..N as MailboxId)
        .map(|id| MailboxSoA::new(id, 0, 1.0))
        .collect();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        let (sink, gate, entered) = gated_sink();
        let (writer, handle) = cycle_writer(sink, DatasetVersion(0), 1);
        let ((), ()) = tokio::join!(
            async move {
                writer.run().await;
            },
            async move {
                let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
                let t = Instant::now();
                for k in 0..CASTS {
                    let o = &mut owners[k % N];
                    o.set_temporal(ROW, k as u64);
                    let v = o.temporal_at(ROW);
                    o.cast_on_behalf(&mut w, vec![], v.to_le_bytes().to_vec());
                }
                let cast_ns = t.elapsed().as_nanos() as f64 / CASTS as f64;
                let t = Instant::now();
                let c = collect_casts(&mut w, CycleId(1), 0, u64::from);
                let collect_ns = t.elapsed().as_nanos();
                let t = Instant::now();
                let ticket = handle.try_submit(CycleId(1), c.slots).expect("submit");
                let submit_ns = t.elapsed().as_nanos();
                yield_until(|| entered.load(Ordering::SeqCst) == 1).await;
                // Resident work while the commit is held.
                let t = Instant::now();
                for k in 0..CASTS {
                    let o = &mut owners[k % N];
                    o.set_temporal(ROW, k as u64);
                    let v = o.temporal_at(ROW);
                    o.cast_on_behalf(&mut w, vec![], v.to_le_bytes().to_vec());
                }
                let held_ns = t.elapsed().as_nanos() as f64 / CASTS as f64;
                let c2 = collect_casts(&mut w, CycleId(2), 10_000, u64::from);
                // Depth 1: cycle 1 left the queue for the commit, so cycle 2 fits.
                let full = handle.try_submit(CycleId(2), c2.slots).is_ok();
                let backlog = handle.try_submit(CycleId(3), Vec::new()).is_err();
                gate.add_permits(8);
                ticket.sealed().await.expect("seal");
                drop(handle);
                eprintln!(
                    "cast_on_behalf {cast_ns:.1} ns/cast | collect_casts {collect_ns} ns for {CASTS} | \
                     try_submit {submit_ns} ns | resident op+cast while held {held_ns:.1} ns | \
                     queue depth 1: cycle 2 accepted={full}, cycle 3 refused={backlog} | \
                     board entries after 2 cycles {}",
                    w.casts().len()
                );
            }
        );
    });
}
