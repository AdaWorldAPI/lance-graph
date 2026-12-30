//! KIMI-HELIX-WRITER-01-B — complete Flow landing-path benchmark.
//!
//! Measures the real `Board` loop end to end rather than standalone
//! `seal_cycle`: stage -> `BatchWriter` -> `collect_casts` -> `seal_cycle` ->
//! `persist_cycle` -> `commit_cycle` (in-memory `WalSink` storing the coalesced
//! image + metadata, not Lance I/O) -> `apply_sealed_transitions` /
//! `try_advance_phase` -> `on_applied` thought triggers -> `take_landed` ->
//! `ResidentW0` W0 write -> new W0 address index — with SUCCESSFUL W0 version
//! advancement on every round.
//!
//! Runs in release and prints microseconds (column suffix `_us`):
//! `cargo run --release --manifest-path crates/lance-graph-flow/Cargo.toml \
//!    --features cycle --example flow_seal_path -- [--runs 15] [--workload NAME]`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
use lance_graph_flow::cycle::{Board, Rows, Thinking, ThoughtCycle, W0Source};
use lance_graph_flow::resident::{ResidentW0, W0Log};
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, WalSink,
    WriteFailed,
};
use lance_graph_supervisor::cycle_driver::MailboxFleet;
use lance_graph_thought_git::spaces::reads::Checkout;
use lance_graph_thought_git::spaces::row_bytes;

const BYTE: usize = 200;
const N_ROWS: usize = 64;

struct CountingHeap;
static ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingHeap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, std::sync::atomic::Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, std::sync::atomic::Ordering::Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BYTES.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
    }
}

#[global_allocator]
static HEAP: CountingHeap = CountingHeap;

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
    fn of(mailboxes: usize) -> Self {
        Self(
            (1..=mailboxes as u32)
                .map(|id| (id, Owner(id, K::Planning)))
                .collect(),
        )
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

struct CommitRec {
    cycle: CycleId,
    version: V,
    hash: u64,
    image: Vec<(u64, Vec<u8>)>,
}

#[derive(Default)]
struct WalInner {
    head: u64,
    commits: Vec<CommitRec>,
}

#[derive(Default, Clone)]
struct SharedWal(Arc<Mutex<WalInner>>);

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
        if batch.frame.base_version != V(st.head) {
            return Err(CommitError::Fenced {
                current_head: V(st.head),
            });
        }
        let image: Vec<(u64, Vec<u8>)> = batch.image().map(|(r, p)| (r, p.to_vec())).collect();
        let cycle = batch.frame.cycle;
        let hash = batch.batch_hash;
        st.head += 1;
        let version = V(st.head);
        st.commits.push(CommitRec {
            cycle,
            version,
            hash,
            image,
        });
        Ok(CommitOutcome::Committed {
            version,
            cycle,
            batch_hash: hash,
        })
    }

    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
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
    row_idx: usize,
    key: NodeGuid,
    guess: Vec<(MethodRef, u8)>,
    seen: Option<u8>,
}

impl Thinking for Mind {
    fn think(&mut self, m: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
        let (_, byte) = self.guess.iter().find(|(g, _)| g == m)?;
        let mut row = row_bytes(&w0[self.row_idx]);
        row[BYTE] = *byte;
        Some(vec![(w0[self.row_idx].key, row)])
    }

    fn observe(
        &mut self,
        _m: &MethodRef,
        predicted: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)> {
        let said = predicted.read(self.key).ok()?[BYTE];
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

fn row_guid(i: u32) -> NodeGuid {
    NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1)
}

fn base_rows() -> Vec<NodeRow> {
    (0..N_ROWS as u32)
        .map(|i| NodeRow {
            key: row_guid(i),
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

fn dur_us(d: Duration) -> f64 {
    d.as_nanos() as f64 / 1000.0
}

fn median_u64(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn median_f64(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn p95_us(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let idx = ((v.len() - 1) as f64 * 0.95).round() as usize;
    v[idx.min(v.len() - 1)]
}

struct RowStats {
    times: Vec<f64>,
    allocs: Vec<u64>,
    bytes: Vec<u64>,
}

impl RowStats {
    fn new() -> Self {
        Self {
            times: Vec::new(),
            allocs: Vec::new(),
            bytes: Vec::new(),
        }
    }

    fn record(&mut self, d: Duration, allocs: u64, bytes: u64) {
        self.times.push(dur_us(d));
        self.allocs.push(allocs);
        self.bytes.push(bytes);
    }

    fn report(&mut self, name: &str, mailboxes: usize, alternatives: usize) {
        let med = median_f64(&mut self.times);
        let p95 = p95_us(&mut self.times);
        let al = median_u64(&mut self.allocs);
        let by = median_u64(&mut self.bytes);
        println!("release\t{name}\t{mailboxes}\t{alternatives}\t{med:.3}\t{p95:.3}\t{al}\t{by}");
    }
}

fn seg_now() -> (u64, u64) {
    use std::sync::atomic::Ordering;
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut runs = 15usize;
    let mut filter: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--runs" if i + 1 < args.len() => {
                runs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--workload" if i + 1 < args.len() => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let w = world();
    let base = base_rows();
    println!("build\tmetric\tmailboxes\talternatives\tmedian_us\tp95_us\tallocs\tbytes_alloc");
    println!(
        "# sink=in-memory SharedWal (coalesced image copy); payload=512B; Lance I/O not included"
    );

    for (mailboxes, alternatives) in [(1usize, 1usize), (8, 1), (64, 1), (64, 4)] {
        let label = format!("flow_complete_round_{mailboxes}m_{alternatives}alt");
        if filter.as_ref().is_some_and(|f| !label.contains(f.as_str())) {
            continue;
        }
        let wal = SharedWal::default();
        let mut source = ResidentW0::new(base.clone(), V(0), wal.clone());
        let mut head = V(0);
        let mut after_cycle = 0u64;
        let mut position_base = 0u64;

        let mut construct = RowStats::new();
        let mut s1 = RowStats::new();
        let mut s2 = RowStats::new();
        let mut s3 = RowStats::new();
        let mut w0_adv = RowStats::new();
        let mut total = RowStats::new();
        let mut store_appends_per_round = Vec::new();

        for round in 0..(runs + 3) {
            let warm = round < 3;
            // Round-specific byte so W0 changes on every landing (a thought
            // that only restates W0 is freed by rebase and lands nothing).
            let bval = 128 + (round % 100) as u8;
            let mut guesses = Vec::with_capacity(alternatives);
            for alt in 0..alternatives {
                let byte = if alt == 0 {
                    bval
                } else {
                    bval.wrapping_add((alt as u8).wrapping_mul(37))
                };
                guesses.push(byte);
            }

            let rows_now = rt.block_on(source.rows(head)).unwrap();
            let w0_now = AlphaAllocation::over(&rows_now);
            let methods: Vec<MethodRef> = (0..alternatives)
                .map(|item| w.store.method_ref(CLASS, method_id(item, QS[0])).unwrap())
                .collect();
            let guess_pairs: Vec<(MethodRef, u8)> = methods
                .iter()
                .cloned()
                .zip(guesses.iter().copied())
                .collect();

            let (a_c, b_c) = seg_now();
            let tc = Instant::now();
            let fleet = VecFleet::of(mailboxes);
            let mut b = Board::new(
                wal.clone(),
                fleet,
                head,
                CycleId(after_cycle),
                position_base,
            );
            for id in 1..=mailboxes as u32 {
                let row_idx = id as usize - 1;
                let cycle = ThoughtCycle::new(&w.store, &w0_now, id, methods.clone()).unwrap();
                b = b.with(
                    cycle,
                    Mind {
                        row_idx,
                        key: row_guid(row_idx as u32),
                        guess: guess_pairs.clone(),
                        seen: Some(bval),
                    },
                );
            }
            let t_construct = tc.elapsed();
            let (a_c_end, b_c_end) = seg_now();

            let appends_before = wal.0.lock().unwrap().commits.len();
            let (a0, b0) = seg_now();
            let t_all = Instant::now();

            let (a_s1, b_s1) = seg_now();
            let ta = Instant::now();
            let r1 = rt.block_on(b.step()).expect("step 1 seals");
            let d1 = ta.elapsed();
            let (a_s1e, b_s1e) = seg_now();
            assert_eq!(r1.len(), mailboxes);
            assert!(r1.iter().all(|m| m.to == K::CognitiveWork));

            let (a_s2, b_s2) = seg_now();
            let tb = Instant::now();
            let r2 = rt.block_on(b.step()).expect("step 2 seals");
            let d2 = tb.elapsed();
            let (a_s2e, b_s2e) = seg_now();
            assert_eq!(r2.len(), mailboxes);
            assert!(r2.iter().all(|m| m.to == K::Evaluation));

            let (a_s3, b_s3) = seg_now();
            let tcs = Instant::now();
            let r3 = rt.block_on(b.step()).expect("step 3 lands");
            let d3 = tcs.elapsed();
            let (a_s3e, b_s3e) = seg_now();
            assert_eq!(r3.len(), mailboxes);
            assert!(r3.iter().all(|m| m.to == K::Commit));

            let (a_w0, b_w0) = seg_now();
            let tw = Instant::now();
            let next_head = b.head();
            let landed = b.take_landed().expect("landing emitted on fresh commit");
            source.landed(landed);
            let rows_next = rt.block_on(source.rows(next_head)).unwrap();
            let w0_next = AlphaAllocation::over(&rows_next);
            let d_w0 = tw.elapsed();
            let (a_w0e, b_w0e) = seg_now();

            let total_d = t_all.elapsed();
            let (a_end, b_end) = seg_now();
            let next_pos = b.next_position();
            drop(w0_next);
            drop(rows_next);
            drop(b);
            drop(w0_now);
            drop(rows_now);

            if !warm {
                construct.record(
                    t_construct,
                    a_c_end.wrapping_sub(a_c),
                    b_c_end.wrapping_sub(b_c),
                );
                s1.record(d1, a_s1e.wrapping_sub(a_s1), b_s1e.wrapping_sub(b_s1));
                s2.record(d2, a_s2e.wrapping_sub(a_s2), b_s2e.wrapping_sub(b_s2));
                s3.record(d3, a_s3e.wrapping_sub(a_s3), b_s3e.wrapping_sub(b_s3));
                w0_adv.record(d_w0, a_w0e.wrapping_sub(a_w0), b_w0e.wrapping_sub(b_w0));
                total.record(total_d, a_end.wrapping_sub(a0), b_end.wrapping_sub(b0));
                store_appends_per_round
                    .push((wal.0.lock().unwrap().commits.len() - appends_before) as u64);
            }
            head = next_head;
            position_base = next_pos;
            after_cycle += 16;
        }

        // Verify store-log reload reconstructs the final W0 byte-identically.
        let mut fresh = ResidentW0::new(base.clone(), V(0), wal.clone());
        let from_log = rt.block_on(fresh.rows(head)).unwrap();
        let in_mem = rt.block_on(source.rows(head)).unwrap();
        for (i, row) in in_mem.iter().enumerate() {
            assert_eq!(
                row_bytes(row),
                row_bytes(&from_log[i]),
                "log reload row {i}"
            );
        }
        assert_eq!(
            head.0,
            (runs + 3) as u64,
            "each round including warmups published one new version"
        );

        construct.report("board_construct", mailboxes, alternatives);
        s1.report("step1_planning_to_cw", mailboxes, alternatives);
        s2.report("step2_cw_to_evaluation", mailboxes, alternatives);
        s3.report("step3_land_seal_apply_trigger", mailboxes, alternatives);
        w0_adv.report("w0_advance_resident_rows_index", mailboxes, alternatives);
        total.report("complete_flow_round_total", mailboxes, alternatives);
        let mut app = store_appends_per_round;
        println!(
            "release\tstore_appends_per_round_median\t{mailboxes}\t{alternatives}\t{}\t-\t-\t-",
            median_u64(&mut app)
        );
    }
}
