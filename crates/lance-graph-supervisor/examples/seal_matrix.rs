//! KIMI-HELIX-WRITER-01-B — reproducible write-path benchmark matrix.
//!
//! Compiles unchanged against public APIs present at baseline `fc82700d` and on
//! the candidate branch. All durations are reported in microseconds (measured in
//! ns internally). Cold recovery and delayed-persistence rows are labelled
//! `reported_not_gate`; hot preparation rows are labelled `hot_prep`.
//!
//! Run:
//! `cargo run -p lance-graph-supervisor --features cycle-driver --example seal_matrix -- [--workload NAME] [--runs N]`

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleFrame, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot,
    SweepSlot, WalSink, WriteFailed,
};
use lance_graph_supervisor::cycle_driver::{
    apply_sealed_transitions, collect_casts, recover_fleet, seal_cycle, MailboxFleet, SealRecovery,
    SealedCycle,
};
use lance_graph_supervisor::cycle_writer::{cycle_writer, SubmitError};

// ── Counting allocator ────────────────────────────────────────────────────────
struct CountingHeap;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingHeap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        let now = LIVE.fetch_add(l.size() as u64, Ordering::Relaxed) + l.size() as u64;
        PEAK.fetch_max(now, Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        let now = LIVE.fetch_add(l.size() as u64, Ordering::Relaxed) + l.size() as u64;
        PEAK.fetch_max(now, Ordering::Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        REALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        let (old, new) = (l.size() as i64, new_size as i64);
        if new >= old {
            LIVE.fetch_add((new - old) as u64, Ordering::Relaxed);
        } else {
            LIVE.fetch_sub((old - new) as u64, Ordering::Relaxed);
        }
        PEAK.fetch_max(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
        System.realloc(p, l, new_size)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as u64, Ordering::Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static HEAP: CountingHeap = CountingHeap;

fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<u64>().ok())
            })
        })
        .unwrap_or(0)
        * 1024
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn med_u64(v: &[u64]) -> u64 {
    if v.is_empty() {
        return 0;
    }
    let mut w = v.to_vec();
    w.sort_unstable();
    w[w.len() / 2]
}

fn med_opt(v: &Option<Vec<u64>>) -> String {
    match v {
        Some(v) => med_u64(v).to_string(),
        None => "na".to_string(),
    }
}

fn dur_ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

struct Sampled {
    times: Vec<u64>,
    allocs: Option<Vec<u64>>,
    reallocs: Option<Vec<u64>>,
    bytes: Option<Vec<u64>>,
    peaks: Option<Vec<u64>>,
    check: u64,
}

impl Sampled {
    /// Timings plus allocation counts measured; the remaining counters were
    /// not sampled and print as `na` (never as measured zero).
    fn simple(times: Vec<u64>, allocs: Vec<u64>) -> Self {
        Self {
            times,
            allocs: Some(allocs),
            reallocs: None,
            bytes: None,
            peaks: None,
            check: 0,
        }
    }

    /// Only wall time measured (allocation counters print `na`).
    fn times_only(times: Vec<u64>) -> Self {
        Self {
            times,
            allocs: None,
            reallocs: None,
            bytes: None,
            peaks: None,
            check: 0,
        }
    }
}

fn measure<R, S, F>(runs: usize, warmup: usize, mut setup: S, mut body: F) -> Sampled
where
    S: FnMut() -> R,
    F: FnMut(&mut R) -> u64,
{
    for _ in 0..warmup {
        let mut s = setup();
        black_box(body(&mut s));
        drop(s);
    }
    let mut s = Sampled {
        times: Vec::with_capacity(runs),
        allocs: Some(Vec::with_capacity(runs)),
        reallocs: Some(Vec::with_capacity(runs)),
        bytes: Some(Vec::with_capacity(runs)),
        peaks: Some(Vec::with_capacity(runs)),
        check: 0,
    };
    for _ in 0..runs {
        let mut input = setup();
        black_box(&input);
        let base_live = LIVE.load(Ordering::Relaxed);
        let a0 = ALLOCS.load(Ordering::Relaxed);
        let r0 = REALLOCS.load(Ordering::Relaxed);
        let b0 = BYTES.load(Ordering::Relaxed);
        PEAK.store(base_live, Ordering::Relaxed);
        let t0 = Instant::now();
        let check = body(&mut input);
        s.times.push(dur_ns(t0.elapsed()));
        if let Some(v) = &mut s.allocs {
            v.push(ALLOCS.load(Ordering::Relaxed) - a0);
        }
        if let Some(v) = &mut s.reallocs {
            v.push(REALLOCS.load(Ordering::Relaxed) - r0);
        }
        if let Some(v) = &mut s.bytes {
            v.push(BYTES.load(Ordering::Relaxed) - b0);
        }
        if let Some(v) = &mut s.peaks {
            v.push(PEAK.load(Ordering::Relaxed).saturating_sub(base_live));
        }
        s.check = check;
        drop(input);
    }
    s
}

fn report(cls: &str, name: &str, len: usize, s: &Sampled, rss_delta: i64, extra: &str) {
    let mut t: Vec<f64> = s.times.iter().map(|&n| n as f64 / 1000.0).collect();
    t.sort_by(f64::total_cmp);
    let build = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "{build}\t{cls}\t{name}\t{len}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{rss_delta}\t{extra}",
        quantile(&t, 0.50),
        quantile(&t, 0.95),
        quantile(&t, 0.99),
        med_opt(&s.allocs),
        med_opt(&s.reallocs),
        med_opt(&s.bytes),
        med_opt(&s.peaks),
    );
}

// ── In-memory WalSink contract model ─────────────────────────────────────────
type RetainedRows = Vec<(CycleId, u64, Vec<LandedSlot>, Vec<(u64, Vec<u8>)>)>;

struct WalState {
    head: u64,
    physical_appends: usize,
    frame_rows: Vec<(CycleId, u64, DatasetVersion, u64)>,
    retained: RetainedRows,
    retain: bool,
    fail_next: Option<CommitError>,
    lose_ack_next: bool,
    last_scan_after: Option<Option<CycleId>>,
}

struct NullWal {
    st: Arc<Mutex<WalState>>,
    gate: Option<Arc<tokio::sync::Semaphore>>,
    entered: Arc<AtomicUsize>,
}

impl NullWal {
    fn new(head: u64) -> Self {
        Self {
            st: Arc::new(Mutex::new(WalState {
                head,
                physical_appends: 0,
                frame_rows: Vec::new(),
                retained: Vec::new(),
                retain: false,
                fail_next: None,
                lose_ack_next: false,
                last_scan_after: None,
            })),
            gate: None,
            entered: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn retaining(head: u64) -> Self {
        let w = Self::new(head);
        w.st.lock().unwrap().retain = true;
        w
    }
}

impl WalSink for NullWal {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            gate.acquire().await.expect("gate open").forget();
        }
        let mut st = self.st.lock().unwrap();
        if let Some((_, h, _, _)) = st.frame_rows.iter().find(|r| r.0 == batch.frame.cycle) {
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
                })
            };
        }
        if let Some(e) = st.fail_next.take() {
            return Err(e);
        }
        if batch.frame.base_version.0 != st.head {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(st.head),
            });
        }
        let mut c = 0u64;
        for s in &batch.landings {
            c = c.wrapping_add(u64::from(s.payload.first().copied().unwrap_or(0)));
        }
        black_box(c);
        let cycle = batch.frame.cycle;
        let hash = batch.batch_hash;
        let base = batch.frame.base_version;
        st.head += 1;
        let version = st.head;
        st.physical_appends += 1;
        let append_seq = st.physical_appends as u64;
        st.frame_rows.push((cycle, hash, base, append_seq));
        if st.retain || st.lose_ack_next {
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
            let image: Vec<(u64, Vec<u8>)> = batch.image().map(|(r, p)| (r, p.to_vec())).collect();
            st.retained.push((cycle, hash, meta, image));
        }
        if st.lose_ack_next {
            st.lose_ack_next = false;
            return Err(CommitError::Ambiguous {
                cycle,
                batch_hash: hash,
                cause: "injected lost acknowledgement after publish".into(),
            });
        }
        Ok(CommitOutcome::Committed {
            version: DatasetVersion(version),
            cycle,
            batch_hash: hash,
        })
    }

    async fn scan_sealed(
        &self,
        after_cycle: Option<CycleId>,
    ) -> Result<Vec<LandedSlot>, WriteFailed> {
        let mut st = self.st.lock().unwrap();
        st.last_scan_after = Some(after_cycle);
        Ok(st
            .retained
            .iter()
            .filter(|r| after_cycle.is_none_or(|c| r.0 > c))
            .flat_map(|r| r.2.iter().cloned())
            .collect())
    }

    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        let st = self.st.lock().unwrap();
        Ok(st
            .frame_rows
            .iter()
            .map(|r| FrameMeta {
                cycle: r.0,
                base_version: r.2,
                batch_hash: r.1,
            })
            .collect())
    }
}

fn slot(
    cycle: u64,
    sp: u64,
    owner: u32,
    row: u64,
    mv: Option<(KanbanColumn, KanbanColumn)>,
    len: usize,
) -> SweepSlot {
    SweepSlot {
        cycle: CycleId(cycle),
        stream_position: sp,
        owner,
        row,
        paired_move: mv.map(|(from, to)| KanbanMove {
            mailbox: owner,
            from,
            to,
            witness_chain_position: 0,
            exec: ExecTarget::Native,
        }),
        payload: vec![(sp % 251) as u8; len],
    }
}

fn make_casts(
    cycle: u64,
    n: usize,
    rows: usize,
    payload_len: usize,
    scrambled: bool,
) -> Vec<SweepSlot> {
    (0..n)
        .map(|i| {
            let row = (i * 40_503) % rows.max(1);
            let sp = if scrambled {
                ((i as u64).wrapping_mul(2_654_435_761) & 0x000f_ffff) * 1_000_003
            } else {
                i as u64
            };
            slot(
                cycle,
                sp,
                (row % 65_536) as u32,
                row as u64,
                None,
                payload_len,
            )
        })
        .collect()
}

fn sink_check(
    s: &NullWal,
    res: &Result<SealedCycle, Box<lance_graph_supervisor::cycle_driver::SealFailure>>,
) -> u64 {
    match res {
        Ok(sealed) => {
            let v = match sealed.outcome {
                CommitOutcome::NoChange { head } => head.0 + 7,
                CommitOutcome::Committed {
                    version,
                    batch_hash,
                    ..
                } => version.0 ^ batch_hash,
                CommitOutcome::Reconciled {
                    current_head,
                    batch_hash,
                    ..
                } => current_head.0 ^ batch_hash,
            };
            v.wrapping_add(sealed.transitions.len() as u64)
                .wrapping_add(sealed.next_position_base)
        }
        Err(_) => {
            let st = s.st.lock().unwrap();
            st.physical_appends as u64 + 999_999
        }
    }
}

#[derive(Clone)]
struct FakeOwner {
    id: u32,
    phase: KanbanColumn,
    cycle: u32,
}

impl FakeOwner {
    fn at(id: u32, phase: KanbanColumn) -> Self {
        Self {
            id,
            phase,
            cycle: 0,
        }
    }
}

impl MailboxSoaView for FakeOwner {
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

impl MailboxSoaOwner for FakeOwner {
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

struct VecFleet(Vec<FakeOwner>);

impl MailboxFleet for VecFleet {
    type Owner = FakeOwner;

    fn owner(&self, id: u32) -> Option<&FakeOwner> {
        self.0.get(id as usize).filter(|o| o.id == id)
    }

    fn owner_mut(&mut self, id: u32) -> Option<&mut FakeOwner> {
        self.0.get_mut(id as usize).filter(|o| o.id == id)
    }
}

fn phase_at(step: usize) -> KanbanColumn {
    match step % 4 {
        0 => KanbanColumn::Planning,
        1 => KanbanColumn::CognitiveWork,
        2 => KanbanColumn::Evaluation,
        _ => KanbanColumn::Plan,
    }
}

struct ShouldRun {
    filter: Option<String>,
    runs: usize,
}

impl ShouldRun {
    fn yes(&self, name: &str) -> bool {
        self.filter
            .as_ref()
            .is_none_or(|f| name.contains(f.as_str()))
    }
}

fn bench_seals(cfg: &ShouldRun, rt: &tokio::runtime::Runtime) {
    for len in [32usize, 512] {
        let cases = [
            ("seal_empty", 0usize, 1usize, false),
            ("seal_1_row", 1, 1, false),
            ("seal_64_rows", 64, 64, false),
            ("seal_256_rows", 256, 256, false),
            ("seal_4096_rows", 4_096, 4_096, false),
            ("seal_65536_rows", 65_536, 65_536, false),
            ("seal_65536_over_4096", 65_536, 4_096, true),
            ("seal_65536_repeat_one_row", 65_536, 1, false),
            ("seal_65536_scrambled", 65_536, 65_536, true),
        ];
        for (name, n, rows, scr) in cases {
            if !cfg.yes(name) {
                continue;
            }
            let runs = if n >= 65_536 {
                cfg.runs.min(15)
            } else {
                cfg.runs
            };
            let rss0 = rss_bytes() as i64;
            let s = measure(
                runs,
                3,
                || (NullWal::new(0), Some(make_casts(1, n, rows, len, scr))),
                |pair| {
                    let (w, slot_opt) = pair;
                    let casts = slot_opt.take().unwrap();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let res = rt.block_on(seal_cycle(w, frame, casts));
                    let chk = sink_check(w, &res);
                    assert!(res.is_ok(), "{name} must succeed: {res:?}");
                    chk
                },
            );
            let extra = format!(
                "setup_untimed_payload_bytes={};seal_only_NullWal_reads_first_byte",
                n * len
            );
            report("hot_prep", name, len, &s, rss_bytes() as i64 - rss0, &extra);
        }

        if cfg.yes("seal_65536_same_payload_as_base") {
            let s = measure(
                cfg.runs,
                3,
                || {
                    let base = vec![77u8; len];
                    let casts: Vec<SweepSlot> = (0..65_536u64)
                        .map(|i| SweepSlot {
                            cycle: CycleId(1),
                            stream_position: i,
                            owner: i as u32,
                            row: i,
                            paired_move: None,
                            payload: base.clone(),
                        })
                        .collect();
                    (NullWal::new(0), Some(casts))
                },
                |pair| {
                    let casts = pair.1.take().unwrap();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let res = rt.block_on(seal_cycle(&mut pair.0, frame, casts));
                    sink_check(&pair.0, &res)
                },
            );
            report(
                "hot_prep",
                "seal_65536_same_payload_as_base",
                len,
                &s,
                0,
                "writer_gate_tests_non_empty_presence_only_setup_untimed",
            );
        }

        if cfg.yes("seal_65536_intent_only") {
            let s = measure(
                cfg.runs.min(15),
                2,
                || {
                    let casts: Vec<SweepSlot> = (0..65_536u64)
                        .map(|i| {
                            slot(
                                1,
                                i,
                                i as u32,
                                i,
                                Some((KanbanColumn::Planning, KanbanColumn::CognitiveWork)),
                                0,
                            )
                        })
                        .collect();
                    (NullWal::new(0), Some(casts))
                },
                |pair| {
                    let casts = pair.1.take().unwrap();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let res = rt.block_on(seal_cycle(&mut pair.0, frame, casts));
                    assert!(matches!(
                        res.as_ref().unwrap().outcome,
                        CommitOutcome::NoChange { .. }
                    ));
                    assert_eq!(pair.0.st.lock().unwrap().physical_appends, 0);
                    sink_check(&pair.0, &res)
                },
            );
            report(
                "hot_prep",
                "seal_65536_intent_only",
                0,
                &s,
                0,
                "transitions=65536,store_calls=0,setup_untimed",
            );
        }

        if cfg.yes("seal_65536_mixed_intent_artifact") {
            let s = measure(
                cfg.runs.min(15),
                2,
                || {
                    let casts: Vec<SweepSlot> = (0..65_536u64)
                        .map(|i| {
                            let l = if i % 2 == 0 { len } else { 0 };
                            slot(
                                1,
                                i,
                                i as u32,
                                i,
                                Some((KanbanColumn::Planning, KanbanColumn::CognitiveWork)),
                                l,
                            )
                        })
                        .collect();
                    (NullWal::new(0), Some(casts))
                },
                |pair| {
                    let casts = pair.1.take().unwrap();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let res = rt.block_on(seal_cycle(&mut pair.0, frame, casts));
                    assert!(res.is_ok());
                    sink_check(&pair.0, &res)
                },
            );
            report(
                "hot_prep",
                "seal_65536_mixed_intent_artifact",
                len,
                &s,
                0,
                "half_intent_half_artifact,setup_untimed",
            );
        }

        if cfg.yes("stage_retry_clone_65536") {
            let s_clone = measure(
                cfg.runs.min(15),
                2,
                || make_casts(1, 65_536, 65_536, len, false),
                |c| {
                    let cloned = c.clone();
                    let chk = cloned
                        .iter()
                        .map(|s| u64::from(s.payload.first().copied().unwrap_or(0)))
                        .fold(0u64, u64::wrapping_add);
                    black_box(&cloned);
                    chk
                },
            );
            report(
                "stage_reported",
                "stage_retry_clone_65536",
                len,
                &s_clone,
                0,
                "measured_Vec_SweepSlot_clone_alone",
            );
        }

        if cfg.yes("stage_freeze_65536_ordered") {
            let s_freeze = measure(
                cfg.runs.min(15),
                2,
                || make_casts(1, 65_536, 65_536, len, false),
                |c| {
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let b = DetachedCycleBatch::freeze(frame, std::mem::take(c));
                    b.batch_hash
                },
            );
            report(
                "stage_reported",
                "stage_freeze_65536_ordered",
                len,
                &s_freeze,
                0,
                "freeze_alone_ordered_input",
            );
        }

        if cfg.yes("stage_image_read_65536") {
            let s_image = measure(
                cfg.runs.min(15),
                2,
                || {
                    DetachedCycleBatch::freeze(
                        CycleFrame::new(CycleId(1), DatasetVersion(0)),
                        make_casts(1, 65_536, 65_536, len, false),
                    )
                },
                |b| {
                    let mut col = Vec::with_capacity(65_536 * len);
                    for (r, p) in b.image() {
                        col.push(r as u8);
                        col.extend_from_slice(p);
                    }
                    let h = col
                        .iter()
                        .fold(0u64, |h, &x| h.wrapping_mul(131).wrapping_add(u64::from(x)));
                    black_box(col);
                    h
                },
            );
            report(
                "stage_reported",
                "stage_image_read_65536",
                len,
                &s_image,
                0,
                "image_iterator_plus_copy_into_flat_column_and_consumer_fold",
            );
        }

        if cfg.yes("flow_sequence_rows_clone_plus_seal_65536") {
            let s_flow = measure(
                cfg.runs.min(15),
                2,
                || {
                    (
                        NullWal::new(0),
                        Some(make_casts(1, 65_536, 65_536, len, false)),
                    )
                },
                |pair| {
                    let casts = pair.1.take().unwrap();
                    let rows: Vec<_> = casts
                        .iter()
                        .filter(|s| !s.payload.is_empty())
                        .map(|s| (s.row, s.payload.clone()))
                        .collect();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let res = rt.block_on(seal_cycle(&mut pair.0, frame, casts));
                    let rchk = rows
                        .iter()
                        .map(|(r, p)| r.wrapping_add(u64::from(p[0])))
                        .fold(0u64, u64::wrapping_add);
                    sink_check(&pair.0, &res) ^ rchk
                },
            );
            report(
                "hot_prep",
                "flow_sequence_rows_clone_plus_seal_65536",
                len,
                &s_flow,
                0,
                "Board_step_pre_seal_rows_clone_sequence_on_NullWal_after_collect",
            );
        }

        for n in [1usize, 64, 4_096, 65_536] {
            let name = format!("collect_{n}_payload_{len}");
            if !cfg.yes(&name) {
                continue;
            }
            let s = measure(
                cfg.runs,
                2,
                || {
                    let mut bw: BatchWriter<Vec<u8>> = BatchWriter::new();
                    for i in 0..n {
                        bw.cast(i as u32, vec![], vec![(i % 251) as u8; len]);
                    }
                    bw
                },
                |bw| {
                    let out = collect_casts(bw, CycleId(1), 0, u64::from);
                    let h = out
                        .slots
                        .iter()
                        .map(|s| s.row ^ u64::from(s.payload[0]))
                        .fold(0u64, u64::wrapping_add);
                    black_box(out.held.len());
                    h
                },
            );
            report(
                "hot_prep",
                &name,
                len,
                &s,
                0,
                "BatchWriter_cast_setup_untimed",
            );
        }
    }
}

fn bench_apply_and_recovery(cfg: &ShouldRun, rt: &tokio::runtime::Runtime) {
    for k in [1usize, 64, 4_096] {
        let name = format!("apply_sparse_{k}_on_65536_fleet");
        if !cfg.yes(&name) {
            continue;
        }
        let s = measure(
            cfg.runs,
            1,
            || {
                let fleet: Vec<FakeOwner> = (0..65_536u32)
                    .map(|id| FakeOwner::at(id, KanbanColumn::Planning))
                    .collect();
                let transitions = (0..k)
                    .map(|i| {
                        let owner = ((i * 16) % 65_536) as u32;
                        lance_graph_supervisor::cycle_driver::SealedTransition {
                            stream_position: (i as u64) * 7,
                            owner,
                            mv: KanbanMove {
                                mailbox: owner,
                                from: KanbanColumn::Planning,
                                to: KanbanColumn::CognitiveWork,
                                witness_chain_position: 1,
                                exec: ExecTarget::Native,
                            },
                        }
                    })
                    .collect();
                (
                    VecFleet(fleet),
                    SealedCycle {
                        outcome: CommitOutcome::Committed {
                            version: DatasetVersion(1),
                            cycle: CycleId(1),
                            batch_hash: 1,
                        },
                        publication_version: Some(DatasetVersion(1)),
                        observed_head: Some(DatasetVersion(1)),
                        transitions,
                        next_position_base: 100,
                    },
                )
            },
            |s| {
                let mut wm = Default::default();
                let out = apply_sealed_transitions(&mut s.0, &s.1, &mut wm);
                let ap = out.unwrap();
                ap.applied.len() as u64
            },
        );
        report(
            "hot_prep",
            &name,
            0,
            &s,
            0,
            "setup_fleet_untimed,fresh_watermark_map_per_sample",
        );
    }

    if cfg.yes("recovery_full_16x256") || cfg.yes("recovery_bounded_last4_of_16x256") {
        let mut w = NullWal::retaining(0);
        let mut base = 0u64;
        for c in 1..=16u64 {
            let mut casts = Vec::new();
            for id in 0..256u32 {
                let from = phase_at((c - 1) as usize);
                let to = phase_at(c as usize);
                let sp = (c - 1) * 256 + u64::from(id);
                casts.push(slot(c, sp, id, u64::from(id), Some((from, to)), 512));
            }
            let frame = CycleFrame::new(CycleId(c), DatasetVersion(base));
            let out = rt
                .block_on(lance_graph_planner::persist_sink::persist_cycle(
                    &mut w, frame, casts,
                ))
                .unwrap();
            match out {
                CommitOutcome::Committed { version, .. } => base = version.0,
                _ => panic!("expected commit"),
            }
        }
        let ids: Vec<u32> = (0..256).collect();
        for (name, after, start_phase, start_wm) in [
            ("recovery_full_16x256", None, KanbanColumn::Planning, None),
            (
                "recovery_bounded_last4_of_16x256",
                Some(CycleId(12)),
                phase_at(12),
                Some(11 * 256 + 255),
            ),
        ] {
            if !cfg.yes(name) {
                continue;
            }
            let mut runs_ts = Vec::new();
            let mut runs_al = Vec::new();
            for _ in 0..cfg.runs.min(15) {
                let mut fleet = VecFleet(
                    ids.iter()
                        .map(|&id| FakeOwner::at(id, start_phase))
                        .collect(),
                );
                let seed_pairs: Vec<(u32, Option<u64>)> = start_wm.map_or_else(Vec::new, |wm0| {
                    ids.iter().map(|&id| (id, Some(wm0))).collect()
                });
                let mut wm = seed_pairs.into_iter().collect();
                let a0 = ALLOCS.load(Ordering::Relaxed);
                let b0 = BYTES.load(Ordering::Relaxed);
                let t0 = Instant::now();
                let rec = rt
                    .block_on(recover_fleet(&w, &mut fleet, &ids, &mut wm, after))
                    .unwrap();
                runs_ts.push(dur_ns(t0.elapsed()));
                runs_al.push((
                    ALLOCS.load(Ordering::Relaxed) - a0,
                    BYTES.load(Ordering::Relaxed) - b0,
                ));
                let expect_moves = if after.is_none() { 16 } else { 4 };
                assert_eq!(
                    rec.total_applied,
                    256 * expect_moves,
                    "recovery applies tail"
                );
                if after.is_some() {
                    assert_eq!(
                        w.st.lock().unwrap().last_scan_after,
                        Some(Some(CycleId(12))),
                        "scan bound pushed into WalSink"
                    );
                }
                let rec2 = rt
                    .block_on(recover_fleet(&w, &mut fleet, &ids, &mut wm, after))
                    .unwrap();
                assert_eq!(rec2.total_applied, 0, "watermark idempotence");
            }
            let al: Vec<u64> = runs_al.iter().map(|x| x.0).collect();
            let mut sampled = Sampled::simple(runs_ts, al);
            sampled.bytes = Some(runs_al.iter().map(|x| x.1).collect());
            report(
                "cold_recovery_reported_not_gate",
                name,
                0,
                &sampled,
                0,
                "includes_2nd_idempotent_control_untimed_after_t0=timed_once",
            );
        }
    }
}

fn bench_retry_and_overlap(cfg: &ShouldRun, rt: &tokio::runtime::Runtime) {
    for len in [32usize, 512] {
        if cfg.yes("retry_io") {
            let name = format!("retry_io_failed_call_payload_{len}");
            let name2 = format!("retry_io_resubmit_payload_{len}");
            if cfg.yes(&name) {
                let mut fail_t = Vec::new();
                let mut retry_t = Vec::new();
                let mut fail_al = Vec::new();
                let mut retry_al = Vec::new();
                for _ in 0..cfg.runs {
                    let mut w = NullWal::new(0);
                    w.st.lock().unwrap().fail_next = Some(CommitError::Io(WriteFailed(
                        "injected pre-publish failure".into(),
                    )));
                    let casts = make_casts(1, 4_096, 4_096, len, false);
                    let orig: Vec<(u64, u64, u64, Vec<u8>)> = casts
                        .iter()
                        .map(|s| {
                            (
                                s.stream_position,
                                u64::from(s.owner),
                                s.row,
                                s.payload.clone(),
                            )
                        })
                        .collect();
                    let a0 = ALLOCS.load(Ordering::Relaxed);
                    let t0 = Instant::now();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let r1 = rt.block_on(seal_cycle(&mut w, frame, casts));
                    fail_t.push(dur_ns(t0.elapsed()));
                    fail_al.push(ALLOCS.load(Ordering::Relaxed) - a0);
                    let f = r1.expect_err("first fails");
                    assert_eq!(f.recovery(), SealRecovery::Regenerate);
                    let got: Vec<(u64, u64, u64, &[u8])> = f
                        .casts
                        .iter()
                        .map(|s| {
                            (
                                s.stream_position,
                                u64::from(s.owner),
                                s.row,
                                s.payload.as_slice(),
                            )
                        })
                        .collect();
                    assert_eq!(got.len(), orig.len());
                    for (g, o) in got.iter().zip(&orig) {
                        assert_eq!(g.0, o.0);
                        assert_eq!(g.1, o.1);
                        assert_eq!(g.2, o.2);
                        assert_eq!(g.3, o.3.as_slice());
                    }

                    let a1 = ALLOCS.load(Ordering::Relaxed);
                    let t1 = Instant::now();
                    let r2 = rt.block_on(seal_cycle(&mut w, f.frame, f.casts));
                    retry_t.push(dur_ns(t1.elapsed()));
                    retry_al.push(ALLOCS.load(Ordering::Relaxed) - a1);
                    assert!(matches!(
                        r2.unwrap().outcome,
                        CommitOutcome::Committed {
                            version: DatasetVersion(1),
                            ..
                        }
                    ));
                    assert_eq!(w.st.lock().unwrap().physical_appends, 1);
                }
                let s1 = Sampled::simple(fail_t, fail_al);
                report(
                    "hot_prep",
                    &name,
                    len,
                    &s1,
                    0,
                    "casts_checked_byte_identical_to_submission",
                );
                let s2 = Sampled::simple(retry_t, retry_al);
                report("hot_prep", &name2, len, &s2, 0, "one_physical_append_total");
            }
        }

        if cfg.yes("retry_lost_ack") {
            let name = format!("retry_lost_ack_resubmit_reconciles_payload_{len}");
            if cfg.yes(&name) {
                let mut retry_t = Vec::new();
                let mut retry_al = Vec::new();
                for _ in 0..cfg.runs {
                    let mut w = NullWal::retaining(0);
                    w.st.lock().unwrap().lose_ack_next = true;
                    let casts: Vec<SweepSlot> = (0..256u64)
                        .map(|i| slot(1, i, i as u32, i, None, len))
                        .collect();
                    let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
                    let r1 = rt.block_on(seal_cycle(&mut w, frame, casts));
                    let f = r1.expect_err("lost ack surfaces as Ambiguous");
                    assert_eq!(f.recovery(), SealRecovery::ResubmitFrozen);
                    let mut live_resident = vec![0xCCu8; len];
                    live_resident.fill(0x99);

                    let a0 = ALLOCS.load(Ordering::Relaxed);
                    let t0 = Instant::now();
                    let r2 = rt
                        .block_on(seal_cycle(&mut w, f.frame, f.casts))
                        .expect("reconcile succeeds");
                    retry_t.push(dur_ns(t0.elapsed()));
                    retry_al.push(ALLOCS.load(Ordering::Relaxed) - a0);
                    assert!(matches!(
                        r2.outcome,
                        CommitOutcome::Reconciled {
                            current_head: DatasetVersion(1),
                            ..
                        }
                    ));
                    assert_eq!(r2.publication_version, None);
                    let st = w.st.lock().unwrap();
                    assert_eq!(st.physical_appends, 1, "no duplicate physical append");
                    let stored = &st.retained[0].3;
                    assert_eq!(stored.len(), 256);
                    assert_ne!(stored[0].1[0], 0x99, "store kept first capture");
                    drop(st);
                }
                let s = Sampled::simple(retry_t, retry_al);
                report(
                    "hot_prep",
                    &name,
                    len,
                    &s,
                    0,
                    "appends=1,publication_version=None,resident_changed_between_attempts",
                );
            }
        }
    }

    if cfg.yes("delayed_persistence_overlap")
        || cfg.yes("delayed_persistence_wait_durable_negative_control")
    {
        for control in [false, true] {
            let name = if control {
                "delayed_persistence_wait_durable_negative_control"
            } else {
                "delayed_persistence_overlap"
            };
            let mut fg_work_items = Vec::new();
            let mut submit_us: Vec<u64> = Vec::new();
            let mut full_rejections = 0u64;
            for _ in 0..5 {
                let gate = Arc::new(tokio::sync::Semaphore::new(0));
                let mut sink = NullWal::new(0);
                sink.gate = Some(gate.clone());
                let entered = sink.entered.clone();
                let (writer, handle) = cycle_writer(sink, DatasetVersion(0), 4);
                let (items, subs, rej) = rt.block_on(async move {
                    let task = tokio::spawn(writer.run());
                    let mut t1 = handle
                        .try_submit(CycleId(1), make_casts(1, 64, 64, 512, false))
                        .expect("submit c1");
                    while entered.load(Ordering::SeqCst) < 1 {
                        tokio::task::yield_now().await;
                    }
                    assert!(t1.try_sealed().is_none(), "commit held by gate");
                    let window = Duration::from_nanos(20_000_000); // 20,000 us
                    let mut work_items = 0u64;
                    let mut subs = Vec::new();
                    let mut rej = 0u64;
                    if control {
                        let t_c = Instant::now();
                        let res = tokio::time::timeout(window, t1.sealed()).await;
                        assert!(res.is_err(), "c1 still held for whole window");
                        subs.push(dur_ns(t_c.elapsed()));
                        work_items = 0;
                        gate.add_permits(16);
                    } else {
                        let deadline = Instant::now() + window;
                        while Instant::now() < deadline {
                            let mut resident = vec![0u8; 64];
                            resident.fill((work_items & 0xff) as u8);
                            let mut bw: BatchWriter<Vec<u8>> = BatchWriter::new();
                            bw.cast((work_items % 64) as u32, vec![], resident);
                            let _ = collect_casts(
                                &mut bw,
                                CycleId(100 + work_items),
                                work_items * 64,
                                u64::from,
                            );
                            work_items += 1;
                        }
                        let mut tickets = Vec::new();
                        for k in 0..8u64 {
                            let cyc_id = CycleId(2 + k);
                            let t0 = Instant::now();
                            match handle
                                .try_submit(cyc_id, make_casts(cyc_id.0, 64, 64, 512, false))
                            {
                                Ok(t) => {
                                    subs.push(dur_ns(t0.elapsed()));
                                    tickets.push(t);
                                }
                                Err(SubmitError::Full { casts, .. }) => {
                                    assert_eq!(casts.len(), 64, "Full returns casts untouched");
                                    rej += 1;
                                }
                                Err(e) => panic!("unexpected submit error {e:?}"),
                            }
                        }
                        assert!(
                            handle.durable().through.is_none(),
                            "no durable mark while held"
                        );
                        assert!(
                            tickets.iter_mut().all(|t| t.try_sealed().is_none()),
                            "no ticket resolves while gate held"
                        );
                        gate.add_permits(tickets.len() + 2);
                        for t in tickets {
                            t.sealed().await.expect("ticket seals");
                        }
                        t1.sealed().await.expect("t1 seals");
                    }
                    drop(handle);
                    let _ = task.await;
                    (work_items, subs, rej)
                });
                fg_work_items.push(items);
                submit_us.extend(subs);
                full_rejections += rej;
            }
            if !control && cfg.yes("delayed_persistence_overlap") {
                let s = Sampled::times_only(submit_us);
                report(
                    "overlap_reported_not_gate",
                    name,
                    512,
                    &s,
                    0,
                    &format!(
                        "median_fg_work_items_per_20000us={} (times=try_submit_us),full_backpressure_events={}",
                        med_u64(&fg_work_items),
                        full_rejections
                    ),
                );
                assert!(
                    med_u64(&fg_work_items) > 100,
                    "resident work progresses while held"
                );
            } else if control && cfg.yes("delayed_persistence_wait_durable_negative_control") {
                let items = *fg_work_items.iter().max().unwrap();
                assert_eq!(
                    items, 0,
                    "barrier arm completes zero items during held commit"
                );
                let s = Sampled::times_only(vec![20_000_000u64; 5]);
                report(
                    "overlap_negative_control",
                    name,
                    512,
                    &s,
                    0,
                    &format!(
                        "max_fg_work_items_after_first_in_20000us_window={items} (times shows observation window, not op time)"
                    ),
                );
            }
        }
    }

    if cfg.yes("concurrent_8x8192_parallel_produce") || cfg.yes("concurrent_8x8192_seal_merged") {
        let mut t_prod = Vec::new();
        let mut t_seal = Vec::new();
        let mut prod_hash = 0u64;
        for _ in 0..cfg.runs.min(15) {
            let t0 = Instant::now();
            let handles: Vec<_> = (0..8u64)
                .map(|tid| {
                    std::thread::spawn(move || {
                        let base = tid * 8_192;
                        let mut v: Vec<SweepSlot> = (0..8_192u64)
                            .map(|i| {
                                slot(
                                    1,
                                    base + i,
                                    ((base + i) % 65_536) as u32,
                                    base + i,
                                    None,
                                    512,
                                )
                            })
                            .collect();
                        if tid % 2 == 1 {
                            v.reverse();
                        }
                        v
                    })
                })
                .collect();
            let mut merged: Vec<SweepSlot> = handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect();
            t_prod.push(dur_ns(t0.elapsed()));
            let mut w = NullWal::new(0);
            let t1 = Instant::now();
            let frame = CycleFrame::new(CycleId(1), DatasetVersion(0));
            let r = rt.block_on(seal_cycle(&mut w, frame, std::mem::take(&mut merged)));
            t_seal.push(dur_ns(t1.elapsed()));
            assert!(r.is_ok());
            prod_hash = match r.unwrap().outcome {
                CommitOutcome::Committed { batch_hash, .. } => batch_hash,
                _ => panic!("expected commit"),
            };
        }
        let mut ref_w = NullWal::new(0);
        let canonical: Vec<SweepSlot> = (0..65_536u64)
            .map(|i| slot(1, i, (i % 65_536) as u32, i, None, 512))
            .collect();
        let rref = rt
            .block_on(seal_cycle(
                &mut ref_w,
                CycleFrame::new(CycleId(1), DatasetVersion(0)),
                canonical,
            ))
            .unwrap();
        match rref.outcome {
            CommitOutcome::Committed { batch_hash, .. } => {
                assert_eq!(prod_hash, batch_hash, "8 producers + seal = canonical hash")
            }
            _ => panic!("expected reference commit"),
        }
        if cfg.yes("concurrent_8x8192_parallel_produce") {
            report(
                "concurrent_reported_not_gate",
                "concurrent_8x8192_parallel_produce",
                512,
                &Sampled::times_only(t_prod),
                0,
                "8 OS threads; includes thread spawn+join; merge deferred to seal sort; allocs=na",
            );
        }
        if cfg.yes("concurrent_8x8192_seal_merged") {
            report(
                "concurrent_reported_not_gate",
                "concurrent_8x8192_seal_merged",
                512,
                &Sampled::times_only(t_seal),
                0,
                "scrambled vector arrival order sorted inside seal; allocs=na",
            );
        }
    }

    if cfg.yes("cross_cycle_batchwriter_staging") {
        let live0 = LIVE.load(Ordering::Relaxed);
        let mut bw: BatchWriter<Vec<u8>> = BatchWriter::new();
        let t0 = Instant::now();
        for c in 1..=50u64 {
            for i in 0..64u64 {
                bw.cast((i % 64) as u32, vec![], vec![1u8; 512]);
            }
            let out = collect_casts(&mut bw, CycleId(c), (c - 1) * 64, u64::from);
            assert_eq!(out.slots.len(), 64);
            drop(out);
        }
        let dt = dur_ns(t0.elapsed()) / 50;
        let board_records = bw.casts().len();
        let retained_live_delta = LIVE.load(Ordering::Relaxed).saturating_sub(live0);
        assert_eq!(
            board_records, 3_200,
            "intent board retains one record per cast"
        );
        let s = Sampled::times_only(vec![dt; 5]);
        report(
            "staging_finding",
            "cross_cycle_batchwriter_staging_50x64",
            512,
            &s,
            0,
            &format!(
                "board_records_retained={board_records},pending_payloads_drained={board_records},retained_heap_bytes_by_writer={retained_live_delta} (times mean collect_casts us per cycle, allocs=na)"
            ),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut filter = None;
    let mut runs = 15usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--workload" if i + 1 < args.len() => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--runs" if i + 1 < args.len() => {
                runs = args[i + 1].parse().unwrap();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    let cfg = ShouldRun { filter, runs };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_time()
        .build()
        .unwrap();
    println!(
        "build\tcls\tworkload\tpayload_b\tmedian_us\tp95_us\tp99_us\tallocs\treallocs\tbytes_alloc\tpeak_extra_bytes\trss_delta_bytes\textra"
    );
    bench_seals(&cfg, &rt);
    bench_apply_and_recovery(&cfg, &rt);
    bench_retry_and_overlap(&cfg, &rt);
}
