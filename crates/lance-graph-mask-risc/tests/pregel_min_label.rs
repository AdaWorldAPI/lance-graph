//! W1 witness (EXO-585): synchronous Pregel min-label connected components,
//! executed by mask-risc over dense PREDECESSOR bitmaps, with no `Gather` and
//! no `ScatterOrU32`.
//!
//! The shape is the one `.claude/plans/relstore-quack-petgraph-traversal-v1.md`
//! §5a names as the admitted no-gather hop (`F'[t] = any(pred(t) ∧ F)`),
//! generalised from `any` to `min`. For each target slot `t`, one superstep
//! computes
//!
//! ```text
//! m_t       = MaskedMinI32(pred(t) ∧ active, label)   // combiner = min
//! next[t]   = min(label[t], m_t)                      // vertex program
//! active'   = { t : next[t] != label[t] }             // vote to halt
//! ```
//!
//! Every read is co-addressed: `pred(t)` is a mask over source slots, `label`
//! and `active` are a lane and a plane over the same slots. The run halts when
//! no vertex is active. The host loop drives supersteps; a logical superstep is
//! not a seal.
//!
//! Scope: one focus (the slot domain fits a dense `|V|²`-bit predecessor
//! layout). A larger domain needs admission A2 and is not claimed here. The
//! bitmap form collapses parallel edges, so it is valid only for IDEMPOTENT
//! combiners (min, max, or). `duplicate_edges_collapse_under_a_bag_combiner`
//! pins that limit.
//!
//! The oracle is an independent scalar Pregel over the raw edge list
//! (duplicates included). Parity is checked per superstep, on labels AND the
//! active set, not only at the fixpoint: several faults below reach the same
//! fixpoint and are caught only by the per-step trace.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_graph_mask_risc::exec::{execute, Scratch};
use lance_graph_mask_risc::{
    words_for, LaneRef, MaskOp, Operand, Planes, Program, Terminal, Value,
};

// ── allocation counter (same pattern as tests/no_alloc.rs) ──────────────────

struct Counting;
static BYTES: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
}
// SAFETY: a pure pass-through to `System`; the counter is the only addition.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if MEASURING.try_with(Cell::get).unwrap_or(false) {
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: same layout, same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static A: Counting = Counting;

fn measure(f: impl FnOnce()) -> usize {
    let before = BYTES.load(Ordering::Relaxed);
    MEASURING.with(|m| m.set(true));
    f();
    MEASURING.with(|m| m.set(false));
    BYTES.load(Ordering::Relaxed) - before
}

// ── the graph ───────────────────────────────────────────────────────────────

const N: usize = 8;
const ACTIVE_PLANE: u16 = N as u16;

/// Vertex names and their global ids. The global id is the initial label, so
/// a component's answer is its smallest global id. The ids are chosen so that
/// `E` is locally minimal at superstep 1 (halts) and is reached by `A`'s label
/// later (reactivates).
const NAMES: [char; N] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
const GLOBAL_ID: [i32; N] = [11, 55, 44, 66, 22, 77, 33, 88];

/// Global → local: slot of each vertex. Deliberately not the name order and
/// not the id order, so a shifted or identity mapping is wrong.
const SLOT: [usize; N] = [2, 7, 4, 0, 6, 5, 3, 1]; // A..H → slot

/// Undirected edges by vertex index, with two parallel duplicates (A–B, D–E)
/// and one duplicate written in the reverse direction (C–B).
const EDGES: [(usize, usize); 9] = [
    (0, 1), // A–B
    (0, 1), // A–B again
    (1, 2), // B–C
    (2, 1), // C–B (reverse duplicate)
    (1, 3), // B–D
    (2, 4), // C–E
    (3, 4), // D–E
    (4, 3), // E–D (reverse duplicate)
    (5, 6), // F–G
]; // H isolated

/// Directed messages in slot space: each undirected edge both ways.
fn messages() -> Vec<(usize, usize)> {
    EDGES
        .iter()
        .flat_map(|&(a, b)| [(SLOT[a], SLOT[b]), (SLOT[b], SLOT[a])])
        .collect()
}

fn initial_labels() -> [i32; N] {
    let mut l = [0i32; N];
    for v in 0..N {
        l[SLOT[v]] = GLOBAL_ID[v];
    }
    l
}

/// `pred[t]` = the set of source slots with an edge into `t`, one plane each.
fn predecessor_planes(msgs: &[(usize, usize)]) -> Vec<Vec<u64>> {
    let mut p = vec![vec![0u64; words_for(N)]; N];
    for &(s, t) in msgs {
        p[t][s / 64] |= 1 << (s % 64);
    }
    p
}

// ── the version witness (test-local; no production type exists for it) ────

/// A prepared predecessor layout pinned to the edge-relation version it was
/// built from. A run refuses a layout whose version differs from the one the
/// caller bound.
struct Prepared {
    version: u64,
    pred: Vec<Vec<u64>>,
}

#[derive(Debug, PartialEq, Eq)]
enum RunError {
    StaleLayout { bound: u64, layout: u64 },
}

// ── the mask-risc engine ────────────────────────────────────────────────────

/// Faults injected to show that each falsifier can fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    /// Write `next[t]` into the label lane before the next target reads it.
    InPlace,
    /// Read `pred(t+1)` for target `t`.
    ShiftDest,
    /// Max instead of min as the combiner.
    MaxCombiner,
    /// A vertex that once halted is never recomputed.
    FreezeHalted,
    /// Stop as soon as any vertex is inactive.
    HaltOnAnyInactive,
    /// Ignore the active plane: every vertex sends every superstep.
    IgnoreActive,
}

/// One program per target: `scratch0 = pred(t) ∧ active`, then the combiner.
fn programs(fault: Fault) -> Vec<Program> {
    (0..N)
        .map(|t| {
            let src = if fault == Fault::ShiftDest {
                (t + 1) % N
            } else {
                t
            };
            let gate = if fault == Fault::IgnoreActive {
                Operand::Plane(src as u16)
            } else {
                Operand::Plane(ACTIVE_PLANE)
            };
            let mask = Operand::Scratch(0);
            let terminal = if fault == Fault::MaxCombiner {
                Terminal::MaskedMaxI32 { mask, lane: 0 }
            } else {
                Terminal::MaskedMinI32 { mask, lane: 0 }
            };
            Program::new(
                vec![MaskOp::And {
                    a: Operand::Plane(src as u16),
                    b: gate,
                    dst: 0,
                }],
                terminal,
            )
        })
        .collect()
}

fn no_gather_no_scatter(p: &Program) -> bool {
    !p.ops.iter().any(|op| matches!(op, MaskOp::Gather { .. }))
        && !matches!(
            p.terminal,
            Terminal::ScatterOrU32 { .. } | Terminal::ScatterCountU32 { .. }
        )
}

type Step = ([i32; N], [bool; N]);

fn plane_bit(p: &[u64], r: usize) -> bool {
    p[r / 64] >> (r % 64) & 1 == 1
}

/// Run supersteps until halt. `trace` receives `(labels, active)` after each
/// superstep when given. Allocation-free when `trace` is `None` (the programs
/// and scratch are built by the caller).
fn run_engine(
    prepared: &Prepared,
    bound_version: u64,
    progs: &[Program],
    scratch: &mut Scratch<'_>,
    fault: Fault,
    labels: &mut [i32; N],
    mut trace: Option<&mut Vec<Step>>,
) -> Result<usize, RunError> {
    if prepared.version != bound_version {
        return Err(RunError::StaleLayout {
            bound: bound_version,
            layout: prepared.version,
        });
    }
    let mut active = [0u64; 1];
    for r in 0..N {
        active[0] |= 1 << r; // superstep 0: every vertex is active
    }
    let mut ever_halted = [false; N];
    let mut steps = 0;
    loop {
        let mut next = *labels;
        let mut next_active = [0u64; 1];
        for (t, prog) in progs.iter().enumerate() {
            if fault == Fault::FreezeHalted && ever_halted[t] {
                continue;
            }
            // The label lane is the CURRENT labels, except under `InPlace`,
            // where it is the buffer being written.
            let lane_src: &[i32; N] = if fault == Fault::InPlace {
                &next
            } else {
                labels
            };
            let masks: [&[u64]; N + 1] = [
                &prepared.pred[0],
                &prepared.pred[1],
                &prepared.pred[2],
                &prepared.pred[3],
                &prepared.pred[4],
                &prepared.pred[5],
                &prepared.pred[6],
                &prepared.pred[7],
                &active,
            ];
            let lanes = [LaneRef::I32(lane_src)];
            let planes = Planes {
                n_rows: N,
                masks: &masks,
                lanes: &lanes,
            };
            let m = match execute(prog, &planes, scratch, None).expect("program runs") {
                Value::OptI32(m) => m,
                other => panic!("unexpected value {other:?}"),
            };
            if let Some(m) = m {
                if m < next[t] {
                    next[t] = m;
                }
            }
        }
        for t in 0..N {
            if next[t] != labels[t] {
                next_active[0] |= 1 << t;
            } else {
                ever_halted[t] = true;
            }
        }
        *labels = next;
        active = next_active;
        steps += 1;
        if let Some(tr) = trace.as_deref_mut() {
            let mut a = [false; N];
            for (r, slot) in a.iter_mut().enumerate() {
                *slot = plane_bit(&active, r);
            }
            tr.push((*labels, a));
        }
        let any_active = active[0] != 0;
        let any_inactive = (0..N).any(|r| !plane_bit(&active, r));
        if !any_active || (fault == Fault::HaltOnAnyInactive && any_inactive) {
            return Ok(steps);
        }
    }
}

fn engine_trace(fault: Fault) -> Vec<Step> {
    let prepared = Prepared {
        version: 1,
        pred: predecessor_planes(&messages()),
    };
    let progs = programs(fault);
    let mut scratch = Scratch::for_program(&progs[0], N).unwrap();
    let mut labels = initial_labels();
    let mut trace = Vec::new();
    run_engine(
        &prepared,
        1,
        &progs,
        &mut scratch,
        fault,
        &mut labels,
        Some(&mut trace),
    )
    .unwrap();
    trace
}

// ── the independent oracle ──────────────────────────────────────────────────

/// Scalar Pregel over the raw directed message list (duplicates included):
/// an active source sends its label to every target; the target keeps the
/// minimum of its own label and the messages.
fn oracle_trace() -> Vec<Step> {
    let msgs = messages();
    let mut labels = initial_labels();
    let mut active = [true; N];
    let mut trace = Vec::new();
    loop {
        let mut inbox: [Option<i32>; N] = [None; N];
        for &(s, t) in &msgs {
            if active[s] {
                inbox[t] = Some(inbox[t].map_or(labels[s], |m| m.min(labels[s])));
            }
        }
        let mut next = labels;
        let mut next_active = [false; N];
        for t in 0..N {
            if let Some(m) = inbox[t] {
                next[t] = next[t].min(m);
            }
            next_active[t] = next[t] != labels[t];
        }
        labels = next;
        active = next_active;
        trace.push((labels, active));
        if !active.iter().any(|&a| a) {
            return trace;
        }
    }
}

/// Components by union-find over the vertex names — a second, non-Pregel
/// oracle for the fixpoint only.
fn union_find_labels() -> [i32; N] {
    let mut parent: Vec<usize> = (0..N).collect();
    fn find(p: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while p[r] != r {
            r = p[r];
        }
        r
    }
    for &(a, b) in &EDGES {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        parent[ra] = rb;
    }
    let mut min_of_root = [i32::MAX; N];
    for (v, &id) in GLOBAL_ID.iter().enumerate() {
        let r = find(&mut parent, v);
        min_of_root[r] = min_of_root[r].min(id);
    }
    let mut out = [0i32; N];
    for v in 0..N {
        out[SLOT[v]] = min_of_root[find(&mut parent, v)];
    }
    out
}

fn slot_of(name: char) -> usize {
    SLOT[NAMES.iter().position(|&c| c == name).unwrap()]
}

// ── witnesses ───────────────────────────────────────────────────────────────

#[test]
fn every_program_is_free_of_gather_and_scatter() {
    for fault in [Fault::None, Fault::ShiftDest, Fault::MaxCombiner] {
        assert!(programs(fault).iter().all(no_gather_no_scatter));
    }
    // can-it-fire: the check rejects a gather program.
    let g = Program::new(
        vec![MaskOp::Gather {
            lane: 0,
            foreign: 0,
            under: None,
            dst: 0,
        }],
        Terminal::Count {
            mask: Operand::Scratch(0),
        },
    );
    assert!(!no_gather_no_scatter(&g));
}

#[test]
fn per_superstep_parity_with_the_scalar_oracle() {
    let engine = engine_trace(Fault::None);
    let oracle = oracle_trace();
    assert_eq!(engine, oracle, "per-superstep labels and active sets");
    // Non-trivial run: several supersteps, not a one-step fixpoint.
    assert_eq!(engine.len(), 4);
    // Fixpoint equals union-find components.
    assert_eq!(engine.last().unwrap().0, union_find_labels());
    // The expected answer, by name.
    let fix = engine.last().unwrap().0;
    for c in ['A', 'B', 'C', 'D', 'E'] {
        assert_eq!(fix[slot_of(c)], 11);
    }
    assert_eq!(fix[slot_of('F')], 33);
    assert_eq!(fix[slot_of('G')], 33);
    assert_eq!(fix[slot_of('H')], 88);
}

#[test]
fn a_halted_vertex_is_reactivated_by_a_later_message() {
    let trace = oracle_trace();
    let e = slot_of('E');
    let pattern: Vec<bool> = trace.iter().map(|s| s.1[e]).collect();
    // E is locally minimal (22) at superstep 1, idle at 2, and reached by A's
    // label (11) at 3.
    assert_eq!(pattern, [false, false, true, false]);
    // can-it-fire: freezing halted vertices breaks parity and the fixpoint.
    let frozen = engine_trace(Fault::FreezeHalted);
    assert_ne!(frozen, trace);
    assert_ne!(frozen.last().unwrap().0, union_find_labels());
}

#[test]
fn inactive_vertices_do_not_terminate_the_computation() {
    let trace = oracle_trace();
    // After superstep 1 some vertices are inactive and some are not; the run
    // continues. Non-vacuous: both kinds exist at that step.
    assert!(trace[0].1.iter().any(|&a| a) && trace[0].1.iter().any(|&a| !a));
    // can-it-fire: stopping at the first inactive vertex is wrong.
    let early = engine_trace(Fault::HaltOnAnyInactive);
    assert_eq!(early.len(), 1);
    assert_ne!(early.last().unwrap().0, union_find_labels());
}

#[test]
fn next_step_isolation_is_load_bearing() {
    // Writing in place reaches the same fixpoint here (min is monotone), so
    // only per-step parity can catch it.
    let in_place = engine_trace(Fault::InPlace);
    let oracle = oracle_trace();
    assert_eq!(in_place.last().unwrap().0, union_find_labels());
    assert_ne!(in_place, oracle);
}

#[test]
fn destination_mapping_is_load_bearing() {
    assert_ne!(engine_trace(Fault::ShiftDest), oracle_trace());
}

#[test]
fn the_combiner_is_load_bearing() {
    assert_ne!(engine_trace(Fault::MaxCombiner), oracle_trace());
}

#[test]
fn the_active_gate_is_a_cost_guard_not_a_semantic_one_for_min() {
    // Sending from halted vertices as well as active ones.
    let ignore = engine_trace(Fault::IgnoreActive);
    let oracle = oracle_trace();
    assert_eq!(ignore.last().unwrap().0, union_find_labels());
    // For min-label propagation, a halted sender's label was already sent and
    // cannot lower anything it has not lowered before, so the trace is equal:
    // the gate is a cost guard, not a semantic one, for this combiner.
    assert_eq!(ignore, oracle);
}

#[test]
fn duplicate_edges_collapse_under_a_bag_combiner() {
    // The bitmap is a set: a parallel edge is one bit. Counting messages
    // (a non-idempotent combiner) therefore disagrees with the raw edge list
    // at the duplicate's target. This pins why only idempotent combiners are
    // claimed for this layout.
    let msgs = messages();
    let pred = predecessor_planes(&msgs);
    let b = slot_of('B');
    let oracle_count = msgs.iter().filter(|&&(_, t)| t == b).count();
    let prog = Program::new(
        vec![MaskOp::And {
            a: Operand::Plane(0),
            b: Operand::Plane(0),
            dst: 0,
        }],
        Terminal::Count {
            mask: Operand::Scratch(0),
        },
    );
    let masks: [&[u64]; 1] = [&pred[b]];
    let planes = Planes {
        n_rows: N,
        masks: &masks,
        lanes: &[],
    };
    let mut scratch = Scratch::for_program(&prog, N).unwrap();
    let got = match execute(&prog, &planes, &mut scratch, None).unwrap() {
        Value::Count(c) => c,
        other => panic!("unexpected value {other:?}"),
    };
    // B receives from A twice, C twice, D once: 5 messages, 3 distinct sources.
    assert_eq!(oracle_count, 5);
    assert_eq!(got, 3);
    // Min is idempotent, so the same duplicates leave per-step parity intact
    // (pinned by `per_superstep_parity_with_the_scalar_oracle`).
}

#[test]
fn a_stale_layout_version_is_refused() {
    let prepared = Prepared {
        version: 2,
        pred: predecessor_planes(&messages()),
    };
    let progs = programs(Fault::None);
    let mut scratch = Scratch::for_program(&progs[0], N).unwrap();
    let mut labels = initial_labels();
    let r = run_engine(
        &prepared,
        1,
        &progs,
        &mut scratch,
        Fault::None,
        &mut labels,
        None,
    );
    assert_eq!(
        r,
        Err(RunError::StaleLayout {
            bound: 1,
            layout: 2
        })
    );
    assert_eq!(labels, initial_labels(), "nothing written on refusal");
    // can-stay-silent: the matching version runs.
    let ok = run_engine(
        &prepared,
        2,
        &progs,
        &mut scratch,
        Fault::None,
        &mut labels,
        None,
    );
    assert_eq!(ok, Ok(4));
}

/// Steady-state cost: no allocation per run once programs and scratch exist,
/// and the per-(superstep × target) time. Reported, not gated; run with
/// `--ignored --nocapture` in release.
#[test]
fn a_run_allocates_nothing() {
    let prepared = Prepared {
        version: 1,
        pred: predecessor_planes(&messages()),
    };
    let progs = programs(Fault::None);
    let mut scratch = Scratch::for_program(&progs[0], N).unwrap();
    let bytes = measure(|| {
        for _ in 0..100 {
            let mut labels = initial_labels();
            run_engine(
                &prepared,
                1,
                &progs,
                &mut scratch,
                Fault::None,
                &mut labels,
                None,
            )
            .unwrap();
        }
    });
    assert_eq!(bytes, 0);
    // can-it-fire: the counter moves.
    assert!(measure(|| drop(std::hint::black_box(vec![0u8; 64]))) >= 64);
}

#[test]
#[ignore]
fn report_cost_per_target_evaluation() {
    let prepared = Prepared {
        version: 1,
        pred: predecessor_planes(&messages()),
    };
    let progs = programs(Fault::None);
    let mut scratch = Scratch::for_program(&progs[0], N).unwrap();
    // Answer asserted before timing.
    let mut labels = initial_labels();
    let steps = run_engine(
        &prepared,
        1,
        &progs,
        &mut scratch,
        Fault::None,
        &mut labels,
        None,
    )
    .unwrap();
    assert_eq!(labels, union_find_labels());
    let runs = 200_000u32;
    let start = std::time::Instant::now();
    for _ in 0..runs {
        let mut l = std::hint::black_box(initial_labels());
        run_engine(
            &prepared,
            1,
            &progs,
            &mut scratch,
            Fault::None,
            &mut l,
            None,
        )
        .unwrap();
        std::hint::black_box(l);
    }
    let ns = start.elapsed().as_nanos() as f64;
    let per_run = ns / f64::from(runs);
    let evals = (steps * N) as f64;
    let directed_edges = messages().len() as f64 * steps as f64;
    println!(
        "N={N} supersteps={steps}: {per_run:.0} ns/run, {:.1} ns per target evaluation, \
         {:.1} ns per directed edge-step (incl. duplicates)",
        per_run / evals,
        per_run / directed_edges
    );
}
