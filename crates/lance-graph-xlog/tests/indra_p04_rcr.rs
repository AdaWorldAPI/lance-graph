//! IND-P04 (D-INDRA-POLYFILL-0): CoGEx reverse causal reasoning (RCR) and
//! its confidence filter, as integer folds over SoA lanes.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`,
//! `client/enrichment/signed.py:23-128` and `utils.py:137-199, 805-842`):
//! each regulator has a positive and a negative set of downstream genes. A
//! gene enters a set when its statements pass a belief and an evidence
//! threshold, and a regulator is scored only when `|pos| + |neg| >=
//! minimum_size`. Against observed up and down genes it tallies correct,
//! incorrect and ambiguous; a gene in neither set counts as ambiguous. The
//! binomial p-values are float statistics and out of scope (crosswalk GAP).
//!
//! Two readings are checked here:
//!
//! | | parity adapter (reproduces upstream) | native law |
//! |---|---|---|
//! | confidence | `GroupReduce MaxI32` of belief and of evidence per gene, each separately, then both thresholds | both thresholds on one statement, then `ScatterOrU32` |
//! | size | `|pos| + |neg|` (a gene in both counts twice) | distinct downstream genes |
//! | tally | ambiguous = conflict + unknown | conflict and unknown kept apart |
//!
//! Shape: positive and negative statements are two populations, each its own
//! SoA lanes (regulator, gene, belief per mille, evidence count); no row
//! carries a sign. Observed up and observed down genes are two masks. Every
//! downstream set is a gene mask produced by a mask-risc fold, every tally
//! and size the popcount of a mask expression. Nothing is decoded into rows.
//!
//! Oracle: upstream executed on the fixture below with a fake client
//! (`collect_genes_with_confidence` + `filter_gene_set_confidences` +
//! `reverse_causal_reasoning`). The parity adapter must reproduce every
//! executed tally; the native law must differ exactly where predicted
//! (regulator A under the filter, regulator D always).
//!
//! Rows are an ADAPTER written by hand; beliefs are per-mille integers.
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, LaneRef, Out, Planes, Scratch, Value,
};
use lance_graph_quack::{
    lower, normalize_group_sink, Agg, Cmp, Col, Filter, GroupAddr, GroupAgg, Query,
};

// Regulators.
const A: u32 = 11;
const B: u32 = 12;
const C: u32 = 13;
const D: u32 = 14;
const REGULATORS: [u32; 4] = [A, B, C, D];

// Genes.
const G1: u32 = 21;
const G2: u32 = 22;
const G3: u32 = 23;
const G4: u32 = 24;
const G5: u32 = 25;
const G6: u32 = 26;
const G7: u32 = 27;
const G8: u32 = 28;
const G9: u32 = 29;

/// Gene id = bit position in every gene mask.
const GENE_SPACE: usize = 32;

/// One population of statements as SoA lanes.
#[derive(Clone, Default)]
struct Stmts {
    reg: Vec<u32>,
    gene: Vec<u32>,
    belief: Vec<i32>,
    ev: Vec<i32>,
}

impl Stmts {
    fn push(&mut self, r: u32, g: u32, belief: i32, ev: i32) {
        self.reg.push(r);
        self.gene.push(g);
        self.belief.push(belief);
        self.ev.push(ev);
    }

    fn run(&self, filter: Filter, agg: Agg, out: Out<'_>) -> Value {
        let n = self.reg.len();
        let lanes = [
            LaneRef::U32(&self.reg),
            LaneRef::U32(&self.gene),
            LaneRef::I32(&self.belief),
            LaneRef::I32(&self.ev),
        ];
        let planes = Planes {
            n_rows: n,
            masks: &[],
            lanes: &lanes,
        };
        let program = lower(&Query { filter, agg }).unwrap();
        let mut scratch = Scratch::for_program(&program, n).unwrap();
        execute_into(&program, &planes, &Foreign::NONE, &mut scratch, out).unwrap()
    }

    /// Native: the genes of `r` with one statement passing both thresholds.
    fn per_statement(&self, r: u32, min_belief: i32, min_ev: i32) -> Vec<u64> {
        let mut mask = vec![0u64; words_for(GENE_SPACE)];
        if self.reg.is_empty() {
            return mask;
        }
        let filter = Filter::and([
            Filter::cmp(Col(0), Cmp::EqU32(r)),
            Filter::cmp(Col(2), Cmp::GeI32(min_belief)),
            Filter::cmp(Col(3), Cmp::GeI32(min_ev)),
        ]);
        let agg = Agg::ScatterOrU32 {
            fk: Col(1),
            out_rows: GENE_SPACE as u32,
        };
        self.run(filter, agg, Out::Mask(&mut mask));
        mask
    }

    /// Upstream: the maximum of `col` per gene of `r`, and which genes have
    /// one.
    fn max_per_gene(&self, r: u32, col: u16) -> (Vec<i64>, Vec<u64>) {
        let mut sink = vec![0i64; GENE_SPACE];
        let agg = GroupAgg::MaxI32(Col(col));
        if !self.reg.is_empty() {
            self.run(
                Filter::cmp(Col(0), Cmp::EqU32(r)),
                Agg::GroupReduce {
                    key: GroupAddr::Local(Col(1)),
                    agg,
                },
                Out::I64(&mut sink),
            );
        }
        let present = normalize_group_sink(agg.fold(), &mut sink);
        (sink, present)
    }

    /// Upstream: the genes whose maximum belief and maximum evidence, each
    /// taken separately, pass the thresholds.
    fn independent_max(&self, r: u32, min_belief: i32, min_ev: i32) -> Vec<u64> {
        let (belief, present) = self.max_per_gene(r, 2);
        let (ev, _) = self.max_per_gene(r, 3);
        let mut mask = vec![0u64; words_for(GENE_SPACE)];
        for g in 0..GENE_SPACE {
            let has = present[g / 64] >> (g % 64) & 1 == 1;
            if has && belief[g] >= i64::from(min_belief) && ev[g] >= i64::from(min_ev) {
                mask[g / 64] |= 1 << (g % 64);
            }
        }
        mask
    }
}

/// The executed fixture (`ind_p04_rcr.py`), one row per statement.
struct World {
    pos: Stmts,
    neg: Stmts,
    up: Vec<u64>,
    down: Vec<u64>,
}

fn genes(ids: &[u32]) -> Vec<u64> {
    let mut m = vec![0u64; words_for(GENE_SPACE)];
    for &g in ids {
        m[g as usize / 64] |= 1 << (g % 64);
    }
    m
}

/// The statements as `(regulator, gene, positive, belief, evidence)`, the
/// fixture's intake order.
const STATEMENTS: [(u32, u32, bool, i32, i32); 19] = [
    (A, G1, true, 900, 1),
    (A, G1, true, 200, 5),
    (A, G2, true, 800, 4),
    (A, G3, true, 700, 3),
    (A, G4, true, 600, 2),
    (B, G1, true, 900, 9),
    (B, G2, true, 900, 9),
    (D, G1, true, 900, 9),
    (D, G2, true, 900, 9),
    (D, G3, true, 900, 9),
    (C, G5, true, 400, 10),
    (C, G6, true, 990, 1),
    (C, G7, true, 800, 8),
    (C, G8, true, 800, 8),
    (A, G4, false, 900, 6),
    (A, G5, false, 950, 7),
    (B, G3, false, 900, 9),
    (C, G6, false, 990, 10),
    (D, G3, false, 900, 9),
];

fn world(order: &[usize]) -> World {
    let (mut pos, mut neg) = (Stmts::default(), Stmts::default());
    for &i in order {
        let (r, g, positive, b, e) = STATEMENTS[i];
        if positive {
            pos.push(r, g, b, e);
        } else {
            neg.push(r, g, b, e);
        }
    }
    World {
        pos,
        neg,
        up: genes(&[G1, G2, G4, G6]),
        down: genes(&[G5, G3, G9]),
    }
}

fn intake() -> Vec<usize> {
    (0..STATEMENTS.len()).collect()
}

#[derive(Clone, Copy)]
enum Confidence {
    IndependentMax,
    PerStatement,
}

#[derive(Clone, Copy)]
enum Size {
    Sum,
    Distinct,
}

#[derive(Debug, PartialEq, Eq, Default, Clone, Copy)]
struct Tally {
    correct: u32,
    incorrect: u32,
    conflict: u32,
    unknown: u32,
}

impl Tally {
    /// Upstream's three numbers: ambiguous = conflict + unknown.
    fn upstream(self) -> [u32; 3] {
        [self.correct, self.incorrect, self.conflict + self.unknown]
    }
}

fn count(m: impl Iterator<Item = u64>) -> u32 {
    m.map(|w| w.count_ones()).sum()
}

impl World {
    fn downstream(&self, s: &Stmts, r: u32, law: Confidence, b: i32, e: i32) -> Vec<u64> {
        match law {
            Confidence::PerStatement => s.per_statement(r, b, e),
            Confidence::IndependentMax => s.independent_max(r, b, e),
        }
    }

    /// One tally per regulator slot of `REGULATORS`; `None` for a regulator
    /// with no downstream gene or below the size.
    fn rcr(
        &self,
        law: Confidence,
        size: Size,
        b: i32,
        e: i32,
        min_size: u32,
    ) -> [Option<Tally>; 4] {
        REGULATORS.map(|r| {
            let p = self.downstream(&self.pos, r, law, b, e);
            let n = self.downstream(&self.neg, r, law, b, e);
            let z = || p.iter().zip(&n);
            let any = count(z().map(|(p, n)| p | n));
            let len = match size {
                Size::Sum => count(p.iter().copied()) + count(n.iter().copied()),
                Size::Distinct => any,
            };
            if any == 0 || len < min_size {
                return None;
            }
            let obs = |o: &[u64], hit: fn(u64, u64) -> u64| {
                count(o.iter().zip(z()).map(|(o, (p, n))| o & hit(*p, *n)))
            };
            let up = &self.up;
            let down = &self.down;
            Some(Tally {
                correct: obs(up, |p, n| p & !n) + obs(down, |p, n| n & !p),
                incorrect: obs(up, |p, n| n & !p) + obs(down, |p, n| p & !n),
                conflict: obs(up, |p, n| p & n) + obs(down, |p, n| p & n),
                unknown: obs(up, |p, n| !p & !n) + obs(down, |p, n| !p & !n),
            })
        })
    }
}

fn view(t: [Option<Tally>; 4]) -> [Option<[u32; 3]>; 4] {
    t.map(|t| t.map(Tally::upstream))
}

/// Executed upstream tallies per regulator slot `[A, B, C, D]`:
/// `(correct, incorrect, ambiguous)`.
const UPSTREAM_NO_FILTER: [Option<[u32; 3]>; 4] =
    [Some([3, 1, 3]), None, Some([0, 1, 6]), Some([2, 0, 5])];
const UPSTREAM_FILTER: [Option<[u32; 3]>; 4] = [Some([3, 2, 2]), None, None, Some([2, 0, 5])];

#[test]
fn parity_adapter_reproduces_upstream_without_a_filter() {
    let w = world(&intake());
    let t = w.rcr(Confidence::IndependentMax, Size::Sum, 0, 0, 4);
    assert_eq!(view(t), UPSTREAM_NO_FILTER);
}

#[test]
fn parity_adapter_reproduces_upstream_with_the_filter() {
    let w = world(&intake());
    let t = w.rcr(Confidence::IndependentMax, Size::Sum, 500, 3, 4);
    assert_eq!(view(t), UPSTREAM_FILTER);
}

/// Upstream admits g1 for A although no single statement passes both
/// thresholds: (0.9, 1) fails evidence, (0.2, 5) fails belief.
#[test]
fn independent_maxima_admit_a_gene_no_statement_supports() {
    let w = world(&intake());
    assert_eq!(w.pos.independent_max(A, 500, 3), genes(&[G1, G2, G3]));
    assert_eq!(w.pos.per_statement(A, 500, 3), genes(&[G2, G3]));
    // Anti-vacuity: the filter removes a real share of A's positive genes.
    assert_eq!(count(w.pos.per_statement(A, 0, 0).into_iter()), 4);
}

/// The native law differs from upstream exactly at A under the filter
/// (independent maxima) and at D (a gene in both sets counted twice).
#[test]
fn native_law_differs_where_predicted() {
    let w = world(&intake());
    let native = w.rcr(Confidence::PerStatement, Size::Distinct, 500, 3, 4);
    assert_eq!(
        view(native),
        [Some([2, 2, 3]), None, None, None],
        "A loses g1; D has 3 distinct genes and is skipped"
    );
    let open = w.rcr(Confidence::PerStatement, Size::Distinct, 0, 0, 4);
    assert_eq!(
        view(open),
        [Some([3, 1, 3]), None, Some([0, 1, 6]), None],
        "without a filter only D's size differs"
    );
}

/// Conflict and unknown are different answers; upstream reports both as
/// "ambiguous".
#[test]
fn conflict_and_unknown_are_kept_apart() {
    let w = world(&intake());
    let t = w.rcr(Confidence::PerStatement, Size::Distinct, 0, 0, 4);
    let tally = |correct, incorrect, conflict, unknown| Tally {
        correct,
        incorrect,
        conflict,
        unknown,
    };
    assert_eq!(t[0], Some(tally(3, 1, 1, 2)));
    assert_eq!(t[2], Some(tally(0, 1, 1, 5)));
}

/// Every answer is independent of statement order.
#[test]
fn answers_are_independent_of_statement_order() {
    let answers = |w: &World| {
        (
            w.rcr(Confidence::IndependentMax, Size::Sum, 500, 3, 4),
            w.rcr(Confidence::PerStatement, Size::Distinct, 500, 3, 4),
        )
    };
    let want = answers(&world(&intake()));
    let mut order = intake();
    for k in 0..order.len() {
        order.rotate_left(1);
        if k % 3 == 0 {
            order.reverse();
        }
        assert_eq!(answers(&world(&order)), want);
    }
}
