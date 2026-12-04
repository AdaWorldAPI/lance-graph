//! The exact truth codes of deduction, induction and abduction.
//!
//! A register holds `f` and `c` as `u8` codes (`x / 255`). The conclusion is
//! the law's exact value rounded once, half up, into a code. These tests pin
//! the crate against an oracle written independently of it
//! (`common/truth_law.rs`), against hand-computed values, and against the
//! OpenNARS output for nal1.1; and they check that the register paths
//! (`execute`, `forward`, `syllogize`) pack exactly those codes.

mod common;

use causal_edge::isa::{truth, Opcode};
use causal_edge::{CausalEdge64, Compose};
use common::truth_law::{self as law, Law};

const LAWS: [(Opcode, Law); 3] = [
    (Opcode::Deduction, law::deduction),
    (Opcode::Induction, law::induction),
    (Opcode::Abduction, law::abduction),
];

fn code_fn(op: Opcode) -> Law {
    match op {
        Opcode::Deduction => truth::code::deduction,
        Opcode::Induction => truth::code::induction,
        Opcode::Abduction => truth::code::abduction,
        _ => unreachable!(),
    }
}

/// Hand-computed: f = 128·128/255 = 64.25 → 64; c = 128⁴/255³ = 16.19 → 16.
/// f = 255·200/255 = 200; c = 255·200·255·100/255³ = 78.43 → 78.
#[test]
fn deduction_matches_hand_computed_codes() {
    assert_eq!(truth::code::deduction(128, 128, 128, 128), (64, 16));
    assert_eq!(truth::code::deduction(255, 255, 200, 100), (200, 78));
}

/// The rounding is half up. All-ones evidence gives w = 1, c = 127.5 codes,
/// 128 half up (127 rounding down). That tie cannot reject ties-to-even, so
/// a second one has an even lower integer: f1 = 195 gives c = 255·195/450 =
/// 110.5 codes, 111 half up and 110 ties-to-even.
#[test]
fn a_tie_rounds_up() {
    assert_eq!(truth::code::induction(255, 255, 255, 255), (255, 128));
    assert_eq!(truth::code::abduction(255, 255, 255, 255), (255, 128));
    assert_eq!(truth::code::induction(195, 255, 255, 255), (255, 111));
    assert_eq!(truth::code::abduction(255, 255, 195, 255), (255, 111));
}

/// Induction and abduction take the frequency from opposite premises; a
/// premise swap must change the answer.
#[test]
fn induction_and_abduction_are_mirror_images() {
    let (f1, c1, f2, c2) = (255, 230, 51, 200);
    assert_eq!(
        truth::code::induction(f1, c1, f2, c2),
        truth::code::abduction(f2, c1, f1, c2)
    );
    assert_ne!(
        truth::code::induction(f1, c1, f2, c2),
        truth::code::abduction(f1, c1, f2, c2)
    );
}

#[test]
fn no_evidence_no_confidence() {
    for (op, _) in LAWS {
        let f = code_fn(op);
        assert_eq!(f(255, 0, 255, 255).1, 0, "{op:?}");
        assert_eq!(f(255, 255, 255, 0).1, 0, "{op:?}");
    }
}

/// OpenNARS at `4d1bdb0`, nal1.1: `%1.00;0.90%` premises give `%1.00;0.81%`
/// by deduction and `%1.00;0.45%` by induction. The printout has two
/// decimals; 0.9 is code 230.
#[test]
fn matches_opennars_nal1_1() {
    let two = |x: u8| format!("{:.2}", f64::from(x) / 255.0);
    let (f, c) = truth::code::deduction(255, 230, 255, 230);
    assert_eq!((two(f), two(c)), ("1.00".into(), "0.81".into()));
    let (f, c) = truth::code::induction(255, 230, 255, 230);
    assert_eq!((two(f), two(c)), ("1.00".into(), "0.45".into()));
}

fn grid() -> Vec<u8> {
    (0..=255u16).step_by(5).map(|x| x as u8).collect()
}

/// The crate's codes equal the independent oracle on a stratified grid
/// (every 5th code, 52⁴ ≈ 7.3M rows per law). The exhaustive 2³² check is
/// `examples/truth_exact_probe.rs`.
#[test]
fn codes_equal_the_oracle_on_a_grid() {
    let g = grid();
    for (op, oracle) in LAWS {
        let mine = code_fn(op);
        for &f1 in &g {
            for &c1 in &g {
                for &f2 in &g {
                    for &c2 in &g {
                        assert_eq!(
                            mine(f1, c1, f2, c2),
                            oracle(f1, c1, f2, c2),
                            "{op:?}({f1},{c1},{f2},{c2})"
                        );
                    }
                }
            }
        }
    }
}

/// The `f32` arithmetic the register paths used before: decode `x / 255`,
/// apply the law, pack with `(v · 255).round()`.
fn f32_path(op: Opcode, f1: u8, c1: u8, f2: u8, c2: u8) -> (u8, u8) {
    let d = |x: u8| f32::from(x) / 255.0;
    let (f, c) = op.truth(d(f1), d(c1), d(f2), d(c2));
    let p = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    (p(f), p(c))
}

/// Rows where the old `f32` path and the exact law disagree. These are the
/// rows the register tests must cover; without them a register path still on
/// `f32` would pass.
///
/// Deduction: the every-5th grid (it disagrees on 12 of its rows).
/// Induction and abduction disagree on no grid row, so their search is
/// exhaustive over the three codes their confidence depends on, with the
/// passed-through frequency fixed at 200.
fn disagreeing_rows(op: Opcode, oracle: Law) -> Vec<[u8; 4]> {
    let mut rows = Vec::new();
    let mut check = |r: [u8; 4]| {
        let [f1, c1, f2, c2] = r;
        if f32_path(op, f1, c1, f2, c2) != oracle(f1, c1, f2, c2) {
            rows.push(r);
        }
    };
    match op {
        Opcode::Deduction => {
            let g = grid();
            for &f1 in &g {
                for &c1 in &g {
                    for &f2 in &g {
                        for &c2 in &g {
                            check([f1, c1, f2, c2]);
                        }
                    }
                }
            }
        }
        Opcode::Induction | Opcode::Abduction => {
            for a in 0..=255u8 {
                for c1 in 0..=255u8 {
                    for c2 in 0..=255u8 {
                        // Induction weighs f1, abduction f2.
                        check(if op == Opcode::Induction {
                            [a, c1, 200, c2]
                        } else {
                            [200, c1, a, c2]
                        });
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    rows
}

fn edge(s: u8, o: u8, f: u8, c: u8) -> CausalEdge64 {
    let mut e = CausalEdge64(0);
    e.set_s_idx(s);
    e.set_p_idx(7);
    e.set_o_idx(o);
    e.set_frequency_u8(f);
    e.set_confidence_u8(c);
    e
}

fn fc(e: CausalEdge64) -> (u8, u8) {
    (e.frequency_u8(), e.confidence_u8())
}

/// `execute` (what `forward` and the named register methods run) packs the
/// exact codes, on every grid row where the `f32` path was off by one.
#[test]
fn register_methods_pack_the_exact_codes() {
    let t: Box<[u8; 65536]> = vec![0u8; 65536].into_boxed_slice().try_into().unwrap();
    let c = Compose {
        s: &t,
        p: &t,
        o: &t,
    };
    for (op, oracle) in LAWS {
        let rows = disagreeing_rows(op, oracle);
        // Anti-vacuity: the f32 path really is off on these inputs.
        assert!(!rows.is_empty(), "{op:?}: no disagreeing row");
        eprintln!("{op:?}: {} rows where f32 was off", rows.len());
        for [f1, c1, f2, c2] in rows {
            let (a, b) = (edge(1, 2, f1, c1), edge(2, 3, f2, c2));
            assert_eq!(
                fc(a.execute(op, b, c)),
                oracle(f1, c1, f2, c2),
                "{op:?}({f1},{c1},{f2},{c2})"
            );
        }
    }
}

/// `syllogize` packs the exact codes for each figure's rule, premise order
/// (self, other), on the same rows.
#[test]
fn syllogize_packs_the_exact_codes() {
    for (op, oracle) in LAWS {
        for [f1, c1, f2, c2] in disagreeing_rows(op, oracle) {
            // Chain (o1 == s2) → deduction; shared subject → induction;
            // shared object → abduction.
            let (a, b) = match op {
                Opcode::Deduction => (edge(1, 2, f1, c1), edge(2, 3, f2, c2)),
                Opcode::Induction => (edge(1, 2, f1, c1), edge(1, 3, f2, c2)),
                Opcode::Abduction => (edge(1, 3, f1, c1), edge(2, 3, f2, c2)),
                _ => unreachable!(),
            };
            let s = a.syllogize(b).expect("a figure");
            assert_eq!(
                fc(s.conclusion),
                oracle(f1, c1, f2, c2),
                "{op:?}({f1},{c1},{f2},{c2})"
            );
        }
    }
}

// ── revision ────────────────────────────────────────────────────────────────

/// Hand-computed. Two equal weights `w = 128/127` from `c1 = c2 = 128`:
/// `f` is the mean of 255 and 0, i.e. 127.5 codes, 128 half up; `ws =
/// 32512/16129` and `c = 255·ws/(ws + 1) = 170.44` codes, 170.
#[test]
fn revision_matches_hand_computed_codes() {
    assert_eq!(truth::code::revision(255, 128, 0, 128), Some((128, 170)));
}

/// `None` exactly when neither side carries evidence, like the `f32` form.
/// The second half is the anti-vacuity: one code of confidence is enough to
/// make it `Some`, so `None` is not the answer to everything.
#[test]
fn revision_is_none_only_when_neither_side_has_evidence() {
    assert_eq!(truth::code::revision(255, 0, 200, 0), None);
    assert!(truth::code::revision(255, 1, 200, 0).is_some());
    assert!(truth::code::revision(255, 0, 200, 1).is_some());
}

/// The defect pinned for the `f32` path in `ce64_isa_golden.rs`: two fully
/// confident beliefs overflow its saturating weight to infinity and give
/// `NaN`. The integer form takes the limit instead — equal infinite weights,
/// so the mean frequency, and confidence saturated.
///
/// The first assertion is the falsifier: it fails if the `f32` form is ever
/// fixed in place, at which point this test should compare the two directly.
#[test]
fn revision_is_defined_where_the_f32_form_is_nan() {
    let (f, c) = truth::revision(1.0, 1.0, 0.0, 1.0).expect("f32 reports evidence");
    // Measured: the saturating weight makes `f1·MAX / inf` collapse to 0, so
    // the frequency is not merely imprecise, it is LOST (0.0 for an f1 of 1.0),
    // and the confidence is NaN. Both pack as 0.
    assert_eq!(f, 0.0, "f32 path frequency");
    assert!(c.is_nan(), "f32 path confidence: got {c}");
    assert_eq!(truth::code::revision(200, 255, 100, 255), Some((150, 255)));
    // One side alone at full confidence needs no special case.
    assert_eq!(truth::code::revision(200, 255, 100, 128), Some((200, 255)));
    assert_eq!(truth::code::revision(200, 128, 100, 255), Some((100, 255)));
}

/// What a consumer pooling independent evidence depends on: agreeing premises
/// leave the frequency where it was and push confidence UP. Checked across the
/// range, not at one point.
///
/// The rise is strict only BELOW the byte ceiling. Measured: `c = 253` pools
/// to 254, `c = 254` pools to 254 — the true value there is
/// `255·508/509 = 254.499`, which rounds back onto its own code, so a byte
/// cannot express the gain. A consumer pooling already-near-certain evidence
/// must expect a plateau, not a defect.
#[test]
fn revision_raises_confidence_on_agreeing_evidence() {
    for c in [1u8, 32, 64, 128, 192, 240, 253] {
        for f in [0u8, 64, 128, 200, 255] {
            let (rf, rc) = truth::code::revision(f, c, f, c).expect("evidence");
            assert_eq!(rf, f, "agreeing premises move f: ({f}, {c})");
            assert!(rc > c, "pooling must raise c: ({f}, {c}) gave {rc}");
        }
    }
    // The ceiling itself, pinned so a rounding change has to argue with it.
    assert_eq!(truth::code::revision(128, 253, 128, 253), Some((128, 254)));
    assert_eq!(truth::code::revision(128, 254, 128, 254), Some((128, 254)));
    assert_eq!(truth::code::revision(128, 255, 128, 255), Some((128, 255)));
    // And it never goes DOWN anywhere in the range.
    for c in 0..=255u8 {
        if let Some((_, rc)) = truth::code::revision(128, c, 128, c) {
            assert!(rc >= c, "pooling lowered c: {c} gave {rc}");
        }
    }
}

/// The crate's codes equal the independent oracle on a stratified grid.
#[test]
fn revision_equals_the_oracle_on_a_grid() {
    let g = grid();
    for &f1 in &g {
        for &c1 in &g {
            for &f2 in &g {
                for &c2 in &g {
                    assert_eq!(
                        truth::code::revision(f1, c1, f2, c2),
                        law::revision(f1, c1, f2, c2),
                        "revision({f1},{c1},{f2},{c2})"
                    );
                }
            }
        }
    }
}

/// Against the `f32` implementation where that one is defined: the same code
/// or one off, never more. The anti-vacuity half is what makes this a test of
/// exactness rather than of agreement — the `f32` path really is off by a code
/// on some rows, which is why the integer form exists.
#[test]
fn revision_is_the_exact_form_of_the_f32_one() {
    let g = grid();
    let mut off_by_one = 0usize;
    for &f1 in &g {
        for &c1 in &g {
            for &f2 in &g {
                for &c2 in &g {
                    // Skip the double-saturation rows: the f32 form is NaN
                    // there (see revision_is_defined_where_the_f32_form_is_nan).
                    if c1 == 255 && c2 == 255 {
                        continue;
                    }
                    let d = |x: u8| f32::from(x) / 255.0;
                    let Some((ff, fc)) = truth::revision(d(f1), d(c1), d(f2), d(c2)) else {
                        assert_eq!(truth::code::revision(f1, c1, f2, c2), None);
                        continue;
                    };
                    let p = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let (mf, mc) = truth::code::revision(f1, c1, f2, c2).expect("evidence");
                    let df = i32::from(mf) - i32::from(p(ff));
                    let dc = i32::from(mc) - i32::from(p(fc));
                    assert!(
                        df.abs() <= 1 && dc.abs() <= 1,
                        "revision({f1},{c1},{f2},{c2}): exact ({mf},{mc}) vs f32 ({},{})",
                        p(ff),
                        p(fc)
                    );
                    if df != 0 || dc != 0 {
                        off_by_one += 1;
                    }
                }
            }
        }
    }
    assert!(
        off_by_one > 0,
        "no row where the f32 path is off — this test proves nothing"
    );
    eprintln!("revision: {off_by_one} grid rows where the f32 path is off by a code");
}

/// The evidence-count entry point. Hand-computed: one unit of positive
/// evidence gives `f = 255` and `c = 255/2 = 127.5` codes, 128 half up; three
/// of three give `c = 255·3/4 = 191.25`, 191; two met against one refuted give
/// `f = 255·2/3 = 170` and `c = 255·3/4 = 191`.
#[test]
fn from_evidence_matches_hand_computed_codes() {
    assert_eq!(truth::code::from_evidence(1, 0), Some((255, 128)));
    assert_eq!(truth::code::from_evidence(3, 0), Some((255, 191)));
    assert_eq!(truth::code::from_evidence(2, 1), Some((170, 191)));
    assert_eq!(truth::code::from_evidence(0, 2), Some((0, 170)));
}

/// No evidence is an absent belief. The second half is the anti-vacuity: a
/// single unit of either kind is enough to make it `Some`.
#[test]
fn from_evidence_is_none_only_on_an_empty_count() {
    assert_eq!(truth::code::from_evidence(0, 0), None);
    assert!(truth::code::from_evidence(1, 0).is_some());
    assert!(truth::code::from_evidence(0, 1).is_some());
}

/// Both halves move with the count, which is the whole point of counting:
/// more total evidence raises confidence, and a refuted unit lowers frequency.
/// (The defect this replaces in a consumer was a constant that moved with
/// neither.)
///
/// # Where a byte stops resolving the count
///
/// MEASURED. `c = 255·w/(w + 1)` rises by a whole code per unit only while the
/// count is small: strictly up to `w = 17 → 18`, and from `w = 19` on some
/// units do
/// not move the byte at all (`w = 127` and `w = 128` are both 253; 254, 255
/// and 256 are all 254). In real arithmetic `c < 1` for every finite `w`, but
/// in codes a large enough count rounds onto 255 — `from_evidence(u32::MAX, 0)`
/// is `(255, 255)`.
///
/// This is a resolution limit, not a defect, and it is only a limit for a
/// consumer counting in the dozens. One counting units for and against a
/// candidate, votes or observations, lives in the single digits, where every
/// unit still moves the code.
#[test]
fn from_evidence_moves_with_the_count() {
    let c_of = |p, n| truth::code::from_evidence(p, n).expect("evidence").1;
    let f_of = |p, n| truth::code::from_evidence(p, n).expect("evidence").0;
    // Strictly rising while a byte can still resolve each unit.
    for w in 1..18u32 {
        assert!(c_of(w + 1, 0) > c_of(w, 0), "c did not rise at w={w}");
    }
    // ...and the first unit a byte cannot resolve, pinned.
    assert_eq!(c_of(18, 0), c_of(19, 0));
    // Never falling, anywhere.
    for w in 1..4096u32 {
        assert!(c_of(w + 1, 0) >= c_of(w, 0), "c fell at w={w}");
    }
    // The plateau, pinned so a rounding change has to argue with it.
    assert_eq!(c_of(127, 0), 253);
    assert_eq!(c_of(128, 0), 253);
    assert_eq!(c_of(254, 0), 254);
    assert_eq!(c_of(256, 0), 254);
    assert_eq!(truth::code::from_evidence(u32::MAX, 0), Some((255, 255)));
    // A refuted unit pulls frequency down, strictly, at every count checked.
    for p in 1..400u32 {
        assert!(f_of(p, 1) < f_of(p, 0), "f did not fall at p={p}");
    }
}
