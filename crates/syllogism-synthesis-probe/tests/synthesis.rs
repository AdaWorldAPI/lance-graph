//! Falsifiable gates for the syllogism synthesis probe.
//!
//! Disable switches (env `PROBE_DISABLE`, comma-separated): `w0_fallback`
//! (test 5), `truth_swap` (tests 4 and 10), `root_inherit` (tests 4, 6, 7).

use syllogism_synthesis_probe::{
    Figure, Relation, Space, Tile, Truth, abduction, deduction, induction, step,
};

const SEED: u64 = 0x5EED_0001;
const DENSITY: u64 = 24;
const FIGURES: [Figure; 3] = [Figure::Deduction, Figure::Induction, Figure::Abduction];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// A random relation: each cell is set with probability `density / 256`;
/// truths f, c in 1..=255; every set cell carries the single root bit
/// `root_base`, so premises built with different bases have disjoint roots.
fn relation(seed: u64, density: u64, root_base: u32) -> Relation {
    let mut rng = Rng(seed);
    let mut rel = Relation::empty();
    for i in 0..64 {
        for k in 0..64 {
            if (rng.next() & 255) < density {
                let f = u8::try_from(rng.next() % 255 + 1).unwrap();
                let c = u8::try_from(rng.next() % 255 + 1).unwrap();
                rel.tile[i] |= 1u64 << k;
                rel.truth[i][k] = Truth { f, c };
                rel.roots[i][k] = 1u64 << root_base;
            }
        }
    }
    rel
}

/// W0: R0 (S->M), R1 (M->P), R2 (a second relation for synthesis).
fn base() -> Vec<Relation> {
    (0..3u32)
        .map(|n| relation(SEED + u64::from(n), DENSITY, n))
        .collect()
}

fn bit(t: &Tile, i: usize, j: usize) -> bool {
    (t[i] >> j) & 1 == 1
}

/// Is there a derivation i -k through the middle j for this figure? Naive bit tests.
fn edge(fig: Figure, a: &Tile, b: &Tile, (i, j, k): (usize, usize, usize)) -> bool {
    match fig {
        Figure::Deduction => bit(a, i, j) && bit(b, j, k),
        Figure::Induction => bit(a, j, i) && bit(b, j, k),
        Figure::Abduction => bit(b, i, j) && bit(a, k, j),
    }
}

/// Derivation counts per conclusion cell, by a triple loop over (i, j, k).
fn reference(fig: Figure, a: &Tile, b: &Tile) -> Vec<[u8; 64]> {
    let mut counts = vec![[0u8; 64]; 64];
    for (i, row) in counts.iter_mut().enumerate() {
        for (k, cell) in row.iter_mut().enumerate() {
            for j in 0..64 {
                if edge(fig, a, b, (i, j, k)) {
                    *cell += 1;
                }
            }
        }
    }
    counts
}

/// (tile, single, multi) masks of a count table.
fn masks(counts: &[[u8; 64]]) -> (Tile, Tile, Tile) {
    let (mut tile, mut single, mut multi) = ([0u64; 64], [0u64; 64], [0u64; 64]);
    for (i, row) in counts.iter().enumerate() {
        for (k, &n) in row.iter().enumerate() {
            if n >= 1 {
                tile[i] |= 1u64 << k;
            }
            if n == 1 {
                single[i] |= 1u64 << k;
            }
            if n >= 2 {
                multi[i] |= 1u64 << k;
            }
        }
    }
    (tile, single, multi)
}

fn count(t: &Tile) -> u32 {
    t.iter().map(|r| r.count_ones()).sum()
}

fn cells(t: &Tile) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (i, &row) in t.iter().enumerate() {
        for k in 0..64 {
            if (row >> k) & 1 == 1 {
                out.push((i, k));
            }
        }
    }
    out
}

fn assert_tiles_equal(what: &str, got: &Tile, want: &Tile) {
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "{what}: row {i} differs");
    }
}

/// Check one figure's conclusion tile, single and multi masks against the
/// decoded reference; returns (single count, multi count).
fn check_against_reference(fig: Figure, first: &Relation, second: &Relation) -> (u32, u32) {
    let c = step(fig, first, second);
    let refc = reference(fig, &first.tile, &second.tile);
    let (tile, single, multi) = masks(&refc);
    assert_tiles_equal("tile", &c.rel.tile, &tile);
    assert_tiles_equal("single", &c.single, &single);
    assert_tiles_equal("multi", &c.multi, &multi);
    for (i, (s, m)) in c.single.iter().zip(c.multi.iter()).enumerate() {
        assert_eq!(s & m, 0, "row {i}: single and multi overlap");
        assert_eq!(s | m, c.rel.tile[i], "row {i}: they do not cover the tile");
    }
    (count(&c.single), count(&c.multi))
}

#[test]
fn deduction_tile_equals_a_decoded_reference() {
    let b = base();
    let (s, m) = check_against_reference(Figure::Deduction, &b[0], &b[1]);
    println!("deduction single={s} multi={m}");
    assert!(s >= 20, "single cells too few: {s}");
    assert!(m >= 5, "multi cells too few: {m}");
}

#[test]
fn induction_and_abduction_tiles_equal_references() {
    let b = base();
    for fig in [Figure::Induction, Figure::Abduction] {
        let (s, m) = check_against_reference(fig, &b[0], &b[1]);
        println!("{fig:?} single={s} multi={m}");
        assert!(s >= 20, "{fig:?}: single cells too few: {s}");
        assert!(m >= 5, "{fig:?}: multi cells too few: {m}");
    }
}

#[test]
fn truth_functions_round_exactly() {
    const D: i64 = 255 * 255 * 255;
    let mut grid: Vec<u8> = (0..=255u8).step_by(17).collect();
    grid.extend([1, 254]);
    for &f1 in &grid {
        for &f2 in &grid {
            for &c1 in &grid {
                for &c2 in &grid {
                    let a = Truth { f: f1, c: c1 };
                    let b = Truth { f: f2, c: c2 };
                    let (f1, f2, c1, c2) =
                        (i64::from(f1), i64::from(f2), i64::from(c1), i64::from(c2));

                    // Deduction: f = f1 f2 / 255 and c = f1 f2 c1 c2 / 255^3, rounded half up.
                    let d = deduction(a, b);
                    let df = 2 * 255 * i64::from(d.f) - 2 * f1 * f2;
                    assert!(-255 < df && df <= 255, "deduction f ({f1},{f2}) -> {}", d.f);
                    let dc = 2 * D * i64::from(d.c) - 2 * f1 * f2 * c1 * c2;
                    assert!(-D < dc && dc <= D, "deduction c {a:?} {b:?} -> {}", d.c);

                    // Induction: f = f2, c = x / (x + 255^3) over 255 with x = f1 c1 c2.
                    let i = induction(a, b);
                    assert_eq!(i64::from(i.f), f2, "induction f");
                    let x = f1 * c1 * c2;
                    let ic = 2 * i64::from(i.c) * (x + D) - 2 * 255 * x;
                    assert!(
                        -(x + D) < ic && ic <= x + D,
                        "induction c {a:?} {b:?} -> {}",
                        i.c
                    );

                    // Abduction: f = f1, x = f2 c1 c2.
                    let ab = abduction(a, b);
                    assert_eq!(i64::from(ab.f), f1, "abduction f");
                    let y = f2 * c1 * c2;
                    let ac = 2 * i64::from(ab.c) * (y + D) - 2 * 255 * y;
                    assert!(
                        -(y + D) < ac && ac <= y + D,
                        "abduction c {a:?} {b:?} -> {}",
                        ab.c
                    );
                }
            }
        }
    }

    // Endpoints.
    for &f in &grid {
        let zero = Truth { f, c: 0 };
        let some = Truth { f, c: 255 };
        for p in [zero, some] {
            assert_eq!(deduction(zero, p).c, 0);
            assert_eq!(deduction(p, zero).c, 0);
            assert_eq!(induction(zero, p).c, 0);
            assert_eq!(induction(p, zero).c, 0);
            assert_eq!(abduction(zero, p).c, 0);
            assert_eq!(abduction(p, zero).c, 0);
        }
    }
    let one = Truth { f: 255, c: 255 };
    assert_eq!(deduction(one, one), one);
    // w = 1 gives c = 1/2, which is 127.5 and rounds half up to 128.
    assert_eq!(induction(one, one), Truth { f: 255, c: 128 });
    assert_eq!(abduction(one, one), Truth { f: 255, c: 128 });
}

/// The expected (truth, roots) of the single cell (i, k) through j, from the
/// premise relations alone. Uses the free functions, never `Figure::truth`.
fn expected(
    fig: Figure,
    first: &Relation,
    second: &Relation,
    (i, j, k): (usize, usize, usize),
) -> (Truth, u64) {
    match fig {
        Figure::Deduction => (
            deduction(first.truth[i][j], second.truth[j][k]),
            first.roots[i][j] | second.roots[j][k],
        ),
        Figure::Induction => (
            induction(first.truth[j][i], second.truth[j][k]),
            first.roots[j][i] | second.roots[j][k],
        ),
        Figure::Abduction => (
            abduction(first.truth[k][j], second.truth[i][j]),
            first.roots[k][j] | second.roots[i][j],
        ),
    }
}

#[test]
fn single_middle_cells_carry_the_figure_truth_and_union_roots() {
    let b = base();
    for fig in FIGURES {
        let c = step(fig, &b[0], &b[1]);
        let refc = reference(fig, &b[0].tile, &b[1].tile);
        let (_, single, multi) = masks(&refc);
        let singles = cells(&single);
        assert!(singles.len() >= 20, "{fig:?}: too few single cells");
        for &(i, k) in &singles {
            let j = (0..64)
                .find(|&j| edge(fig, &b[0].tile, &b[1].tile, (i, j, k)))
                .unwrap();
            let (truth, roots) = expected(fig, &b[0], &b[1], (i, j, k));
            assert_eq!(c.rel.truth[i][k], truth, "{fig:?} truth at ({i},{k})");
            assert_eq!(c.rel.roots[i][k], roots, "{fig:?} roots at ({i},{k})");
            assert_ne!(roots, 0, "premises carry roots");
        }
        // Multi cells hold the structural conclusion only: truth and roots stay absent.
        for (i, k) in cells(&multi) {
            assert_eq!(c.rel.truth[i][k], Truth::default());
            assert_eq!(c.rel.roots[i][k], 0);
        }
    }
}

#[test]
fn a_lane_reads_w0_where_it_wrote_nothing() {
    let b = base();
    let mut space = Space::new(&b);
    space.branch(1, None);
    let concl = step(Figure::Deduction, &b[0], &b[1]).rel;
    space.write(1, 3, concl.clone());
    assert_eq!(space.read(1, 0), Some(&b[0]), "R0 through W1 is W0's R0");
    assert_eq!(space.read(1, 3), Some(&concl), "the written conclusion");
    space.branch(2, None);
    assert_eq!(space.read(2, 0), Some(&b[0]));
    assert_eq!(
        space.read(2, 3),
        None,
        "W2 sees neither W1's write nor a base entry"
    );
    assert_eq!(space.generation(2), Some(1));
    space.branch(2, None);
    assert_eq!(space.generation(2), Some(2));
    space.discard(2);
    assert_eq!(space.generation(2), None);
}

#[test]
fn synthesis_composes_a_lane_conclusion_with_a_w0_premise() {
    let b = base();
    let mut space = Space::new(&b);
    space.branch(1, None);
    let w1 = step(Figure::Deduction, &b[0], &b[1]);
    space.write(1, 3, w1.rel.clone());
    space.branch(4, Some(1));
    let first = space
        .read(4, 3)
        .expect("W4 reads the conclusion through W1");
    let second = space.read(4, 2).expect("W4 reads R2 from W0");
    let c = step(Figure::Deduction, first, second);

    // The reference composition of the reference W1 tile with R2.
    let ref1 = reference(Figure::Deduction, &b[0].tile, &b[1].tile);
    let (tile1, single1, _) = masks(&ref1);
    let ref2 = reference(Figure::Deduction, &tile1, &b[2].tile);
    let (tile, single, multi) = masks(&ref2);
    assert_tiles_equal("tile", &c.rel.tile, &tile);
    assert_tiles_equal("single", &c.single, &single);
    assert_tiles_equal("multi", &c.multi, &multi);

    let (mut all_three, mut only_r2) = (0, 0);
    for (i, k) in cells(&single) {
        let j = (0..64)
            .find(|&j| edge(Figure::Deduction, &tile1, &b[2].tile, (i, j, k)))
            .unwrap();
        // W1's statement carries both premise roots when it had one middle, none otherwise.
        let r1 = if bit(&single1, i, j) { 0b011 } else { 0 };
        let want = r1 | b[2].roots[j][k];
        assert_eq!(c.rel.roots[i][k], want, "roots at ({i},{k})");
        match want {
            0b111 => all_three += 1,
            0b100 => only_r2 += 1,
            _ => panic!("unexpected roots {want:#b}"),
        }
    }
    println!("roots 0b111: {all_three}, 0b100: {only_r2}");
    assert!(all_three >= 10, "too few cells with all three roots");
    assert!(only_r2 >= 5, "too few cells through a multi-middle premise");
    for row in c.rel.roots.iter() {
        for &r in row.iter() {
            assert_eq!(
                r & (1u64 << 63),
                0,
                "an inherited premise earned a new root"
            );
        }
    }
}

#[test]
fn a_cloned_lane_adds_no_evidence() {
    let b = base();
    let mut space = Space::new(&b);
    for w in [1u8, 2] {
        space.branch(w, None);
        let concl = step(Figure::Deduction, &b[0], &b[1]).rel;
        space.write(w, 3, concl);
    }
    assert_eq!(space.read(1, 3), space.read(2, 3), "clones are byte-equal");
    let c1 = step(
        Figure::Deduction,
        space.read(1, 3).unwrap(),
        space.read(1, 2).unwrap(),
    );
    let c2 = step(
        Figure::Deduction,
        space.read(2, 3).unwrap(),
        space.read(2, 2).unwrap(),
    );
    let mut union = 0u64;
    let mut nonzero = 0;
    for (r1, r2) in c1
        .rel
        .roots
        .iter()
        .flatten()
        .zip(c2.rel.roots.iter().flatten())
    {
        assert_eq!(r1.count_ones(), r2.count_ones());
        assert_eq!(r1 | r2, *r1, "the union of the two is each");
        union |= r1 | r2;
        nonzero += u32::from(*r1 != 0);
    }
    assert!(nonzero >= 20, "too few cells carry roots");
    assert_eq!(union, 0b111, "no root beyond R0, R1, R2");
}

#[test]
fn the_step_is_deterministic() {
    let b = base();
    for fig in FIGURES {
        let first = step(fig, &b[0], &b[1]);
        let second = step(fig, &b[0], &b[1]);
        assert_eq!(first, second, "{fig:?}");
        assert!(first.work > 0, "{fig:?}: no work");
        assert!(count(&first.single) > 0);
    }
}

#[test]
fn an_empty_premise_concludes_nothing() {
    let b = base();
    let empty = Relation::empty();
    for fig in FIGURES {
        let c = step(fig, &empty, &empty);
        assert_eq!(c.rel.tile, [0u64; 64], "{fig:?}");
        assert_eq!(c.work, 0, "{fig:?}");
        assert_eq!(count(&c.single) + count(&c.multi), 0, "{fig:?}");
        // One empty side: nothing is concluded from the other side either.
        assert_eq!(step(fig, &empty, &b[1]).rel.tile, [0u64; 64], "{fig:?}");
        assert_eq!(step(fig, &b[0], &empty).rel.tile, [0u64; 64], "{fig:?}");
        // The same figure on real premises does conclude something.
        assert!(count(&step(fig, &b[0], &b[1]).rel.tile) > 0, "{fig:?}");
    }
}

#[test]
fn deduction_truth_is_not_induction_truth() {
    let b = base();
    let c = step(Figure::Deduction, &b[0], &b[1]);
    let mut differs = 0;
    let mut total = 0;
    for (i, k) in cells(&c.single) {
        let j = (0..64)
            .find(|&j| edge(Figure::Deduction, &b[0].tile, &b[1].tile, (i, j, k)))
            .unwrap();
        let (s1, s2) = (b[0].truth[i][j], b[1].truth[j][k]);
        total += 1;
        if deduction(s1, s2) != induction(s1, s2) {
            differs += 1;
            // The step's own truth is the deduction one, so a swap is observable here.
            assert_eq!(c.rel.truth[i][k], deduction(s1, s2));
            assert_ne!(c.rel.truth[i][k], induction(s1, s2));
        }
    }
    println!("deduction differs from induction on {differs} of {total} single cells");
    assert!(
        differs >= 1,
        "the two functions never differ on this fixture"
    );
    assert!(differs * 2 > total, "they should differ on most cells");
}
