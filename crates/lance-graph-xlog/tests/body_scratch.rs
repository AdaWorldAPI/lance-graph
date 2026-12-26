//! Body terminals over buffers the caller owns answer as the allocating
//! forms do, whatever an earlier body left in the buffers, and refuse a
//! buffer that does not fit.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{
    Atom, BodyRefusal, BodyScratch, Cube, PairAnswer, PresenceAtom, Restrict, SetExpr,
    MAX_BODY_VARS,
};

fn rng(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Four random relations over `n` ids and one set of every third id.
fn cube(n: u32, len: usize, seed: u64) -> (MapTable, Cube, u32) {
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut next = rng(seed);
    let mut id = || (next() % u64::from(n)) as u32;
    let rels: Vec<Vec<(u32, u32)>> = (0..4)
        .map(|_| (0..len).map(|_| (id(), id())).collect())
        .collect();
    let slices: Vec<&[(u32, u32)]> = rels.iter().map(Vec::as_slice).collect();
    let mut c = Cube::new(&t, &t.seal(), 0, &slices).unwrap();
    let set = c
        .add_set(&t, &(0..n).step_by(3).collect::<Vec<_>>())
        .unwrap();
    (t, c, set)
}

/// A random body: every variable is used, atoms may repeat, and it may fall
/// apart into independent components.
fn body(next: &mut impl FnMut() -> u64) -> (Vec<Atom>, usize) {
    let k = 2 + (next() % 5) as usize;
    let mut atoms = Vec::new();
    let mut pair = |v: usize, next: &mut dyn FnMut() -> u64| {
        let o = (v + 1 + (next() as usize) % (k - 1)) % k;
        let vars = if next().is_multiple_of(2) {
            [v, o]
        } else {
            [o, v]
        };
        atoms.push(Atom {
            rel: (next() % 4) as u32,
            vars: vars.map(|x| x as u8),
        });
    };
    for v in 0..k {
        pair(v, next);
    }
    if next().is_multiple_of(2) {
        pair(0, next);
    }
    (atoms, k)
}

/// Both `_into` terminals against the allocating ones; returns whether the
/// body had an answer.
fn same(
    t: &MapTable,
    c: &Cube,
    (atoms, k): &(Vec<Atom>, usize),
    restrict: &[Restrict],
    operand: &PairAnswer,
    scratch: &mut BodyScratch,
    out: &mut PairAnswer,
) -> bool {
    let words = out.words();
    let want = c.body_answer_restricted(t, atoms, *k, restrict).unwrap();
    // The caller's answer buffer is dirty too.
    let mut support = vec![u64::MAX; k * words];
    let count = c
        .body_answer_into(t, atoms, *k, restrict, scratch, &mut support)
        .unwrap();
    assert_eq!(count, want.count, "{atoms:?}");
    assert_eq!(support, want.support.concat(), "{atoms:?}");

    let over = [PresenceAtom {
        plane: operand,
        vars: [0, 1],
    }];
    let demand = [(*k - 1) as u8, 0];
    let want = c
        .body_pair_over(t, atoms, &over, *k, &[[0, 1]], restrict, demand)
        .unwrap();
    c.body_pair_into(
        t,
        atoms,
        &over,
        *k,
        &[[0, 1]],
        restrict,
        demand,
        scratch,
        out,
    )
    .unwrap();
    assert_eq!(out.rows(), want.rows(), "{atoms:?}");
    assert_eq!(out.pairs(), want.pairs(), "{atoms:?}");
    count > 0
}

/// FAILS IF: a call reads what an earlier body left in the shared buffers
/// (planner costs, split arena, operand rows, set masks, the answer), or the
/// two forms differ. One scratch serves every body; each allocating call
/// starts from clean buffers.
#[test]
fn one_scratch_over_many_bodies_equals_clean_buffers() {
    for (n, len, seed) in [(5u32, 14, 0xA11C), (70, 160, 0xBEE5), (256, 700, 0xC0DE)] {
        let (t, c, set) = cube(n, len, seed);
        let restrict = [Restrict {
            var: 1,
            set: SetExpr::or(
                SetExpr::reach_back(2, SetExpr::Set(set), SetExpr::column(3, 0)),
                SetExpr::and_not(SetExpr::column(1, 1), SetExpr::Set(set)),
            ),
        }];
        // Two operands with different pairs, used in turn.
        let operands = [3, 2].map(|rel| {
            let vars = [0, 1];
            c.body_pair(&t, &[Atom { rel, vars }], 2, &[], [0, 1])
                .unwrap()
        });
        let mut scratch = c.body_scratch(MAX_BODY_VARS, 8, 1, &restrict);
        let mut out = c.pair_buffer().unwrap();
        let mut next = rng(seed ^ 0x5EED);
        let mut answered = 0;
        for i in 0..60usize {
            let b = body(&mut next);
            let r: &[Restrict] = if i % 2 == 0 { &restrict } else { &[] };
            answered += u32::from(same(
                &t,
                &c,
                &b,
                r,
                &operands[i / 2 % 2],
                &mut scratch,
                &mut out,
            ));
        }
        assert!(
            answered > 10,
            "{answered} of 60 bodies had a witness at n = {n}"
        );
    }
}

/// FAILS IF: a refused or empty body leaves pairs of an earlier answer that
/// read as its own.
#[test]
fn an_empty_answer_overwrites_an_earlier_one() {
    let (t, mut c, _) = cube(70, 160, 7);
    let none = c.add_set(&t, &[]).unwrap();
    let atoms = [Atom {
        rel: 0,
        vars: [0, 1],
    }];
    let mut scratch = c.body_scratch(2, 1, 0, &[]);
    let mut out = c.pair_buffer().unwrap();
    c.body_pair_into(&t, &atoms, &[], 2, &[], &[], [0, 1], &mut scratch, &mut out)
        .unwrap();
    let full = out.clone();
    assert!(!full.is_empty());
    // Refused before the walk: the answer stays.
    let bad = c.body_pair_into(&t, &atoms, &[], 2, &[], &[], [0, 0], &mut scratch, &mut out);
    assert_eq!(bad, Err(BodyRefusal::SameDemand));
    assert_eq!(out.rows(), full.rows());
    // Ran and found nothing: the answer is empty.
    let nothing = [Restrict {
        var: 0,
        set: SetExpr::Set(none),
    }];
    c.body_pair_into(
        &t,
        &atoms,
        &[],
        2,
        &[],
        &nothing,
        [0, 1],
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(out.is_empty() && out.rows().iter().all(|&w| w == 0));
}

/// FAILS IF: a buffer reserved for less is grown, indexed past its end, or
/// refused without naming it.
#[test]
fn a_buffer_that_does_not_fit_is_refused_by_name() {
    let (t, c, set) = cube(70, 160, 9);
    let (_, small, _) = cube(5, 14, 9);
    let chain = |k: u8| -> Vec<Atom> {
        (0..k - 1)
            .map(|i| Atom {
                rel: 0,
                vars: [i, i + 1],
            })
            .collect()
    };
    let reach = [Restrict {
        var: 0,
        set: SetExpr::reach(0, SetExpr::Set(set), SetExpr::Set(set)),
    }];
    let part = |atoms: &[Atom], k: usize, r: &[Restrict], s: &mut BodyScratch, len: usize| match c
        .body_answer_into(&t, atoms, k, r, s, &mut vec![0; len])
    {
        Err(BodyRefusal::ScratchTooSmall { part, need, have }) => {
            assert!(have != need, "{part}: {have} of {need}");
            part
        }
        other => panic!("{other:?}"),
    };
    let mut fits = c.body_scratch(3, 2, 0, &[]);
    assert_eq!(part(&chain(4), 4, &[], &mut fits, 8), "variables");
    assert_eq!(
        part(&[chain(3), chain(2)].concat(), 3, &[], &mut fits, 6),
        "atoms"
    );
    assert_eq!(part(&chain(3), 3, &reach, &mut fits, 6), "set");
    assert_eq!(part(&chain(3), 3, &[], &mut fits, 5), "support");
    let mut elsewhere = small.body_scratch(3, 2, 0, &[]);
    assert_eq!(part(&chain(3), 3, &[], &mut elsewhere, 6), "positions");

    let mut out = c.pair_buffer().unwrap();
    let operand = out.clone();
    let over = [PresenceAtom {
        plane: &operand,
        vars: [0, 1],
    }];
    let refused = c.body_pair_into(
        &t,
        &chain(3),
        &over,
        3,
        &[],
        &[],
        [0, 2],
        &mut fits,
        &mut out,
    );
    assert_eq!(
        refused,
        Err(BodyRefusal::ScratchTooSmall {
            part: "operands",
            need: 2 * 70 * 4,
            have: 0
        })
    );
    // An answer buffer of another cube is another coordinate domain.
    let mut foreign = small.pair_buffer().unwrap();
    let refused = c.body_pair_into(
        &t,
        &chain(3),
        &[],
        3,
        &[],
        &[],
        [0, 2],
        &mut fits,
        &mut foreign,
    );
    assert_eq!(refused, Err(BodyRefusal::ForeignAnswer));
    // The same scratch still serves the body it was reserved for.
    let mut support = [0u64; 6];
    let n = c.body_answer_into(&t, &chain(3), 3, &[], &mut fits, &mut support);
    assert_eq!(n, Ok(c.body_answer(&t, &chain(3), 3).unwrap().count));
}

/// The write budget of a run is 32 KiB per tile. FAILS IF: a three-variable
/// projection over one presence operand stops fitting it at 256 positions.
/// Four variables with an operand do not fit yet: the planner holds `4^k`
/// states of 32 bytes.
#[test]
fn a_triangle_projection_with_an_operand_fits_the_write_budget() {
    let (_, c, _) = cube(256, 700, 1);
    let plane = std::mem::size_of_val(c.pair_buffer().unwrap().rows());
    let total = |k| c.body_scratch(k, 3, 1, &[]).bytes() + plane;
    assert!(total(3) <= 32 * 1024, "{} bytes", total(3));
    for k in [3, 4, 5, 8] {
        println!("k = {k}: {} bytes written at most", total(k));
    }
}

/// A star of eight variables read from its centre: with the centre bound,
/// seven leaves are independent, the most parts a walk splits into. FAILS
/// IF: the split arena is reserved for fewer.
#[test]
fn the_widest_split_fits_the_arena() {
    let (t, c, _) = cube(70, 400, 3);
    let star: Vec<Atom> = (1..8u8)
        .map(|v| Atom {
            rel: u32::from(v) % 4,
            vars: [0, v],
        })
        .collect();
    let want: Vec<bool> = (0..70)
        .map(|x| c.body_answer(&t, &star, 8).unwrap().support[0][x / 64] >> (x % 64) & 1 == 1)
        .collect();
    let got = c.body_pair(&t, &star, 8, &[], [0, 7]).unwrap();
    for (x, &w) in want.iter().enumerate() {
        assert_eq!((0..70).any(|y| got.contains(x, y)), w, "centre {x}");
    }
    assert!(want.iter().any(|&w| w) && want.iter().any(|&w| !w));
}
