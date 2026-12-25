//! D-VCOMP-1: is the relation still virtual BEFORE the first join?
//!
//! `virtual_composition_scaling.rs` (D-VCOMP-0) composes 32^8 walks without
//! building one, but starts from 7,168 stored member pairs that follow from
//! 256 group numbers. Here the same questions are answered by three
//! representations (see `constitution`): A stores the pairs, B stores a
//! property and coarse edges, C stores the property and declares a law.
//!
//! Existing public API only. The memory side is `virtual_constitution_memory`.

mod constitution;

use std::collections::HashSet;

use constitution::*;
use lance_graph_contract::lane_law::{LawOp, LawProgram};
use lance_graph_dt64::{BindStore, LaneRefusal};
use lance_graph_mask_risc::{
    execute_into, Foreign, GroupFold, GroupKey, Operand, Out, Planes, Program, Scratch, Terminal,
};
use lance_graph_xlog::cube::{Atom, BodyRefusal, Cube, CubeRefusal, Restrict, SetExpr};

const LAYERS: usize = 8;
const WIDTH: usize = 32;
const ALL: u64 = 1 << 40; // 32^8

fn layered() -> Members {
    Members::new(LAYERS * WIDTH, |i| ((i / WIDTH) as u32, (i % WIDTH) as u32))
}

fn next() -> LawProgram {
    LawProgram::identity(0).then(LawOp::add(1)).unwrap()
}

fn same() -> LawProgram {
    LawProgram::identity(0)
}

/// `hi -> hi + 1` in the same `lo`.
fn next_layer() -> Step<'static> {
    Step::Laws {
        hi: next(),
        lo: same(),
    }
}

fn line() -> Vec<(u32, u32)> {
    (1..LAYERS as u32).map(|g| (g - 1, g)).collect()
}

/// Representation A over the first tile of members, asked through the body
/// recipe. `start` keeps station 0 in one layer.
fn ask_a(m: &Members, rows: &[(u32, u32)], k: usize, start: u32) -> (u64, Vec<Vec<u64>>) {
    let t = table(m.len() as u32);
    let mut cube = Cube::new(&t, &t.seal(), 0, &[rows]).unwrap();
    let first: Vec<u32> = (0..m.len())
        .filter(|&i| m.is_present(i) && m.layer[i] == start)
        .map(|i| i as u32)
        .collect();
    let set = cube.add_set(&t, &first).unwrap();
    let r = [Restrict {
        var: 0,
        set: SetExpr::Set(set),
    }];
    let a = cube.body_answer_restricted(&t, &chain(k), k, &r).unwrap();
    (a.count, a.support)
}

/// B: the coarse edges come from the registered coarse class.
fn ask_b(w: &World, m: &Members, c: &Coarse, k: usize, start: usize) -> (u64, Fold) {
    let binding = bind(w, m).unwrap();
    let lent = lend(w, &binding, m).unwrap();
    let source = c.lanes();
    let cb = c.bind(w, &source);
    let step = edges(w, c, &source, &cb);
    let mut fold = Fold::new(k, LAYERS, 1, m.len());
    let n = fold.walk(&lent, &step, Some(start));
    (n, fold)
}

/// C: the step comes from two law lanes of the member binding.
fn ask_c(w: &World, m: &Members, k: usize, start: usize) -> (u64, Fold) {
    let mut binding = bind(w, m).unwrap();
    let ids = [
        binding.bind_law(LAYER, next()).unwrap(),
        binding.bind_law(TRACK, same()).unwrap(),
    ];
    let lent = lend(w, &binding, m).unwrap();
    let step = laws(w, &binding, m, ids).unwrap();
    let mut fold = Fold::new(k, LAYERS, 1, m.len());
    let n = fold.walk(&lent, &step, Some(start));
    (n, fold)
}

/// All three arms on one table; every arm must give one count and one support
/// per station.
fn agree(w: &World, m: &Members, k: usize) -> u64 {
    let coarse = Coarse::new(LAYERS as u32, &line());
    let rows = explicit(m, LAYERS, 1, &next_layer());
    let (a, support) = ask_a(m, &rows, k, 0);
    let (b, mut fb) = ask_b(w, m, &coarse, k, 0);
    let (c, mut fc) = ask_c(w, m, k, 0);
    assert_eq!((a, a), (b, c), "k {k}");
    let binding = bind(w, m).unwrap();
    let lent = lend(w, &binding, m).unwrap();
    for (t, s) in support.iter().enumerate() {
        assert_eq!(fb.member_mask(&lent, t), &s[..], "B, station {t}");
        assert_eq!(fc.member_mask(&lent, t), &s[..], "C, station {t}");
    }
    assert_eq!(coarse.cube.stats().rows_materialized, 0);
    a
}

/// FAILS IF: a property and a law (or seven coarse edges) do not answer what
/// 7,168 stored pairs answer, on count and on every station's members; or a
/// single pair test disagrees.
#[test]
fn three_representations_one_composition() {
    let (w, m) = (world(), layered());
    assert_eq!(explicit(&m, LAYERS, 1, &next_layer()).len(), 7168);
    assert_eq!(line().len(), 7);
    for k in 2..=8 {
        assert_eq!(agree(&w, &m, k), 32u64.pow(k as u32));
    }

    // Pair by pair: "a reaches b in seven steps" is one bit of a group-pair
    // question, read through both members' property.
    let rows = explicit(&m, LAYERS, 1, &next_layer());
    let t = table(256);
    let cube = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
    let pair = cube.body_pair(&t, &chain(3), 3, &[], [0, 2]).unwrap();
    let mut held = 0;
    for a in 0..256 {
        for b in 0..256 {
            let two = next().compose(next()).unwrap();
            let by_law = two.apply(m.layer[a]) == Some(m.layer[b]);
            assert_eq!(pair.contains(a, b), by_law, "({a}, {b})");
            held += u32::from(by_law);
        }
    }
    assert_eq!(held, 6 * 32 * 32);
}

/// The law's modulus is part of the relation: a ring is not a line.
///
/// FAILS IF: the last layer's successor is decided by anything but the law's
/// range.
#[test]
fn a_ring_law_is_another_relation() {
    let (w, m) = (world(), layered());
    let b = bind(&w, &m).unwrap();
    let lent = lend(&w, &b, &m).unwrap();
    let ring = Step::Laws {
        hi: LawProgram::identity(8).then(LawOp::add(1)).unwrap(),
        lo: same(),
    };
    let mut f = Fold::new(8, LAYERS, 1, m.len());
    assert_eq!(f.walk(&lent, &next_layer(), None), ALL);
    assert_eq!(f.walk(&lent, &ring, None), 8 * ALL, "eight places to start");
}

/// Registration and presence are what make a zero a value.
///
/// FAILS IF: an unregistered class is lent, a law binds to a property the
/// class did not bind, a source without a presence plane is read, or an
/// absent member (which holds 0) is counted into group 0.
#[test]
fn the_class_and_presence_are_mandatory() {
    let (w, mut m) = (world(), layered());

    let bare = World {
        store: BindStore::new(),
        ..world()
    };
    assert!(matches!(bind(&bare, &m), Err(LaneRefusal::Bind(_))));
    let mut b = bind(&w, &m).unwrap();
    assert_eq!(
        b.bind_law(9, next()),
        Err(LaneRefusal::LawSourceUnbound { from: 9 })
    );

    m.lends_presence = false;
    assert!(matches!(
        lend(&w, &b, &m),
        Err(LaneRefusal::PresenceUnbound { field: LAYER })
    ));
    m.lends_presence = true;

    // Member 100 (layer 3) leaves; its row now holds layer 0.
    m.withdraw(100);
    assert_eq!(m.layer[100], 0);
    assert_eq!(agree(&w, &m, 8), 31 * 32u64.pow(7));
    // The same bytes without their presence put it in layer 0.
    let b = bind(&w, &m).unwrap();
    let lent = lend(&w, &b, &m).unwrap();
    let ungated = Lent {
        present: &[u64::MAX; 4],
        ..lent
    };
    let mut f = Fold::new(8, LAYERS, 1, m.len());
    assert_eq!(
        f.walk(&ungated, &next_layer(), Some(0)),
        33 * 31 * 32u64.pow(6)
    );
}

/// FAILS IF: moving one member needs more than one property write in B and C,
/// a binding made before the write is still read, or the arms disagree
/// afterwards.
#[test]
fn a_property_write_moves_every_relation_of_a_member() {
    let (w, mut m) = (world(), layered());
    let before: HashSet<_> = explicit(&m, LAYERS, 1, &next_layer()).into_iter().collect();
    let old = bind(&w, &m).unwrap();

    m.set_layer(70, 5); // from layer 2

    assert!(matches!(lend(&w, &old, &m), Err(LaneRefusal::Frame(_))));
    assert_eq!(agree(&w, &m, 8), 31 * 33 * 32u64.pow(6));

    // What A has to rewrite for the same change: 64 pairs out, 64 pairs in.
    let after: HashSet<_> = explicit(&m, LAYERS, 1, &next_layer()).into_iter().collect();
    assert_eq!(before.difference(&after).count(), 64);
    assert_eq!(after.difference(&before).count(), 64);
}

/// FAILS IF: a coarse edge change needs a member pair, or B and A disagree
/// after it.
#[test]
fn a_coarse_edge_write_moves_every_pair_of_two_groups() {
    let (w, m) = (world(), layered());
    let mut c = Coarse::new(LAYERS as u32, &line());
    assert_eq!(ask_b(&w, &m, &c, 7, 0).0, 32u64.pow(7));

    // Close 3 -> 4 and open 3 -> 5: one group is skipped.
    c.cube.retire_edge(&c.table, 0, 3, 4).unwrap();
    assert_eq!(ask_b(&w, &m, &c, 7, 0).0, 0);
    c.cube.add_edge(&c.table, 0, 3, 5).unwrap();
    let (n, _) = ask_b(&w, &m, &c, 7, 0);
    assert_eq!(n, 32u64.pow(7));

    let source = c.lanes();
    let cb = c.bind(&w, &source);
    let rows = explicit(&m, LAYERS, 1, &edges(&w, &c, &source, &cb));
    assert_eq!(ask_a(&m, &rows, 7, 0).0, n);
    // A's bill for the two coarse writes.
    let old: HashSet<_> = explicit(&m, LAYERS, 1, &next_layer()).into_iter().collect();
    let new: HashSet<_> = rows.into_iter().collect();
    assert_eq!(old.symmetric_difference(&new).count(), 2 * 32 * 32);
}

/// Priority orders what a consumer is shown. It is a third reading of the
/// same relation (max, +), and never an operand of it.
///
/// FAILS IF: changing priorities changes the count or a support, does not
/// change the best walk, or the best walk is not the one the stored pairs give.
#[test]
fn priority_selects_and_the_relation_stays() {
    let (w, mut m) = (world(), layered());
    let best = |m: &Members| {
        let b = bind(&w, m).unwrap();
        let lent = lend(&w, &b, m).unwrap();
        let top = Program {
            ops: vec![],
            terminal: Terminal::GroupReduce {
                mask: Operand::Plane(0),
                key: GroupKey::Lane(LAYER.into()),
                fold: GroupFold::MaxI32(PRIORITY.into()),
            },
            scratch_slots: 0,
        };
        let mut out = [0i64; LAYERS];
        let planes = Planes {
            n_rows: lent.n,
            masks: &[lent.present],
            lanes: &lent.lanes,
        };
        let mut s = Scratch::for_program(&top, lent.n).unwrap();
        execute_into(&top, &planes, &Foreign::NONE, &mut s, Out::I64(&mut out)).unwrap();
        let mut reach = [i64::MIN; LAYERS];
        reach[0] = out[0];
        next_layer().each(LAYERS, 1, |_, s, d| reach[d] = reach[s] + out[d]);
        reach[LAYERS - 1]
    };
    // The oracle walks A's stored pairs, which are in layer order.
    let oracle = |m: &Members| {
        let mut r: Vec<i64> = m.priority.iter().map(|&p| p.into()).collect();
        for (a, b) in explicit(m, LAYERS, 1, &next_layer()) {
            let via = r[a as usize] + i64::from(m.priority[b as usize]);
            r[b as usize] = r[b as usize].max(via);
        }
        *r[224..].iter().max().unwrap()
    };

    let mut seen = Vec::new();
    for salt in [3usize, 11] {
        for i in 0..m.len() {
            m.set_priority(i, ((i * salt * 7919) % 101) as i32);
        }
        assert_eq!(agree(&w, &m, 8), ALL, "truth does not move");
        assert_eq!(best(&m), oracle(&m));
        seen.push(best(&m));
    }
    assert_ne!(seen[0], seen[1], "the selection does move");
}

/// 32 parallel tracks: D-VCOMP-0 stored 224 pairs because the layer alone
/// cannot tell them apart. The track is a second property, so they are
/// derivable too.
///
/// FAILS IF: the correlation needs stored pairs, or is lost.
#[test]
fn a_correlation_is_a_second_property() {
    let (w, m) = (world(), layered());
    let mut b = bind(&w, &m).unwrap();
    let ids = [
        b.bind_law(LAYER, next()).unwrap(),
        b.bind_law(TRACK, same()).unwrap(),
    ];
    let lent = lend(&w, &b, &m).unwrap();
    let step = laws(&w, &b, &m, ids).unwrap();
    let mut f = Fold::new(8, LAYERS * WIDTH, WIDTH, m.len());
    let rows = explicit(&m, LAYERS * WIDTH, WIDTH, &step);
    // Written by hand: a step that sent every track to track 0 would also
    // make 224 rows and 32 walks.
    let tracks: Vec<(u32, u32)> = (0..224).map(|i| (i, i + 32)).collect();
    let mut sorted = rows.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, tracks);
    assert_eq!(f.walk(&lent, &step, None), 32);
    for (hi, lo) in [(0, 0), (6, 31)] {
        let at = hi * WIDTH + lo;
        assert_eq!(f.through(hi, at, at + WIDTH), 1, "one walk per track");
    }
    assert_eq!(ask_a(&m, &rows, 8, 0).0, 32);

    // Asked by layer only, the same rows claim every combination.
    let mut by_layer = Fold::new(8, LAYERS, 1, m.len());
    assert_eq!(by_layer.walk(&lent, &next_layer(), None), ALL);
}

/// One missing pair is information no property holds.
///
/// FAILS IF: a relation that is not a union of whole group pairs is answered
/// by the law alone, or the law plus the one observed exception is not exact.
#[test]
fn an_observed_exception_is_irreducible() {
    let (w, m) = (world(), layered());
    let gone = (3 * 32 + 5u32, 4 * 32 + 9u32);
    let mut rows = explicit(&m, LAYERS, 1, &next_layer());
    rows.retain(|&r| r != gone);
    assert_eq!(rows.len(), 7167);

    // The test for "derivable": every group pair is full or empty.
    let mut block = [[0usize; LAYERS]; LAYERS];
    for &(a, b) in &rows {
        block[m.layer[a as usize] as usize][m.layer[b as usize] as usize] += 1;
    }
    let partial: Vec<_> = (0..64)
        .map(|i| (i / 8, i % 8))
        .filter(|&(s, d)| !matches!(block[s][d], 0 | 1024))
        .collect();
    assert_eq!(partial, vec![(3, 4)]);

    let truth = ask_a(&m, &rows, 8, 0).0;
    let (law, f) = ask_c(&w, &m, 8, 0);
    assert_ne!(law, truth);
    // Resident: 256 properties, one law, ONE observed row.
    assert_eq!(law - f.through_pair(3, 3, 4), truth);
    assert_eq!(truth, ALL - 32u64.pow(6));
}

/// FAILS IF: B loses a second occurrence of a coarse edge, or cannot name the
/// coarse edge a walk used; or A is thought to keep the occurrence.
#[test]
fn multiplicity_and_provenance_live_on_the_coarse_edge() {
    let (w, m) = (world(), layered());

    // Two occurrences of 3 -> 4.
    let mut twice = line();
    twice.push((3, 4));
    let c = Coarse::new(LAYERS as u32, &twice);
    assert_eq!(ask_b(&w, &m, &c, 8, 0).0, 2 * ALL);
    let source = c.lanes();
    let cb = c.bind(&w, &source);
    let rows = explicit(&m, LAYERS, 1, &edges(&w, &c, &source, &cb));
    assert_eq!(rows.len(), 7168 + 1024);
    assert_eq!(
        ask_a(&m, &rows, 8, 0).0,
        ALL,
        "A's body is Boolean per pair"
    );

    // A diamond 0 -> {1, 2} -> 3: which route is the edge's row, not a column.
    let mut d = Coarse::new(LAYERS as u32, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
    let (total, f) = ask_b(&w, &m, &d, 3, 0);
    assert_eq!(total, 2 * 32u64.pow(3));
    let by_route = [f.through(0, 0, 1), f.through(0, 0, 2)];
    assert_eq!(by_route, [32u64.pow(3); 2]);
    // What a route carries is what withdrawing it takes away.
    d.cube.retire_edge(&d.table, 0, 0, 1).unwrap();
    assert_eq!(ask_b(&w, &m, &d, 3, 0).0, total - by_route[0]);
}

/// 1,024 members in four tiles, every layer spread over all of them.
///
/// FAILS IF: B/C need one tile, the per-tile folds do not add up, or the
/// count differs from a row walk over the 114,688 pairs A would store.
#[test]
fn composition_crosses_tiles() {
    let w = world();
    let mut m = Members::new(1024, |i| ((i % LAYERS) as u32, 0));
    m.withdraw(513); // layer 1
    let b = bind(&w, &m).unwrap();
    let lent = lend(&w, &b, &m).unwrap();
    let mut f = Fold::new(8, LAYERS, 1, m.len());
    let n = f.walk(&lent, &next_layer(), Some(0));
    assert_eq!(n, 127 * 128u64.pow(7));
    assert_eq!(f.walk_by_extent(&lent, &next_layer(), Some(0), 256), n);
    assert_eq!(f.members_at(&lent, 1), 127);

    let rows = explicit(&m, LAYERS, 1, &next_layer());
    assert_eq!(rows.len(), 5 * 128 * 128 + 2 * 127 * 128);
    let mut walks: Vec<u64> = m.layer.iter().map(|&l| u64::from(l == 0)).collect();
    walks[513] = 0;
    for &(a, b) in &rows {
        walks[b as usize] += walks[a as usize]; // rows are in layer order
    }
    let last = (0..1024).filter(|&i| m.layer[i] == 7);
    assert_eq!(last.map(|i| walks[i]).sum::<u64>(), n);

    // A cannot be asked: a body reads one tile.
    use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
    let mut t = MapTable::new(1, 1);
    let tile = |k: u64| {
        let ids: Vec<u64> = (k * 256..(k + 1) * 256).collect();
        (
            k as u32,
            Some(LocalMap::prepare(Width::W256, &ids).unwrap()),
        )
    };
    t.advance(1, 1, (0..4).map(tile).collect());
    let cube = Cube::new_tiled(&t, &t.seal(), &[0, 1, 2, 3], &[&rows]).unwrap();
    assert_eq!(
        cube.body_answer(&t, &chain(8), 8),
        Err(BodyRefusal::Cube(CubeRefusal::Tiled))
    );
}

/// B through the body recipe as it is: membership is a relation
/// `IN(member, group)`, so a station costs two variables.
///
/// FAILS IF: the recipe cannot read B, or its eight variables hold more than
/// four stations.
#[test]
fn the_body_recipe_reads_membership_with_half_its_variables() {
    const W: u32 = 31; // 8 * 31 members and 8 groups fill the tile
    let group = |g: u32| 8 * W + g;
    let member: Vec<(u32, u32)> = (0..8 * W).map(|i| (i, group(i / W))).collect();
    let coarse: Vec<(u32, u32)> = (1..8).map(|g| (group(g - 1), group(g))).collect();
    let t = table(256);
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&member, &coarse]).unwrap();
    let first = cube.add_set(&t, &[group(0)]).unwrap();
    let body = |k: u8| {
        let mut b: Vec<Atom> = (0..k)
            .map(|v| Atom {
                rel: 0,
                vars: [v, k + v],
            })
            .collect();
        b.extend((1..k).map(|v| Atom {
            rel: 1,
            vars: [k + v - 1, k + v],
        }));
        b
    };
    let ask = |k: u8| {
        let r = [Restrict {
            var: k,
            set: SetExpr::Set(first),
        }];
        cube.body_answer_restricted(&t, &body(k), usize::from(2 * k), &r)
    };
    assert_eq!(ask(4).unwrap().count, u64::from(W).pow(4));
    assert_eq!(member.len() + coarse.len(), 255, "against 6,727 pairs");
    assert_eq!(ask(5), Err(BodyRefusal::Arity(10)));
}

/// The body planner keeps `4^k` states, one per `(unbound, bound)` pair. This
/// replays its recursion (`Plan::optimize` / `Plan::components` in
/// `cube/body.rs`) and asks which states exist and whether `bound` says
/// anything `unbound` does not.
///
/// The step and cost of a state read `bound` only through bound NEIGHBOURS of
/// the unbound variables. If every outside neighbour is always bound, the
/// unbound set alone fixes both, and `2^k` entries hold every plan.
///
/// FAILS IF: some state has an unbound neighbour outside its unbound set, for
/// any graph of up to five variables or any of the eight-variable shapes.
#[test]
fn the_planner_needs_two_to_the_k_states_not_four() {
    fn components(nbr: &[u8], rem: u8) -> Vec<u8> {
        let (mut left, mut out) = (rem, vec![]);
        while left != 0 {
            let mut comp = left.isolate_lowest_one();
            loop {
                let grow = (0..8)
                    .filter(|v| comp >> v & 1 == 1)
                    .fold(comp, |g, v| g | nbr[v] & rem);
                if grow == comp {
                    break;
                }
                comp = grow;
            }
            out.push(comp);
            left &= !comp;
        }
        out
    }
    fn visit(nbr: &[u8], rem: u8, bound: u8, seen: &mut HashSet<(u8, u8)>) {
        if !seen.insert((rem, bound)) {
            return;
        }
        let outside = (0..8)
            .filter(|v| rem >> v & 1 == 1)
            .fold(0, |g, v| g | nbr[v])
            & !rem;
        assert_eq!(outside & !bound, 0, "rem {rem:08b} bound {bound:08b}");
        if rem.count_ones() == 1 {
            return;
        }
        let comps = components(nbr, rem);
        if comps.len() > 1 {
            comps.iter().for_each(|&c| visit(nbr, c, bound, seen));
        } else {
            for v in (0..8).filter(|v| rem >> v & 1 == 1) {
                visit(nbr, rem & !(1 << v), bound | 1 << v, seen);
            }
        }
    }
    let ask = |edges: &[(usize, usize)], k: usize| {
        let mut nbr = [0u8; 8];
        for &(a, b) in edges {
            nbr[a] |= 1 << b;
            nbr[b] |= 1 << a;
        }
        let mut seen = HashSet::new();
        visit(&nbr, ((1u16 << k) - 1) as u8, 0, &mut seen);
        let unbound: HashSet<u8> = seen.iter().map(|s| s.0).collect();
        (seen.len(), unbound.len())
    };

    for k in 1..=5usize {
        let pairs: Vec<(usize, usize)> = (0..k)
            .flat_map(|a| (a + 1..k).map(move |b| (a, b)))
            .collect();
        for g in 0..1usize << pairs.len() {
            let e: Vec<_> = (0..pairs.len())
                .filter(|i| g >> i & 1 == 1)
                .map(|i| pairs[i])
                .collect();
            ask(&e, k);
        }
    }
    let chain: Vec<_> = (1..8).map(|v| (v - 1, v)).collect();
    let mut ring = chain.clone();
    ring.push((7, 0));
    let star: Vec<_> = (1..8).map(|v| (0, v)).collect();
    let clique: Vec<_> = (0..8)
        .flat_map(|a| (a + 1..8).map(move |b| (a, b)))
        .collect();
    for (name, e) in [
        ("chain", chain),
        ("ring", ring),
        ("star", star),
        ("clique", clique),
    ] {
        let (states, unbound) = ask(&e, 8);
        println!("{name:6}: 65536 kept, {states} reached, {unbound} distinct unbound sets");
    }
}

/// B's step, read through the registered coarse class.
fn edges<'a>(
    w: &World,
    c: &'a Coarse,
    source: &'a lance_graph_xlog::cube::CubeLanes<'_>,
    binding: &lance_graph_dt64::LaneBinding,
) -> Step<'a> {
    let (mut src, mut dst, mut live): (&[u32], &[u32], &[u64]) = (&[], &[], &[]);
    for item in binding
        .borrow_all_present_bound(&w.store, c.table.frames(), source)
        .unwrap()
    {
        let (field, lane, plane) = item.unwrap();
        let lance_graph_mask_risc::LaneRef::U32(l) = lane else {
            panic!("a relation lane is u32")
        };
        if field == 0 {
            src = l;
        } else {
            dst = l;
        }
        live = plane;
    }
    Step::Edges { src, dst, live }
}
