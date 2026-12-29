//! IND-P09 (D-INDRA-POLYFILL-0): signed path search. Does A raise or lower D
//! along the stored edges, over which shortest length, and are both true?
//!
//! Upstream (AdaWorldAPI/indra `7ae3337`,
//! `explanation/model_checker/{model_checker,signed_graph}.py`,
//! `assemblers/indranet/net.py`): a node becomes two, `(n, +)` and `(n, -)`,
//! and every edge becomes two edges between them. A statement holds when its
//! object, under the sign the statement claims, can be reached from its
//! subject under `+`.
//!
//! Shape here: one relation per sign, each edge stored once. The answer is
//! two planes over the same positions, `raises` and `lowers`, grown together:
//! a step over a positive edge stays in its plane, a step over a negative one
//! changes planes. What a round adds is kept as that round's pair of planes,
//! so the shortest length of a path is the round that holds the pair. No
//! node is doubled, no path is built, and no number is stored for a pair.
//!
//! The native law differs from upstream in five places, each executed there:
//!
//! | question | upstream | here |
//! |---|---|---|
//! | A raises D and A lowers D | asked one at a time, both "found" | both signs, as one answer |
//! | an edge without a sign | dropped, then "no path" | connected, sign unknown |
//! | the claimed sign is unknown | asked as if positive | the signs there are |
//! | the shortest path is over the limit | `path_found = True` with no path | no path within the limit |
//! | only a direct edge, direct ones refused | the direct edge | no indirect path |
//!
//! A sixth difference is a cache: the first edge filter given to a checker
//! stays in force for every later question. Here the edges are the relation,
//! and a question reads what is stored.
//!
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Atom, Cube, PairAnswer, PresenceAtom};

const TILE: u32 = 7;

/// The relations: an edge's sign is the relation it is stored in.
const UP: u32 = 0;
const DOWN: u32 = 1;
const UNKNOWN: u32 = 2;

type Edges = Vec<(u32, u32)>;

struct Net {
    t: MapTable,
    cube: Cube,
}

fn net(nodes: u32, edges: [&Edges; 3]) -> Net {
    let ids: Vec<u64> = (0..u64::from(nodes)).collect();
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let cube = Cube::new(&t, &t.seal(), TILE, &edges.map(Vec::as_slice)).unwrap();
    Net { t, cube }
}

/// `[raises, lowers]`: row `a`, bit `d`.
type Planes = [PairAnswer; 2];

/// The pairs first reached in each round. Round `i` holds the pairs whose
/// shortest path has `i + 1` edges.
struct Rounds(Vec<Planes>);

impl Net {
    fn empty(&self) -> Planes {
        [(); 2].map(|()| self.cube.pair_buffer().unwrap())
    }

    fn stored(&self, rel: u32) -> PairAnswer {
        let edge = Atom { rel, vars: [0, 1] };
        self.cube
            .body_pair(&self.t, &[edge], 2, &[], [0, 1])
            .unwrap()
    }

    /// `from` lengthened by one edge of `rel`.
    fn step(&self, from: &PairAnswer, rel: u32) -> PairAnswer {
        let path = PresenceAtom {
            plane: from.into(),
            vars: [0, 1],
        };
        let edge = Atom { rel, vars: [1, 2] };
        self.cube
            .body_pair_over(&self.t, &[edge], &[path], 3, &[], &[], [0, 2])
            .unwrap()
    }

    /// Both planes lengthened by one edge: `+` keeps the plane, `-` changes it.
    fn lengthen(&self, from: &Planes) -> Planes {
        let mut to = self.empty();
        for (sign, plane) in from.iter().enumerate() {
            to[sign].or_assign(&self.step(plane, UP)).unwrap();
            to[1 - sign].or_assign(&self.step(plane, DOWN)).unwrap();
        }
        to
    }

    /// Every signed path of at most `limit` edges, by length.
    fn signed(&self, limit: usize) -> Rounds {
        let mut full = self.empty();
        let mut new = [self.stored(UP), self.stored(DOWN)];
        let mut rounds = Vec::new();
        while rounds.len() < limit && new.iter().any(|p| !p.is_empty()) {
            for (f, n) in full.iter_mut().zip(&new) {
                f.or_assign(n).unwrap();
            }
            let mut next = self.lengthen(&new);
            for (n, f) in next.iter_mut().zip(&full) {
                n.andnot_assign(f).unwrap();
            }
            rounds.push(std::mem::replace(&mut new, next));
        }
        Rounds(rounds)
    }

    /// Reached along any edge, whether its sign is known or not.
    fn connected(&self) -> PairAnswer {
        let mut full = self.cube.pair_buffer().unwrap();
        let mut new = self.stored(UP);
        new.or_assign(&self.stored(DOWN)).unwrap();
        new.or_assign(&self.stored(UNKNOWN)).unwrap();
        while !new.is_empty() {
            full.or_assign(&new).unwrap();
            let mut next = self.cube.pair_buffer().unwrap();
            for rel in [UP, DOWN, UNKNOWN] {
                next.or_assign(&self.step(&new, rel)).unwrap();
            }
            next.andnot_assign(&full).unwrap();
            new = next;
        }
        full
    }
}

impl Rounds {
    /// The edges on the shortest path from `a` to `d` with this sign.
    fn shortest(&self, a: u32, d: u32, sign: usize) -> Option<usize> {
        let at = |p: &Planes| p[sign].contains(a as usize, d as usize);
        self.0.iter().position(at).map(|round| round + 1)
    }

    /// `[raises, lowers]`.
    fn signs(&self, a: u32, d: u32) -> [bool; 2] {
        [0, 1].map(|s| self.shortest(a, d, s).is_some())
    }

    fn pairs(&self) -> u64 {
        self.0.iter().flatten().map(PairAnswer::pairs).sum()
    }
}

// ------------------------------------------------------------- the fixture

const A: u32 = 0;
const B: u32 = 1;
const C: u32 = 2;
const D: u32 = 3;
const E: u32 = 4;
const F: u32 = 5;
const G: u32 = 6;
const H: u32 = 7;
const I: u32 = 8;
const J: u32 = 9;
const K: u32 = 10;
const L: u32 = 11;
const M: u32 = 12;
const NODES: u32 = 13;

/// No path here has more edges than this.
const FAR: usize = 20;

/// Activations, inhibitions, and one phosphorylation, which carries no sign.
/// `A -> B` is stated twice.
fn statements() -> [Edges; 3] {
    [
        vec![
            (A, B),
            (D, E),
            (F, G),
            (J, J),
            (A, B),
            (C, K),
            (K, L),
            (L, M),
        ],
        vec![(B, C), (C, D), (A, D), (H, I), (I, H)],
        vec![(E, F)],
    ]
}

fn fixture() -> Net {
    let [up, down, unknown] = statements();
    net(NODES, [&up, &down, &unknown])
}

const RAISES: usize = 0;
const LOWERS: usize = 1;

/// Upstream's answers over all 13 x 13 x 2 questions: subject, object, sign
/// and `path_metrics[0].length`. Every question not listed answered "no".
const EXECUTED: [(u32, u32, usize, usize); 30] = [
    (A, B, RAISES, 1),
    (A, C, LOWERS, 2),
    (A, D, RAISES, 3),
    (A, D, LOWERS, 1),
    (A, E, RAISES, 4),
    (A, E, LOWERS, 2),
    (A, K, LOWERS, 3),
    (A, L, LOWERS, 4),
    (A, M, LOWERS, 5),
    (B, C, LOWERS, 1),
    (B, D, RAISES, 2),
    (B, E, RAISES, 3),
    (B, K, LOWERS, 2),
    (B, L, LOWERS, 3),
    (B, M, LOWERS, 4),
    (C, D, LOWERS, 1),
    (C, E, LOWERS, 2),
    (C, K, RAISES, 1),
    (C, L, RAISES, 2),
    (C, M, RAISES, 3),
    (D, E, RAISES, 1),
    (F, G, RAISES, 1),
    (H, H, RAISES, 2),
    (H, I, LOWERS, 1),
    (I, H, LOWERS, 1),
    (I, I, RAISES, 2),
    (J, J, RAISES, 1),
    (K, L, RAISES, 1),
    (K, M, RAISES, 2),
    (L, M, RAISES, 1),
];

#[test]
fn signs_and_shortest_lengths_match_the_executed_upstream() {
    let got = fixture().signed(FAR);
    for a in 0..NODES {
        for d in 0..NODES {
            for sign in [RAISES, LOWERS] {
                let want = EXECUTED
                    .iter()
                    .find(|&&(s, o, g, _)| (s, o, g) == (a, d, sign))
                    .map(|&(.., length)| length);
                assert_eq!(got.shortest(a, d, sign), want, "{a} -> {d}, sign {sign}");
            }
        }
    }
    assert_eq!(got.pairs(), EXECUTED.len() as u64);
}

/// Upstream finds a path for "A activates D" and one for "A inhibits D", and
/// neither answer mentions the other.
#[test]
fn both_signs_are_one_answer() {
    let got = fixture().signed(FAR);
    let mut both = Vec::new();
    for a in 0..NODES {
        for d in 0..NODES {
            if got.signs(a, d) == [true, true] {
                both.push((a, d));
            }
        }
    }
    assert_eq!(both, [(A, D), (A, E)]);
}

/// Upstream's signed graph has no `E -> F` edge, so "E activates G" is
/// answered `NO_PATHS_FOUND`, the same as for two unrelated nodes.
#[test]
fn an_edge_without_a_sign_connects_and_gives_no_sign() {
    let n = fixture();
    let (signed, any) = (n.signed(FAR), n.connected());
    for (a, d) in [(E, F), (E, G), (A, G)] {
        assert_eq!(signed.signs(a, d), [false, false]);
        assert!(any.contains(a as usize, d as usize), "{a} -> {d}");
    }
    assert!(!any.contains(G as usize, E as usize));
    assert!(!any.contains(A as usize, H as usize));
}

/// Upstream reads an `Influence` of unknown polarity as a positive one: it
/// finds `A -> B` and does not find `B -| C`.
#[test]
fn an_unknown_claim_is_answered_with_the_signs_there_are() {
    let got = fixture().signed(FAR);
    assert_eq!(got.signs(A, B), [true, false]);
    assert_eq!(got.signs(B, C), [false, true]);
}

/// Asked for "A inhibits M" within 3 or 4 edges, upstream returns
/// `path_found = True`, `MAX_PATH_LENGTH_EXCEEDED` and no path.
#[test]
fn a_path_over_the_limit_is_not_found() {
    let n = fixture();
    for limit in [3, 4] {
        assert_eq!(n.signed(limit).shortest(A, M, LOWERS), None);
    }
    for limit in [5, 6] {
        assert_eq!(n.signed(limit).shortest(A, M, LOWERS), Some(5));
    }
    // A limit cuts lengths off and changes none below it.
    let within = |limit| EXECUTED.iter().filter(|e| e.3 <= limit).count() as u64;
    for limit in 0..=6 {
        assert_eq!(n.signed(limit).pairs(), within(limit), "limit {limit}");
    }
}

/// With `allow_direct = False` upstream still returns the direct edge when
/// there is nothing else (`A -| D`, `A -> B`).
#[test]
fn a_direct_edge_is_not_an_indirect_path() {
    let n = fixture();
    let got = n.signed(FAR);
    // Two edges or more: every path found, lengthened by one edge.
    let mut indirect = n.empty();
    for round in &got.0 {
        for (all, more) in indirect.iter_mut().zip(n.lengthen(round)) {
            all.or_assign(&more).unwrap();
        }
    }
    let has = |a: u32, d: u32, sign: usize| indirect[sign].contains(a as usize, d as usize);
    assert!(!has(A, D, LOWERS) && !has(A, B, RAISES));
    // The other sign of the same pair is indirect, and a loop can be walked
    // again, so its direct edge does not hide a longer path.
    assert!(has(A, D, RAISES) && has(J, J, RAISES) && has(H, I, LOWERS));
}

/// `A -> B` is stated twice. Withdrawing one statement changes nothing;
/// withdrawing both leaves A only its direct effect on D and what follows.
/// Upstream's checker keeps the first filter it was given, so its answer to a
/// later unfiltered question is still the filtered one.
#[test]
fn a_question_reads_the_edges_that_are_stored_now() {
    let mut n = fixture();
    let before = n.signed(FAR).pairs();
    n.cube.retire_edge(&n.t, UP, A, B).unwrap();
    assert_eq!(n.signed(FAR).pairs(), before);

    n.cube.retire_edge(&n.t, UP, A, B).unwrap();
    let got = n.signed(FAR);
    assert_eq!(got.signs(A, B), [false, false]);
    assert_eq!(got.signs(A, D), [false, true]);
    assert_eq!(got.signs(A, E), [false, true]);
    assert_eq!(got.signs(A, M), [false, false]);
    assert_eq!(got.signs(B, M), [false, true]);

    n.cube.add_edge(&n.t, UP, A, B).unwrap();
    assert_eq!(n.signed(FAR).pairs(), before);
}

#[test]
fn answers_are_independent_of_statement_order() {
    let mut s = statements();
    s.iter_mut().for_each(|e| e.reverse());
    let got = net(NODES, [&s[0], &s[1], &s[2]]).signed(FAR);
    for (a, d, sign, length) in EXECUTED {
        assert_eq!(got.shortest(a, d, sign), Some(length));
    }
    assert_eq!(got.pairs(), EXECUTED.len() as u64);
}

// ---------------------------------------------------------- random networks

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n)) as u32
    }

    fn edges(&mut self, nodes: u32, count: usize) -> Edges {
        (0..count)
            .map(|_| (self.below(nodes), self.below(nodes)))
            .collect()
    }
}

/// Breadth-first search from `(a, +)`: the length at `[d][sign]`.
fn oracle(nodes: u32, up: &Edges, down: &Edges, a: u32) -> Vec<[Option<usize>; 2]> {
    let mut length = vec![[None; 2]; nodes as usize];
    let mut now = vec![(a, 0)];
    for round in 1.. {
        let mut next = Vec::new();
        for (x, sign) in now {
            for (edges, flip) in [(up, 0), (down, 1)] {
                for &(_, y) in edges.iter().filter(|e| e.0 == x) {
                    let slot = &mut length[y as usize][sign ^ flip];
                    if slot.is_none() {
                        *slot = Some(round);
                        next.push((y, sign ^ flip));
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        now = next;
    }
    length
}

/// 90 nodes need two words a row.
#[test]
fn random_networks_match_a_search_over_node_and_sign() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut both, mut only_lowers, mut longest) = (0, 0, 0);
    for (nodes, networks) in [(12, 40), (90, 3)] {
        for _ in 0..networks {
            let up = r.edges(nodes, nodes as usize * 4 / 5);
            let down = r.edges(nodes, nodes as usize * 2 / 5);
            let got = net(nodes, [&up, &down, &vec![]]).signed(usize::MAX);
            for a in 0..nodes {
                let want = oracle(nodes, &up, &down, a);
                for d in 0..nodes {
                    let is = [0, 1].map(|s| got.shortest(a, d, s));
                    assert_eq!(is, want[d as usize], "{a} -> {d} of {nodes}");
                    both += usize::from(is[0].is_some() && is[1].is_some());
                    only_lowers += usize::from(is[0].is_none() && is[1].is_some());
                    longest = longest.max(is[0].max(is[1]).unwrap_or(0));
                }
            }
        }
    }
    assert!(both > 100 && only_lowers > 100 && longest > 8, "{longest}");
}

/// Upstream's form: every node twice, every edge twice, one plain closure.
/// It gives the same answer, so the two planes lose nothing.
#[test]
fn the_doubled_graph_gives_the_same_answer() {
    let mut r = Rng(11);
    let n = 12;
    for _ in 0..40 {
        let (up, down) = (r.edges(n, 10), r.edges(n, 5));
        let mut doubled = Edges::new();
        for s in 0..2 {
            doubled.extend(up.iter().map(|&(a, b)| (a + s * n, b + s * n)));
            doubled.extend(down.iter().map(|&(a, b)| (a + s * n, b + (1 - s) * n)));
        }
        let twice = net(2 * n, [&doubled, &vec![], &vec![]]);
        let (closure, _) = twice.cube.closure(&twice.t, UP).unwrap();
        let got = net(n, [&up, &down, &vec![]]).signed(usize::MAX);
        for a in 0..n {
            for d in 0..n {
                let row = closure.rows()[a as usize];
                let want = [0, 1].map(|s| row >> (d + s * n) & 1 == 1);
                assert_eq!(got.signs(a, d), want, "{a} -> {d}");
            }
        }
    }
}
