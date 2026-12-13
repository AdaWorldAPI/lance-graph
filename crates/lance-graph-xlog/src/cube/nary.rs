//! n-ary relations in the cube (D-XLOG-NARY-1, plan
//! `xlog-nary-dr-presence-v1.md` §3).
//!
//! An n-ary relation of arity `k` is `k` key lanes read at one row ordinal:
//! row `i` is `cols[0][i] … cols[k-1][i]`, each a coordinate of the cube's one
//! shared map, placed once at intake exactly as a binary relation's ids are.
//! A repeated tuple stays a second row, so the relation is a bag.
//!
//! Nothing else is stored. A row's cell over the Cartesian space of its
//! columns is a law, never a table: [`CartesianLaw::address`] is the
//! mixed-radix sum `Σ x_j · n^(k-1-j)` over the columns in a chosen order. At
//! `k = 2` in the order `[0, 1]` it is the cube's `x · n + y`, the address the
//! binary bag (`mults`) already counts at. Another column order permutes the
//! digits of the law; no row and no lane moves, so one relation serves every
//! order.
//!
//! [`Cube::nary_groups`] is XLOG's free-join prefix probe without a stored
//! trie: one per-call permutation of row ordinals (the pointer table, never a
//! copy of a row), sorted by the address of the first `p` columns of the
//! order with `p` stable counting passes over `n + 1` offsets, the pass
//! [`Cube::materialize_rows`] uses for its join key. Rows with one prefix
//! form one contiguous bucket. It is built per call and dropped.
//!
//! Scope of this step: every column is placed in the cube's one shared map,
//! so every digit has the same radix `n` (the cube's positions). Placing each
//! column on its own DR axis, DR64 or DR256, changes only the radix per digit
//! and is a later step of the plan.
//!
//! The address law takes `k` lanes as input, so it is not a `lane_law` (which
//! is single-lane by its own text); it lives here, beside `x · n + y`.

use super::{Cube, CubeRefusal, BLOCK_POSITIONS};
use lance_graph_dt64::dr::MapTable;

/// An n-ary relation in a [`Cube`]; issued by [`Cube::add_nary_relation`].
pub type NaryId = u32;

/// One n-ary relation's lanes: `k` columns at one row ordinal, each a
/// coordinate in the cube's shared map.
pub(super) struct NaryRel {
    cols: Vec<Vec<u32>>,
}

impl NaryRel {
    fn arity(&self) -> usize {
        self.cols.len()
    }

    fn rows(&self) -> usize {
        self.cols.first().map_or(0, Vec::len)
    }
}

/// The Cartesian address law of one relation's columns in one order: digit
/// `j` is column `order[j]`, weighted `n^(k-1-j)`. Built by
/// [`Cube::cartesian_law`], which refuses an order that is not a permutation
/// of the columns and a space of more than `2^64` cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CartesianLaw {
    order: Vec<u8>,
    weights: Vec<u64>,
}

impl CartesianLaw {
    fn new(order: &[u8], k: usize, n: usize) -> Result<Self, CubeRefusal> {
        let mut seen = vec![false; k];
        if order.len() != k {
            return Err(CubeRefusal::NaryOrder);
        }
        for &c in order {
            match seen.get_mut(usize::from(c)) {
                Some(s) if !*s => *s = true,
                _ => return Err(CubeRefusal::NaryOrder),
            }
        }
        let n = n as u128;
        // The space holds n^k cells; addresses run 0 .. n^k, so n^k may be
        // 2^64 exactly and still fit a `u64` address.
        let cells = (0..k).try_fold(1u128, |acc, _| acc.checked_mul(n));
        if cells.is_none_or(|c| c > 1u128 << 64) {
            return Err(CubeRefusal::AddressOverflow);
        }
        let mut weights = vec![0u64; k];
        let mut w: u128 = 1;
        for j in (0..k).rev() {
            weights[j] = w as u64;
            w = w.saturating_mul(n);
        }
        Ok(Self {
            order: order.to_vec(),
            weights,
        })
    }

    /// The digit order: digit `j` reads column `order()[j]`.
    pub fn order(&self) -> &[u8] {
        &self.order
    }

    /// The address of the first `p` digits of a row whose columns hold
    /// `coords` (indexed by column, not by digit), as a number of `p` digits.
    fn prefix_address(&self, coords: impl Fn(usize) -> u32, p: usize) -> u64 {
        let k = self.order.len();
        let mut a: u64 = 0;
        for j in 0..p {
            let x = u64::from(coords(usize::from(self.order[j])));
            a += x * self.weights[k - p + j];
        }
        a
    }

    /// The cell of a row whose columns hold `coords` (indexed by column).
    /// Every coordinate is below `n`, so the sum never exceeds `n^k - 1`.
    pub fn address(&self, coords: &[u32]) -> u64 {
        self.prefix_address(|c| coords[c], self.order.len())
    }
}

/// The rows of one relation grouped by the address of a prefix of a column
/// order: `perm` holds row ordinals sorted by prefix address (stable, so rows
/// keep their intake order inside a bucket) and `starts[b] .. starts[b + 1]`
/// is bucket `b`. Built per call by [`Cube::nary_groups`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NaryGroups {
    law: CartesianLaw,
    prefix: usize,
    perm: Vec<u32>,
    starts: Vec<u32>,
    keys: Vec<u64>,
}

impl NaryGroups {
    /// How many distinct prefixes the relation holds.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether the relation holds no row.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The prefix length the rows are grouped by.
    pub fn prefix(&self) -> usize {
        self.prefix
    }

    /// The law the prefix addresses are taken under.
    pub fn law(&self) -> &CartesianLaw {
        &self.law
    }

    /// Bucket `b`: its prefix address and its row ordinals.
    pub fn bucket(&self, b: usize) -> Option<(u64, &[u32])> {
        let (s, e) = (*self.starts.get(b)?, *self.starts.get(b + 1)?);
        Some((self.keys[b], &self.perm[s as usize..e as usize]))
    }

    /// The row ordinals whose prefix has address `key`; empty when none.
    pub fn rows_at(&self, key: u64) -> &[u32] {
        match self.keys.binary_search(&key) {
            Ok(b) => self.bucket(b).map_or(&[], |(_, r)| r),
            Err(_) => &[],
        }
    }
}

impl Cube {
    /// Add an n-ary relation under the cube's frame. Every row must have
    /// `arity` ids (refused as [`CubeRefusal::Arity`]); each id is placed once
    /// in the shared map ([`Cube::coord`]: the local position, or the wide
    /// coordinate on a tiled cube) and an id outside it is refused. Rows keep
    /// their order and their repeats.
    pub fn add_nary_relation(
        &mut self,
        table: &MapTable,
        arity: usize,
        rows: &[&[u32]],
    ) -> Result<NaryId, CubeRefusal> {
        if arity == 0 || arity > usize::from(u8::MAX) {
            return Err(CubeRefusal::Arity {
                expected: arity,
                found: arity,
            });
        }
        let mut cols = vec![Vec::with_capacity(rows.len()); arity];
        for row in rows {
            if row.len() != arity {
                return Err(CubeRefusal::Arity {
                    expected: arity,
                    found: row.len(),
                });
            }
            for (c, &id) in row.iter().enumerate() {
                cols[c].push(self.coord(table, id)?);
            }
        }
        self.naries.push(NaryRel { cols });
        Ok((self.naries.len() - 1) as NaryId)
    }

    fn nary(&self, rel: NaryId) -> Result<&NaryRel, CubeRefusal> {
        self.naries
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownNary(rel))
    }

    /// The arity of n-ary relation `rel`.
    pub fn nary_arity(&self, rel: NaryId) -> Result<usize, CubeRefusal> {
        Ok(self.nary(rel)?.arity())
    }

    /// The number of rows of `rel`, repeats counted: the bag's size.
    pub fn nary_rows(&self, rel: NaryId) -> Result<usize, CubeRefusal> {
        Ok(self.nary(rel)?.rows())
    }

    /// The Cartesian address law of `rel`'s columns in `order` over the
    /// cube's current positions.
    pub fn cartesian_law(&self, rel: NaryId, order: &[u8]) -> Result<CartesianLaw, CubeRefusal> {
        CartesianLaw::new(order, self.nary(rel)?.arity(), self.n)
    }

    /// The cell of row `row` of `rel` under `law`.
    pub fn nary_address(
        &self,
        rel: NaryId,
        law: &CartesianLaw,
        row: usize,
    ) -> Result<u64, CubeRefusal> {
        let r = self.nary(rel)?;
        if law.order.len() != r.arity() {
            return Err(CubeRefusal::NaryOrder);
        }
        if row >= r.rows() {
            return Err(CubeRefusal::NoSuchRow(row));
        }
        Ok(law.prefix_address(|c| r.cols[c][row], r.arity()))
    }

    /// Group `rel`'s rows by the address of the first `prefix` columns of
    /// `order` (see the module docs). `prefix` is `1 ..= arity`; the full
    /// arity groups equal tuples, so the bucket count is the relation's
    /// support and a bucket's length is a tuple's multiplicity.
    pub fn nary_groups(
        &self,
        table: &MapTable,
        rel: NaryId,
        order: &[u8],
        prefix: usize,
    ) -> Result<NaryGroups, CubeRefusal> {
        self.check_frame(table)?;
        let r = self.nary(rel)?;
        let law = CartesianLaw::new(order, r.arity(), self.n)?;
        if prefix == 0 || prefix > r.arity() {
            return Err(CubeRefusal::NaryPrefix(prefix));
        }
        let rows = r.rows();
        let n = self.n;
        // LSD: the last prefix digit first, so the first digit ends up major.
        let mut perm: Vec<u32> = (0..rows as u32).collect();
        let mut next = vec![0u32; rows];
        let mut offsets = vec![0u32; n + 1];
        for j in (0..prefix).rev() {
            let col = &r.cols[usize::from(order[j])];
            offsets.iter_mut().for_each(|o| *o = 0);
            for &i in &perm {
                offsets[col[i as usize] as usize + 1] += 1;
            }
            for x in 0..n {
                offsets[x + 1] += offsets[x];
            }
            for &i in &perm {
                let x = col[i as usize] as usize;
                next[offsets[x] as usize] = i;
                offsets[x] += 1;
            }
            std::mem::swap(&mut perm, &mut next);
        }
        let mut starts = Vec::new();
        let mut keys = Vec::new();
        for (at, &i) in perm.iter().enumerate() {
            let key = law.prefix_address(|c| r.cols[c][i as usize], prefix);
            if keys.last() != Some(&key) {
                keys.push(key);
                starts.push(at as u32);
            }
        }
        starts.push(rows as u32);
        Ok(NaryGroups {
            law,
            prefix,
            perm,
            starts,
            keys,
        })
    }

    /// The distinct tuples of `rel`: the set the bag supports.
    pub fn nary_support(&self, table: &MapTable, rel: NaryId) -> Result<usize, CubeRefusal> {
        let k = self.nary_arity(rel)?;
        let order: Vec<u8> = (0..k as u8).collect();
        Ok(self.nary_groups(table, rel, &order, k)?.len())
    }

    /// Decode `rel`'s rows to global ids, in row order with repeats: egress
    /// only, the one place an n-ary row is built.
    pub fn materialize_nary(
        &self,
        table: &MapTable,
        rel: NaryId,
    ) -> Result<Vec<Vec<u64>>, CubeRefusal> {
        self.check_frame(table)?;
        let views = self.views_under(table, &self.frame)?;
        let r = self.nary(rel)?;
        let key = |x: u32| {
            let x = x as usize;
            views[x / BLOCK_POSITIONS]
                .global((x % BLOCK_POSITIONS) as u8)
                .expect("coordinate placed under this frame")
        };
        let out: Vec<Vec<u64>> = (0..r.rows())
            .map(|i| r.cols.iter().map(|c| key(c[i])).collect())
            .collect();
        let mut s = self.stats.get();
        s.rows_materialized += out.len() as u64;
        self.stats.set(s);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_graph_dt64::dr::{LocalMap, TileId, Width};
    use std::collections::BTreeMap;

    const TILE: TileId = 2;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % u64::from(n)) as u32
        }
    }

    fn table(ids: impl Iterator<Item = u32>) -> MapTable {
        let mut ids: Vec<u64> = ids.map(u64::from).collect();
        ids.sort_unstable();
        ids.dedup();
        let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(TILE, Some(map))]);
        t
    }

    /// A bag of `len` rows of `k` scattered ids over a small domain, so rows
    /// repeat and prefixes collide.
    fn bag(seed: u64, k: usize) -> Vec<Vec<u32>> {
        let mut g = Lcg(seed);
        let dom = 2 + g.next(9);
        let len = 1 + g.next(60);
        (0..len)
            .map(|_| (0..k).map(|_| 7_919 * (1 + g.next(dom))).collect())
            .collect()
    }

    fn refs(rows: &[Vec<u32>]) -> Vec<&[u32]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn at_arity_two_the_law_is_the_binary_bag_address() {
        for seed in 0..40 {
            let rows = bag(seed, 2);
            let pairs: Vec<(u32, u32)> = rows.iter().map(|r| (r[0], r[1])).collect();
            let t = table(rows.iter().flatten().copied());
            let mut cube = Cube::new(&t, &t.seal(), TILE, &[&pairs]).unwrap();
            let id = cube.add_nary_relation(&t, 2, &refs(&rows)).unwrap();
            let law = cube.cartesian_law(id, &[0, 1]).unwrap();
            let n = cube.n;
            let lanes = &cube.rels[0];
            for i in 0..rows.len() {
                let xy = u64::from(lanes.cols[0][i]) * n as u64 + u64::from(lanes.cols[1][i]);
                assert_eq!(
                    cube.nary_address(id, &law, i).unwrap(),
                    xy,
                    "seed {seed} row {i}"
                );
            }
            // Count for count: the bag at every cell equals `mults`.
            let mults = cube.mults(0).unwrap().to_vec();
            let groups = cube.nary_groups(&t, id, &[0, 1], 2).unwrap();
            let mut seen = 0;
            for b in 0..groups.len() {
                let (key, rs) = groups.bucket(b).unwrap();
                assert_eq!(mults[key as usize], rs.len() as i64, "seed {seed}");
                seen += rs.len();
            }
            assert_eq!(seen, rows.len());
            let nonzero = mults.iter().filter(|&&m| m != 0).count();
            assert_eq!(groups.len(), nonzero, "seed {seed}");
        }
    }

    #[test]
    fn a_ternary_relation_keeps_the_correlation_per_column_supports_lose() {
        // P2 §2: two tri witnesses, (0,1,2) and (3,4,5). The product of the
        // three column supports claims 2·2·2 = 8.
        let rows = vec![vec![10u32, 11, 12], vec![13, 14, 15]];
        let t = table(rows.iter().flatten().copied());
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 3, &refs(&rows)).unwrap();
        assert_eq!(cube.nary_support(&t, id).unwrap(), 2);
        let per_col: usize = (0..3u8)
            .map(|c| {
                cube.nary_groups(&t, id, &[c, (c + 1) % 3, (c + 2) % 3], 1)
                    .unwrap()
                    .len()
            })
            .product();
        assert_eq!(per_col, 8);
    }

    #[test]
    fn a_repeated_tuple_counts_twice_and_supports_once() {
        let rows = vec![vec![5u32, 6, 7], vec![5, 6, 7], vec![5, 6, 8]];
        let t = table(rows.iter().flatten().copied());
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 3, &refs(&rows)).unwrap();
        assert_eq!(cube.nary_rows(id).unwrap(), 3);
        assert_eq!(cube.nary_support(&t, id).unwrap(), 2);
        let g = cube.nary_groups(&t, id, &[0, 1, 2], 3).unwrap();
        let law = g.law().clone();
        let a = cube.nary_address(id, &law, 0).unwrap();
        assert_eq!(g.rows_at(a), &[0, 1]);
    }

    /// The prefix buckets against an oracle over the input rows themselves:
    /// for every column order and prefix length, a bucket holds exactly the
    /// row ordinals whose leading columns (in that order) agree.
    #[test]
    fn prefix_buckets_equal_the_oracle_in_every_order() {
        let orders: [[u8; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut multi_row_buckets = 0;
        for seed in 0..30 {
            let rows = bag(seed, 3);
            let t = table(rows.iter().flatten().copied());
            let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
            let id = cube.add_nary_relation(&t, 3, &refs(&rows)).unwrap();
            for order in &orders {
                for p in 1..=3 {
                    let mut oracle: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
                    for (i, r) in rows.iter().enumerate() {
                        let key: Vec<u32> = order[..p].iter().map(|&c| r[c as usize]).collect();
                        oracle.entry(key).or_default().push(i as u32);
                    }
                    let g = cube.nary_groups(&t, id, order, p).unwrap();
                    assert_eq!(g.len(), oracle.len(), "seed {seed} order {order:?} p {p}");
                    let mut got: Vec<Vec<u32>> = (0..g.len())
                        .map(|b| g.bucket(b).unwrap().1.to_vec())
                        .collect();
                    let mut want: Vec<Vec<u32>> = oracle.into_values().collect();
                    got.sort();
                    want.sort();
                    assert_eq!(got, want, "seed {seed} order {order:?} p {p}");
                    multi_row_buckets += got.iter().filter(|b| b.len() > 1).count();
                }
            }
        }
        // Anti-vacuity: buckets actually group several rows.
        assert!(multi_row_buckets > 100, "{multi_row_buckets}");
    }

    #[test]
    fn two_orders_read_one_relation_without_a_second_lane() {
        let rows = bag(7, 3);
        let t = table(rows.iter().flatten().copied());
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 3, &refs(&rows)).unwrap();
        let lanes_before = cube.naries.len();
        let a = cube.nary_groups(&t, id, &[0, 1, 2], 3).unwrap();
        let b = cube.nary_groups(&t, id, &[2, 0, 1], 3).unwrap();
        assert_eq!(a.len(), b.len(), "same support in both orders");
        assert_eq!(cube.naries.len(), lanes_before, "no relation was added");
        let mut ra: Vec<usize> = (0..a.len()).map(|x| a.bucket(x).unwrap().1.len()).collect();
        let mut rb: Vec<usize> = (0..b.len()).map(|x| b.bucket(x).unwrap().1.len()).collect();
        ra.sort_unstable();
        rb.sort_unstable();
        assert_eq!(ra, rb, "same multiplicities in both orders");
        // The digit order is honoured: a non-identity order changes some
        // address, or the law ignored the order.
        let la = cube.cartesian_law(id, &[0, 1, 2]).unwrap();
        let lb = cube.cartesian_law(id, &[2, 0, 1]).unwrap();
        assert!((0..rows.len()).any(|i| {
            cube.nary_address(id, &la, i).unwrap() != cube.nary_address(id, &lb, i).unwrap()
        }));
    }

    #[test]
    fn egress_decodes_rows_in_order_with_repeats() {
        let rows = bag(3, 4);
        let t = table(rows.iter().flatten().copied());
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 4, &refs(&rows)).unwrap();
        let want: Vec<Vec<u64>> = rows
            .iter()
            .map(|r| r.iter().map(|&x| u64::from(x)).collect())
            .collect();
        assert_eq!(cube.materialize_nary(&t, id).unwrap(), want);
    }

    #[test]
    fn bad_shapes_are_refused() {
        let rows = vec![vec![1u32, 2, 3]];
        let t = table([1, 2, 3, 4].into_iter());
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 3, &refs(&rows)).unwrap();
        assert_eq!(
            cube.add_nary_relation(&t, 3, &[&[1, 2][..]]),
            Err(CubeRefusal::Arity {
                expected: 3,
                found: 2
            })
        );
        assert!(matches!(
            cube.add_nary_relation(&t, 2, &[&[1, 99][..]]),
            Err(CubeRefusal::Domain(_))
        ));
        assert_eq!(
            cube.cartesian_law(id, &[0, 0, 1]),
            Err(CubeRefusal::NaryOrder)
        );
        assert_eq!(cube.cartesian_law(id, &[0, 1]), Err(CubeRefusal::NaryOrder));
        assert_eq!(
            cube.cartesian_law(id, &[0, 1, 3]),
            Err(CubeRefusal::NaryOrder)
        );
        assert_eq!(
            cube.nary_groups(&t, id, &[0, 1, 2], 0),
            Err(CubeRefusal::NaryPrefix(0))
        );
        assert_eq!(cube.nary_arity(9), Err(CubeRefusal::UnknownNary(9)));
    }

    #[test]
    fn a_space_past_two_to_the_sixty_four_is_refused() {
        // 256^8 = 2^64 cells fit a u64 address exactly; 257^8 does not.
        assert!(CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], 8, 256).is_ok());
        assert_eq!(
            CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], 8, 257),
            Err(CubeRefusal::AddressOverflow)
        );
        let top = CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], 8, 256).unwrap();
        assert_eq!(top.address(&[255; 8]), u64::MAX);
    }
}
