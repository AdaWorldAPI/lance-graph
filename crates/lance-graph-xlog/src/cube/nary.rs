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
//! binary bag counts at. Another column order permutes the
//! digits of the law; no row and no lane moves, so one relation serves every
//! order.
//!
//! [`Cube::nary_groups`] is XLOG's free-join prefix probe without a stored
//! trie: one per-call permutation of row ordinals (the pointer table, never a
//! copy of a row), sorted by the address of the first `p` columns of the
//! order with `p` stable counting passes over `n + 1` offsets, the pass
//! [`Cube::materialize_rows`] uses for its join key. Rows with one prefix
//! form one contiguous bucket. It is built per call and dropped. It lists
//! every row, so it is for walking all groups, not for asking about one.
//!
//! One prefix is asked with masks, never with a list of rows:
//! [`Cube::nary_rows_at_into`] keeps, under the rows of the shorter prefix,
//! the rows holding one more bound column (one compare per row group, and
//! nothing where the shorter prefix has no row).
//! [`Cube::nary_reached_into`] and [`Cube::nary_counts_into`] read another
//! column over such a mask. The masks belong to the caller, one per depth.
//!
//! Axes (D-XLOG-NARY-2). [`Cube::add_nary_relation`] places every column in
//! the cube's one shared map, so every digit has the radix `n`, the cube's
//! positions. [`Cube::add_nary_relation_on`] places each column on its own
//! DR axis: a list of the cube's own tiles. A one-tile axis holds the tile's
//! local position and has the tile's width as its radix (64 for DR64, 256 for
//! DR256); a several-tile axis holds `ordinal · 256 + local`, the cube's wide
//! coordinate restricted to the axis, with radix `256 · tiles`. The law's
//! digit `j` then has weight `Π_{l>j} n_order[l]`. Because an axis is made
//! of the cube's own tiles, [`Cube::rebase`] and [`Cube::commit`] already
//! guard every coordinate an axis holds.
//!
//! The address law takes `k` lanes as input, so it is not a `lane_law` (which
//! is single-lane by its own text); it lives here, beside `x · n + y`.

use super::{check_out, Cube, CubeRefusal, Placing, BLOCK_POSITIONS};
use lance_graph_dt64::dr::{MapTable, TileId};
use ndarray::simd::{
    eq_u32_to_mask, eq_u32_to_mask_under, mask_scatter_or_u32, masked_group_count_u32,
};

/// An n-ary relation in a [`Cube`]; issued by [`Cube::add_nary_relation`].
pub type NaryId = u32;

/// One n-ary relation's lanes: `k` columns at one row ordinal, each a
/// coordinate in the cube's shared map.
pub(super) struct NaryRel {
    cols: Vec<Vec<u32>>,
    /// Per column, its axis: `None` for the cube's shared map, otherwise the
    /// cube tiles the column is placed on, in coordinate order, with the
    /// axis's radix (fixed: a tile's width does not change under rebase).
    axes: Vec<Option<(Vec<TileId>, usize)>>,
}

impl NaryRel {
    fn arity(&self) -> usize {
        self.cols.len()
    }

    fn rows(&self) -> usize {
        self.cols.first().map_or(0, Vec::len)
    }

    /// Each column's radix; a shared column has the cube's `n`.
    fn radix(&self, n: usize) -> Vec<usize> {
        self.axes
            .iter()
            .map(|a| a.as_ref().map_or(n, |(_, r)| *r))
            .collect()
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
    /// Each column's radix the weights were computed from; a law is read
    /// only against a relation whose radices are still these.
    radix: Vec<usize>,
}

impl CartesianLaw {
    fn new(order: &[u8], radix: &[usize]) -> Result<Self, CubeRefusal> {
        let k = radix.len();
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
        // The space holds Π n_c cells; addresses run 0 .. Π n_c, so the
        // product may be 2^64 exactly and still fit a `u64` address.
        let cells = radix
            .iter()
            .try_fold(1u128, |acc, &n| acc.checked_mul(n as u128));
        if cells.is_none_or(|c| c > 1u128 << 64) {
            return Err(CubeRefusal::AddressOverflow);
        }
        // Weights in digit order: digit j weighs the product of the radices
        // of the digits after it.
        let mut weights = vec![0u64; k];
        let mut w: u128 = 1;
        for j in (0..k).rev() {
            weights[j] = w as u64;
            w = w.saturating_mul(radix[usize::from(order[j])] as u128);
        }
        Ok(Self {
            radix: radix.to_vec(),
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
        // A p-digit prefix drops digits p.., so digit j weighs the product
        // of the radices of digits j+1 .. p: its full weight divided by the
        // weight of the last prefix digit (an exact division, the weights
        // are products of the same radices).
        let unit = self.weights[p - 1];
        let mut a: u64 = 0;
        for j in 0..p {
            let x = u64::from(coords(usize::from(self.order[j])));
            a += x * (self.weights[j] / unit);
        }
        a
    }

    /// The cell of a row whose columns hold `coords` (indexed by column), or
    /// `None` when `coords` is not one coordinate per column, each inside its
    /// column's radix: any other row has no cell here.
    pub fn address(&self, coords: &[u32]) -> Option<u64> {
        let inside = coords
            .iter()
            .zip(&self.radix)
            .all(|(&c, &n)| (c as usize) < n);
        (coords.len() == self.radix.len() && inside)
            .then(|| self.prefix_address(|c| coords[c], self.order.len()))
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
        check_row_count(rows.len())?;
        let mut cols = vec![Vec::with_capacity(rows.len()); arity];
        let wide = self
            .tiled
            .then(|| Placing::new(table, &self.frame, &self.tiles, rows.len() * arity));
        for row in rows {
            check_row(row, arity)?;
            for (c, &id) in row.iter().enumerate() {
                cols[c].push(match &wide {
                    Some(p) => p.wide(id)?,
                    None => self.coord(table, id)?,
                });
            }
        }
        let mut st = self.stats.get();
        st.nary_relations_added += 1;
        self.stats.set(st);
        self.naries.push(NaryRel {
            cols,
            axes: vec![None; arity],
        });
        Ok((self.naries.len() - 1) as NaryId)
    }

    /// Add an n-ary relation whose column `c` is placed on its own axis
    /// `axes[c]`: a non-empty list of distinct tiles of this cube (see the
    /// module docs; refused as [`CubeRefusal::NaryAxis`] otherwise). An id is
    /// placed once on its column's axis, under the cube's frame: a one-tile
    /// axis by that tile's map (an id outside it is [`CubeRefusal::Domain`]),
    /// a several-tile axis by [`MapTable::locate`] over the axis's tiles (an
    /// id held by none or by two is [`CubeRefusal::Locate`]).
    pub fn add_nary_relation_on(
        &mut self,
        table: &MapTable,
        axes: &[&[TileId]],
        rows: &[&[u32]],
    ) -> Result<NaryId, CubeRefusal> {
        let arity = axes.len();
        if arity == 0 || arity > usize::from(u8::MAX) {
            return Err(CubeRefusal::Arity {
                expected: arity,
                found: arity,
            });
        }
        let mut placed = Vec::with_capacity(arity);
        for (c, tiles) in axes.iter().enumerate() {
            let distinct = tiles
                .iter()
                .enumerate()
                .all(|(i, t)| !tiles[..i].contains(t));
            if tiles.is_empty() || !distinct || !tiles.iter().all(|t| self.tiles.contains(t)) {
                return Err(CubeRefusal::NaryAxis(c as u8));
            }
            let radix = match tiles {
                [t] => table
                    .map(&self.frame, *t)
                    .map_err(CubeRefusal::Map)?
                    .width()
                    .positions(),
                _ => BLOCK_POSITIONS * tiles.len(),
            };
            placed.push((tiles.to_vec(), radix));
        }
        check_row_count(rows.len())?;
        let mut cols = vec![Vec::with_capacity(rows.len()); arity];
        let axes: Vec<_> = placed
            .iter()
            .map(|(tiles, _)| {
                // One tile's map is asked directly; no plane for it.
                let ids = if tiles.len() == 1 { 0 } else { rows.len() };
                Placing::new(table, &self.frame, tiles, ids)
            })
            .collect();
        for row in rows {
            check_row(row, arity)?;
            for (c, &id) in row.iter().enumerate() {
                cols[c].push(self.coord_on(table, &axes[c], id)?);
            }
        }
        let mut st = self.stats.get();
        st.nary_relations_added += 1;
        self.stats.set(st);
        self.naries.push(NaryRel {
            cols,
            axes: placed.into_iter().map(Some).collect(),
        });
        Ok((self.naries.len() - 1) as NaryId)
    }

    /// An id's coordinate on an axis of the cube's tiles.
    fn coord_on(&self, table: &MapTable, axis: &Placing, id: u32) -> Result<u32, CubeRefusal> {
        if let [t] = axis.tiles {
            let l = table
                .map(&self.frame, *t)
                .map_err(CubeRefusal::Map)?
                .local(u64::from(id))
                .map_err(CubeRefusal::Domain)?;
            return Ok(u32::from(l));
        }
        axis.wide(id)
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

    /// The Cartesian address law of `rel`'s columns in `order`, each digit
    /// with its column's radix (the cube's current positions for a shared
    /// column, the axis's otherwise).
    pub fn cartesian_law(&self, rel: NaryId, order: &[u8]) -> Result<CartesianLaw, CubeRefusal> {
        CartesianLaw::new(order, &self.nary(rel)?.radix(self.n))
    }

    /// Each column's radix of `rel`.
    pub fn nary_radix(&self, rel: NaryId) -> Result<Vec<usize>, CubeRefusal> {
        Ok(self.nary(rel)?.radix(self.n))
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
        // A shared column's radix is the cube's `n`, which `rebase` and a
        // growing `commit` change: a law computed before would weigh the
        // digits by the old radix and could give two tuples one address.
        if law.radix != r.radix(self.n) {
            return Err(CubeRefusal::StaleLaw);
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
        let radix = r.radix(self.n);
        let law = CartesianLaw::new(order, &radix)?;
        if prefix == 0 || prefix > r.arity() {
            return Err(CubeRefusal::NaryPrefix(prefix));
        }
        let rows = r.rows();
        // LSD: the last prefix digit first, so the first digit ends up major.
        let mut perm: Vec<u32> = (0..rows as u32).collect();
        let mut next = vec![0u32; rows];
        let mut offsets = Vec::new();
        for j in (0..prefix).rev() {
            let c = usize::from(order[j]);
            let col = &r.cols[c];
            let n = radix[c];
            offsets.clear();
            offsets.resize(n + 1, 0u32);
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

    /// The words of a mask over `rel`'s rows, one bit per row ordinal.
    pub fn nary_row_words(&self, rel: NaryId) -> Result<usize, CubeRefusal> {
        Ok(self.nary_rows(rel)?.div_ceil(64))
    }

    /// The rows of `rel` whose column `col` holds the coordinate `at`, into
    /// `rows`, one bit per row ordinal. With `under`, only rows set there: the
    /// rows of a prefix of length `d` are the rows of its first `d - 1`
    /// columns narrowed by the last one. A coordinate no row holds, or one
    /// past the column's radix, gives no rows. Allocates nothing.
    ///
    /// # Errors
    ///
    /// A stale frame, an unknown relation or column, and
    /// [`CubeRefusal::BufferSize`] when a mask is not exactly
    /// [`Cube::nary_row_words`] long.
    pub fn nary_rows_at_into(
        &self,
        table: &MapTable,
        rel: NaryId,
        col: u8,
        at: u32,
        under: Option<&[u64]>,
        rows: &mut [u64],
    ) -> Result<(), CubeRefusal> {
        let (lane, _) = self.nary_lane(table, rel, col)?;
        check_out(rows, lane.len().div_ceil(64))?;
        match under {
            None => eq_u32_to_mask(lane, at, rows),
            Some(u) => {
                check_rows(u, lane)?;
                eq_u32_to_mask_under(lane, at, u, rows);
            }
        }
        Ok(())
    }

    /// The coordinates column `col` holds over the rows set in `rows`, into
    /// `out`, one bit per position of the column's axis. Allocates nothing.
    ///
    /// # Errors
    ///
    /// As [`Cube::nary_rows_at_into`]; `out` covers the column's radix
    /// ([`Cube::nary_radix`]).
    pub fn nary_reached_into(
        &self,
        table: &MapTable,
        rel: NaryId,
        col: u8,
        rows: &[u64],
        out: &mut [u64],
    ) -> Result<(), CubeRefusal> {
        let (lane, radix) = self.nary_lane(table, rel, col)?;
        check_rows(rows, lane)?;
        check_out(out, radix.div_ceil(64))?;
        out.fill(0);
        mask_scatter_or_u32(rows, lane, out, radix);
        Ok(())
    }

    /// How many rows set in `rows` hold each coordinate of column `col`, into
    /// `out`, one count per position of the column's axis; repeated tuples
    /// count each time. Allocates nothing.
    ///
    /// # Errors
    ///
    /// As [`Cube::nary_reached_into`].
    pub fn nary_counts_into(
        &self,
        table: &MapTable,
        rel: NaryId,
        col: u8,
        rows: &[u64],
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        let (lane, radix) = self.nary_lane(table, rel, col)?;
        check_rows(rows, lane)?;
        check_out(out, radix)?;
        out.fill(0);
        masked_group_count_u32(rows, lane, out);
        Ok(())
    }

    /// Column `col`'s lane and radix, under a current frame.
    fn nary_lane(
        &self,
        table: &MapTable,
        rel: NaryId,
        col: u8,
    ) -> Result<(&[u32], usize), CubeRefusal> {
        self.check_frame(table)?;
        let r = self.nary(rel)?;
        let c = usize::from(col);
        let (lane, axis) = r
            .cols
            .get(c)
            .zip(r.axes.get(c))
            .ok_or(CubeRefusal::NoSuchColumn(col))?;
        Ok((lane, axis.as_ref().map_or(self.n, |(_, n)| *n)))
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
        // Per column, the views of its axis in axis order: every cube tile
        // for a shared column, the axis's tiles otherwise. A coordinate is
        // `ordinal · 256 + local` over those views (a one-tile axis holds a
        // local below its width, so its ordinal is 0).
        let at = |t: &TileId| {
            let i = self
                .tiles
                .iter()
                .position(|x| x == t)
                .expect("an axis holds cube tiles");
            &views[i]
        };
        let axis_views: Vec<Vec<_>> = r
            .axes
            .iter()
            .map(|a| match a {
                None => views.iter().collect(),
                Some((tiles, _)) => tiles.iter().map(at).collect(),
            })
            .collect();
        let key = |c: usize, x: u32| {
            let x = x as usize;
            axis_views[c][x / BLOCK_POSITIONS]
                .global((x % BLOCK_POSITIONS) as u8)
                .expect("coordinate placed under this frame")
        };
        let out: Vec<Vec<u64>> = (0..r.rows())
            .map(|i| {
                r.cols
                    .iter()
                    .enumerate()
                    .map(|(c, col)| key(c, col[i]))
                    .collect()
            })
            .collect();
        let mut s = self.stats.get();
        s.rows_materialized += out.len() as u64;
        self.stats.set(s);
        Ok(out)
    }
}

/// Row ordinals are `u32` in [`NaryGroups`], so a relation holds at most
/// `u32::MAX` rows.
fn check_row_count(rows: usize) -> Result<(), CubeRefusal> {
    if rows > u32::MAX as usize {
        Err(CubeRefusal::NaryRows(rows))
    } else {
        Ok(())
    }
}

/// Refuses a mask that is not over exactly `lane`'s rows.
fn check_rows(rows: &[u64], lane: &[u32]) -> Result<(), CubeRefusal> {
    let need = lane.len().div_ceil(64);
    if rows.len() == need {
        Ok(())
    } else {
        Err(CubeRefusal::BufferSize {
            part: "rows",
            need,
            have: rows.len(),
        })
    }
}

fn check_row(row: &[u32], arity: usize) -> Result<(), CubeRefusal> {
    if row.len() == arity {
        Ok(())
    } else {
        Err(CubeRefusal::Arity {
            expected: arity,
            found: row.len(),
        })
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
            // Count for count: the bag at every cell equals the binary one.
            let mut mults = vec![0i64; n * n];
            for (&x, &y) in lanes.cols[0].iter().zip(&lanes.cols[1]) {
                mults[x as usize * n + y as usize] += 1;
            }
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

    const A: TileId = 10;
    const B: TileId = 11;
    const C: TileId = 12;

    /// Three tiles: A is DR64 (ids 1..=40), B and C are DR256 (ids
    /// 1000..1200 and 2000..2200). Every id is in exactly one tile.
    fn three_tiles() -> MapTable {
        let a: Vec<u64> = (1..=40).collect();
        let b: Vec<u64> = (1000..1200).collect();
        let c: Vec<u64> = (2000..2200).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![
                (A, Some(LocalMap::prepare(Width::W64, &a).unwrap())),
                (B, Some(LocalMap::prepare(Width::W256, &b).unwrap())),
                (C, Some(LocalMap::prepare(Width::W256, &c).unwrap())),
            ],
        );
        t
    }

    /// Rows over axes `[A]`, `[B, C]`, `[B]`, with repeats and shared prefixes.
    fn axis_rows(seed: u64) -> Vec<Vec<u32>> {
        let mut g = Lcg(seed);
        let len = 1 + g.next(80);
        (0..len)
            .map(|_| {
                let x = 1 + g.next(5);
                let y = if g.next(2) == 0 { 1000 } else { 2000 } + g.next(4);
                let z = 1000 + g.next(3);
                vec![x, y, z]
            })
            .collect()
    }

    #[test]
    fn each_column_has_its_axis_radix_and_the_law_reads_it() {
        let t = three_tiles();
        let mut cube = Cube::new_tiled(&t, &t.seal(), &[A, B, C], &[]).unwrap();
        let rows = axis_rows(1);
        let id = cube
            .add_nary_relation_on(&t, &[&[A], &[B, C], &[B]], &refs(&rows))
            .unwrap();
        // DR64 tile, two DR256 tiles, one DR256 tile.
        assert_eq!(cube.nary_radix(id).unwrap(), vec![64, 512, 256]);
        let law = cube.cartesian_law(id, &[0, 1, 2]).unwrap();
        let frame = t.seal();
        for (i, r) in rows.iter().enumerate() {
            // The oracle places each id itself, independently of the cube.
            let x = u64::from(t.map(&frame, A).unwrap().local(u64::from(r[0])).unwrap());
            let (o, l) = t.locate(&frame, &[B, C], u64::from(r[1])).unwrap();
            let y = u64::from(o) * 256 + u64::from(l);
            let z = u64::from(t.map(&frame, B).unwrap().local(u64::from(r[2])).unwrap());
            assert_eq!(
                cube.nary_address(id, &law, i).unwrap(),
                x * 512 * 256 + y * 256 + z
            );
        }
        // Another order weighs the digits by their own radices.
        let law = cube.cartesian_law(id, &[2, 0, 1]).unwrap();
        let r = &rows[0];
        let x = u64::from(t.map(&frame, A).unwrap().local(u64::from(r[0])).unwrap());
        let (o, l) = t.locate(&frame, &[B, C], u64::from(r[1])).unwrap();
        let y = u64::from(o) * 256 + u64::from(l);
        let z = u64::from(t.map(&frame, B).unwrap().local(u64::from(r[2])).unwrap());
        assert_eq!(
            cube.nary_address(id, &law, 0).unwrap(),
            z * 64 * 512 + x * 512 + y
        );
    }

    #[test]
    fn axis_buckets_and_egress_equal_the_oracle() {
        let orders: [[u8; 3]; 3] = [[0, 1, 2], [1, 2, 0], [2, 1, 0]];
        let mut multi = 0;
        for seed in 0..30 {
            let t = three_tiles();
            let mut cube = Cube::new_tiled(&t, &t.seal(), &[A, B, C], &[]).unwrap();
            let rows = axis_rows(seed);
            let id = cube
                .add_nary_relation_on(&t, &[&[A], &[B, C], &[B]], &refs(&rows))
                .unwrap();
            let want: Vec<Vec<u64>> = rows
                .iter()
                .map(|r| r.iter().map(|&x| u64::from(x)).collect())
                .collect();
            assert_eq!(cube.materialize_nary(&t, id).unwrap(), want, "seed {seed}");
            for order in &orders {
                for p in 1..=3 {
                    let mut oracle: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
                    for (i, r) in rows.iter().enumerate() {
                        let key: Vec<u32> = order[..p].iter().map(|&c| r[c as usize]).collect();
                        oracle.entry(key).or_default().push(i as u32);
                    }
                    let g = cube.nary_groups(&t, id, order, p).unwrap();
                    let mut got: Vec<Vec<u32>> = (0..g.len())
                        .map(|b| g.bucket(b).unwrap().1.to_vec())
                        .collect();
                    let mut want: Vec<Vec<u32>> = oracle.into_values().collect();
                    got.sort();
                    want.sort();
                    assert_eq!(got, want, "seed {seed} order {order:?} p {p}");
                    multi += got.iter().filter(|b| b.len() > 1).count();
                }
            }
        }
        assert!(multi > 100, "{multi}");
    }

    #[test]
    fn dr64_and_dr256_axes_give_the_same_answers() {
        // The same 40 ids on a DR64 tile and on a DR256 tile.
        let ids: Vec<u64> = (1..=40).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![
                (A, Some(LocalMap::prepare(Width::W64, &ids).unwrap())),
                (B, Some(LocalMap::prepare(Width::W256, &ids).unwrap())),
            ],
        );
        let mut g = Lcg(9);
        let rows: Vec<Vec<u32>> = (0..60)
            .map(|_| (0..3).map(|_| 1 + g.next(6)).collect())
            .collect();
        let buckets = |tile: TileId| {
            let mut cube = Cube::new(&t, &t.seal(), tile, &[]).unwrap();
            let id = cube
                .add_nary_relation_on(&t, &[&[tile], &[tile], &[tile]], &refs(&rows))
                .unwrap();
            let radix = cube.nary_radix(id).unwrap();
            let g = cube.nary_groups(&t, id, &[0, 1, 2], 2).unwrap();
            let mut b: Vec<Vec<u32>> = (0..g.len())
                .map(|x| g.bucket(x).unwrap().1.to_vec())
                .collect();
            b.sort();
            (radix, cube.nary_support(&t, id).unwrap(), b)
        };
        let (r64, s64, b64) = buckets(A);
        let (r256, s256, b256) = buckets(B);
        assert_eq!((r64, r256), (vec![64; 3], vec![256; 3]));
        assert_eq!(s64, s256);
        assert_eq!(b64, b256);
    }

    #[test]
    fn bad_axes_are_refused() {
        let t = three_tiles();
        let mut cube = Cube::new_tiled(&t, &t.seal(), &[A, B], &[]).unwrap();
        let row: &[u32] = &[1, 1000];
        assert_eq!(
            cube.add_nary_relation_on(&t, &[&[A], &[C]], &[row]),
            Err(CubeRefusal::NaryAxis(1)),
            "C is not one of the cube's tiles"
        );
        assert_eq!(
            cube.add_nary_relation_on(&t, &[&[], &[B]], &[row]),
            Err(CubeRefusal::NaryAxis(0))
        );
        assert_eq!(
            cube.add_nary_relation_on(&t, &[&[A], &[B, B]], &[row]),
            Err(CubeRefusal::NaryAxis(1))
        );
        assert!(matches!(
            cube.add_nary_relation_on(&t, &[&[A], &[A]], &[row]),
            Err(CubeRefusal::Domain(_))
        ));
        assert!(matches!(
            cube.add_nary_relation_on(&t, &[&[A, B], &[B]], &[&[2000, 1000][..]]),
            Err(CubeRefusal::Locate(_))
        ));
        assert_eq!(
            cube.add_nary_relation_on(&t, &[&[A], &[B]], &[&[1][..]]),
            Err(CubeRefusal::Arity {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn a_law_from_before_the_map_grew_is_refused() {
        // A two-id map, so the shared radix is 2.
        let small: Vec<u64> = vec![10, 11];
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(TILE, Some(LocalMap::prepare(Width::W256, &small).unwrap()))],
        );
        let before = t.seal();
        let mut cube = Cube::new(&t, &before, TILE, &[]).unwrap();
        let id = cube.add_nary_relation(&t, 2, &[&[10, 11][..]]).unwrap();
        let old = cube.cartesian_law(id, &[0, 1]).unwrap();
        assert_eq!(cube.nary_address(id, &old, 0).unwrap(), 1);
        // Grow the map to three ids; the radix becomes 3.
        let grown: Vec<u64> = vec![10, 11, 12];
        t.advance(
            2,
            2,
            vec![(TILE, Some(LocalMap::prepare(Width::W256, &grown).unwrap()))],
        );
        let after = t.seal();
        cube.rebase(&t, &after).unwrap();
        assert_eq!(cube.nary_radix(id).unwrap(), vec![3, 3]);
        assert_eq!(cube.nary_address(id, &old, 0), Err(CubeRefusal::StaleLaw));
        let new = cube.cartesian_law(id, &[0, 1]).unwrap();
        assert_eq!(cube.nary_address(id, &new, 0).unwrap(), 1);
        // A law is checked by its radices, so another relation with the same
        // radices reads under it.
        let three = cube.add_nary_relation(&t, 2, &[&[12, 10][..]]).unwrap();
        assert_eq!(cube.nary_address(three, &new, 0).unwrap(), 2 * 3);
    }

    #[test]
    fn a_row_count_past_u32_is_refused() {
        assert_eq!(check_row_count(u32::MAX as usize), Ok(()));
        assert_eq!(
            check_row_count(u32::MAX as usize + 1),
            Err(CubeRefusal::NaryRows(u32::MAX as usize + 1))
        );
    }

    #[test]
    fn a_space_past_two_to_the_sixty_four_is_refused() {
        // 256^8 = 2^64 cells fit a u64 address exactly; 257^8 does not.
        assert!(CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], &[256; 8]).is_ok());
        assert_eq!(
            CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], &[257; 8]),
            Err(CubeRefusal::AddressOverflow)
        );
        let top = CartesianLaw::new(&[0, 1, 2, 3, 4, 5, 6, 7], &[256; 8]).unwrap();
        assert_eq!(top.address(&[255; 8]), Some(u64::MAX));
    }

    /// FAILS IF: a short row, a long one or a digit past its radix gets a cell.
    #[test]
    fn a_row_outside_the_space_has_no_address() {
        let law = CartesianLaw::new(&[0, 1], &[4, 3]).unwrap();
        assert_eq!(law.address(&[1, 0]), Some(3));
        for row in [&[1][..], &[1, 0, 0], &[], &[0, 3], &[4, 0]] {
            assert_eq!(law.address(row), None, "{row:?}");
        }
    }
}
