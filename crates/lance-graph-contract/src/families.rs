//! # families: which things of a graph belong together
//!
//! Those that are tied to each other more than chance would have it: multi-level **Louvain** modularity (Blondel et al.
//! 2008), each level made of the families of the one before. [`connected`] then takes families apart that do not hang
//! together, which is what Leiden guarantees over Louvain.
//!
//! The things are numbers, `0..n`, and a graph is the ties of each. The same graph always gives the same families: things
//! are gone through in their order, and of families that are equally good the one with the smaller number wins.
//!
//! A family is a way to look at a graph, never an address. It changes when a tie is added; where a thing is found does
//! not.
//!
//! ```
//! use lance_graph_contract::families::detect;
//!
//! // Two triangles and one tie between them.
//! let ties = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3)];
//! let mut graph = vec![Vec::new(); 6];
//! for (a, b) in ties {
//!     graph[a].push((b, 1.0));
//!     graph[b].push((a, 1.0));
//! }
//! let found = detect(graph);
//! assert_eq!(found.levels.last().unwrap(), &[0, 0, 0, 1, 1, 1]);
//! assert!(found.modularity > 0.3);
//! ```

/// The ties of each thing: to whom and how strong. Every tie stands at both of its ends, and none leads to itself.
pub type Ties = Vec<Vec<(usize, f64)>>;

/// What [`detect`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Families {
    /// For each level, the finest first, the family of each thing. Whoever is in one family is so on every coarser level
    /// as well. The last level may say the same as the one before.
    pub levels: Vec<Vec<u32>>,
    /// How much more is tied within the families of the last level than chance would have it, `-0.5..=1`.
    pub modularity: f64,
}

/// A graph on the way: `own` is what is tied within a thing that is a family by now.
struct Graph {
    ties: Ties,
    own: Vec<f64>,
    degree: Vec<f64>,
    /// All degrees together, twice the strength of all ties.
    twice: f64,
}

impl Graph {
    fn new(ties: Ties, own: Vec<f64>) -> Self {
        let others = |(u, t): (usize, &Vec<(usize, f64)>)| {
            t.iter()
                .filter(|(v, _)| *v != u)
                .fold(0.0, |d, (_, w)| d + w)
        };
        let degree: Vec<f64> = ties
            .iter()
            .enumerate()
            .map(others)
            .zip(&own)
            .map(|(d, own)| d + 2.0 * own)
            .collect();
        let twice = degree.iter().sum();
        Self {
            ties,
            own,
            degree,
            twice,
        }
    }

    /// Everybody moves to the family of a neighbour where they add most, until nobody wants to.
    fn moves(&self) -> Vec<usize> {
        let n = self.ties.len();
        let mut family: Vec<usize> = (0..n).collect();
        if self.twice <= 0.0 {
            return family;
        }
        let m = self.twice / 2.0;
        let square = 2.0 * m * m;
        let mut degrees = self.degree.clone();
        let mut near = Vec::new();
        for _ in 0..100 {
            let mut moved = false;
            for u in 0..n {
                let (from, degree) = (family[u], self.degree[u]);
                near.clear();
                near.extend(
                    self.ties[u]
                        .iter()
                        .filter(|(v, _)| *v != u)
                        .map(|(v, w)| (family[*v], *w)),
                );
                sum_up(&mut near);
                degrees[from] -= degree;
                let gain = |to: usize, within: f64| within / m - degree * degrees[to] / square;
                let within = near
                    .iter()
                    .find(|(f, _)| *f == from)
                    .map_or(0.0, |(_, w)| *w);
                let mut best = (from, gain(from, within));
                for (to, within) in &near {
                    let g = gain(*to, *within);
                    if g > best.1 + 1e-12 {
                        best = (*to, g);
                    }
                }
                degrees[best.0] += degree;
                moved |= best.0 != from;
                family[u] = best.0;
            }
            if !moved {
                break;
            }
        }
        in_order(&mut family);
        family
    }

    /// The graph of these families.
    fn of(&self, family: &[usize]) -> Self {
        let mut ties = vec![Vec::new(); count(family)];
        let mut own = vec![0.0; ties.len()];
        for (u, t) in self.ties.iter().enumerate() {
            let here = family[u];
            own[here] += self.own[u];
            for (v, w) in t.iter().filter(|(v, _)| *v != u) {
                if family[*v] == here {
                    own[here] += w / 2.0;
                } else {
                    ties[here].push((family[*v], *w));
                }
            }
        }
        ties.iter_mut().for_each(sum_up);
        Self::new(ties, own)
    }

    fn modularity(&self, family: &[usize]) -> f64 {
        if self.twice <= 0.0 {
            return 0.0;
        }
        let mut of = vec![(0.0, 0.0); count(family)];
        for (u, t) in self.ties.iter().enumerate() {
            let (within, all) = &mut of[family[u]];
            *all += self.degree[u];
            *within += 2.0 * self.own[u];
            for (v, w) in t {
                if *v != u && family[*v] == family[u] {
                    *within += w;
                }
            }
        }
        of.iter()
            .map(|(within, all)| within / self.twice - (all / self.twice).powi(2))
            .sum()
    }
}

/// One entry for each number, in their order, with the strengths added up in the order they came in.
fn sum_up(all: &mut Vec<(usize, f64)>) {
    all.sort_by_key(|(to, _)| *to);
    all.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });
}

/// Numbers the families as they come: the first thing is in family `0`.
fn in_order(family: &mut [usize]) {
    let mut new = vec![usize::MAX; count(family)];
    let mut next = 0;
    for f in family {
        if new[*f] == usize::MAX {
            new[*f] = next;
            next += 1;
        }
        *f = new[*f];
    }
}

fn count(family: &[usize]) -> usize {
    family.iter().max().map_or(0, |f| f + 1)
}

/// The families of this graph, from the small ones to those of which no two would be better together.
#[must_use]
pub fn detect(ties: Ties) -> Families {
    let n = ties.len();
    let first = Graph::new(ties, vec![0.0; n]);
    let mut of: Vec<usize> = (0..n).collect();
    let mut levels = Vec::new();
    let mut coarser: Option<Graph> = None;
    for _ in 0..64 {
        let graph = coarser.as_ref().unwrap_or(&first);
        let family = graph.moves();
        of.iter_mut().for_each(|f| *f = family[*f]);
        levels.push(of.iter().map(|f| *f as u32).collect());
        if count(&family) == graph.ties.len() {
            break;
        }
        coarser = Some(graph.of(&family));
    }
    let modularity = first.modularity(&of);
    Families { levels, modularity }
}

/// Takes families apart that do not hang together, and numbers them as they come. Done to each level of [`Families`],
/// whoever is in one family still is so on every coarser level.
#[must_use]
pub fn connected(ties: &[Vec<(usize, f64)>], family: &[u32]) -> Vec<u32> {
    const NONE: u32 = u32::MAX;
    let mut part = vec![NONE; ties.len()];
    let (mut next, mut open) = (0, Vec::new());
    for start in 0..ties.len() {
        if part[start] != NONE {
            continue;
        }
        part[start] = next;
        open.push(start);
        while let Some(u) = open.pop() {
            for (v, _) in &ties[u] {
                if part[*v] == NONE && family[*v] == family[u] {
                    part[*v] = next;
                    open.push(*v);
                }
            }
        }
        next += 1;
    }
    part
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(n: usize, ties: &[(usize, usize, f64)]) -> Ties {
        let mut graph = vec![Vec::new(); n];
        for (a, b, w) in ties {
            graph[*a].push((*b, *w));
            graph[*b].push((*a, *w));
        }
        graph
    }

    /// `groups` of `size` things, each tied to all of its own, and the groups in a ring.
    fn ring(groups: usize, size: usize) -> Ties {
        let mut ties = Vec::new();
        for g in 0..groups {
            let of = |k: usize| g * size + k;
            for a in 0..size {
                ties.extend((a + 1..size).map(|b| (of(a), of(b), 1.0)));
            }
            ties.push((of(0), (g + 1) % groups * size + 1, 1.0));
        }
        graph(groups * size, &ties)
    }

    #[test]
    fn who_hangs_together_is_found_again() {
        let found = detect(ring(8, 5));
        let family = found.levels.last().unwrap();
        assert!((0..40).all(|u| family[u] == (u / 5) as u32), "{family:?}");
        // 80 of 88 ties are within, and each family has an eighth of all.
        assert!((found.modularity - (80.0 / 88.0 - 0.125)).abs() < 1e-12);
    }

    #[test]
    fn there_are_levels_and_each_holds_the_one_before() {
        // 30 triangles in a ring: neighbours are better together, which the first level cannot see yet.
        let found = detect(ring(30, 3));
        let sizes: Vec<_> = found
            .levels
            .iter()
            .map(|l| *l.iter().max().unwrap() + 1)
            .collect();
        assert!(
            sizes.len() > 1 && sizes[0] > *sizes.last().unwrap(),
            "{sizes:?}"
        );
        for two in found.levels.windows(2) {
            for a in 0..90 {
                for b in 0..90 {
                    assert!(two[0][a] != two[0][b] || two[1][a] == two[1][b]);
                }
            }
        }
    }

    #[test]
    fn a_family_is_tied_as_its_members_are() {
        // Two families with two ties between them, one with a tie of its own weight.
        let ties = [
            (0, 1, 1.0),
            (1, 2, 2.0),
            (3, 4, 1.5),
            (0, 3, 0.5),
            (2, 4, 0.25),
        ];
        let graph = Graph::new(graph(5, &ties), vec![0.0; 5]);
        let coarse = graph.of(&[0, 0, 0, 1, 1]);
        assert_eq!(coarse.ties, [[(1, 0.75)], [(0, 0.75)]]);
        assert_eq!(coarse.own, [3.0, 1.5]);
        assert_eq!(
            (coarse.twice, &coarse.degree[..]),
            (graph.twice, &[6.75, 3.75][..])
        );
        let same = coarse.modularity(&[0, 1]) - graph.modularity(&[0, 0, 0, 1, 1]);
        assert!(same.abs() < 1e-12);
    }

    #[test]
    fn a_strong_tie_counts_more_than_two_weak_ones() {
        let found = detect(graph(
            4,
            &[(0, 1, 1.0), (1, 2, 0.1), (2, 3, 1.0), (1, 3, 0.1)],
        ));
        assert_eq!(found.levels.last().unwrap(), &[0, 0, 1, 1]);
    }

    #[test]
    fn who_is_tied_to_nobody_is_alone() {
        assert_eq!(detect(Vec::new()).levels, [Vec::<u32>::new()]);
        let found = detect(vec![Vec::new(); 3]);
        assert_eq!((found.levels, found.modularity), (vec![vec![0, 1, 2]], 0.0));
    }

    #[test]
    fn what_does_not_hang_together_is_taken_apart() {
        let two = graph(5, &[(0, 1, 1.0), (2, 3, 1.0), (3, 4, 1.0)]);
        assert_eq!(connected(&two, &[7, 7, 7, 7, 7]), [0, 0, 1, 1, 1]);
        assert_eq!(connected(&two, &[7, 7, 7, 7, 9]), [0, 0, 1, 1, 2]);
        assert_eq!(connected(&ring(1, 4), &[0; 4]), [0; 4]);
    }
}
