//! # frame — what a graph looks like from one place in it
//!
//! A place is an address. Around it lies what has to do with it: near and large what is a short way off, small and at
//! the rim what is far. To browse is to ask for the frame at another address; then that one is the middle.
//!
//! Each tie has a length, and the lengths of a way add up, as they do on the Poincaré disk. So a thing is as far as the
//! shortest way to it is long, and lies at `tanh(length / 2)` ([`Seen::r`]), the inverse of
//! [`Similarity::hyperbolic_depth`](crate::Similarity::hyperbolic_depth). However much there is, it has room inside the
//! disk.
//!
//! Everything but the middle was reached through something that is in the frame as well, so a frame is a tree
//! ([`Seen::through`]) and can be drawn or written down nested.
//!
//! Nothing here knows what the things are. Who has them says what a place is tied to, and how close.
//!
//! ```
//! use helix::frame::{Reach, Tie, around, long};
//!
//! // 1 – 2 – 3 – 4, all equally close
//! let ties = |at: u32| [at.wrapping_sub(1), at + 1].into_iter().filter(|a| (1..=4).contains(a)).map(|to| Tie { to, kind: (), far: long(0.4) });
//! let frame = around(1, &Reach::default(), ties);
//! assert_eq!(frame.iter().map(|s| (s.at, s.through)).collect::<Vec<_>>(), [(2, 1), (3, 2), (4, 3)]);
//! assert!((frame[0].r() - 0.4).abs() < 1e-6 && frame[1].r() > frame[0].r());
//! ```

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::fisher_z::Similarity;

/// As long as the way from the middle of the disk to a place at this share of its radius, `0..1`.
#[must_use]
pub fn long(r: f32) -> f32 {
    Similarity(f64::from(r)).hyperbolic_depth() as f32
}

/// What a place is tied to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tie<K, T> {
    pub to: K,
    /// What kind of tie it is; comes back in [`Seen::kind`].
    pub kind: T,
    /// How long it is, see [`long`]. Something that is no length, or less than nothing, ties nothing.
    pub far: f32,
}

/// A thing in a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seen<K, T> {
    pub at: K,
    /// What ties it to `through`.
    pub kind: T,
    /// What it was reached through. That is in the frame, before it, or is the middle.
    pub through: K,
    /// How long the whole way to it is: the shortest there is, as long as [`Reach::looks`] lasts.
    pub far: f32,
    /// In which ring of [`Reach`] it lies, `0` the innermost.
    pub ring: usize,
}

impl<K, T> Seen<K, T> {
    /// Where it lies between the middle, `0`, and the rim of the disk, `1`.
    #[must_use]
    pub fn r(&self) -> f32 {
        (self.far / 2.0).tanh()
    }
}

/// In which direction something lies, `0..1` of a turn. It comes from the address alone, so a thing is found again where
/// it was, and neighbours among the addresses never lie close.
#[must_use]
pub fn turn(address: u32) -> f32 {
    // What is a hair short of a whole turn would be rounded up to one.
    let turn = (f64::from(address) * crate::GOLDEN_RATIO_INV).fract() as f32;
    if turn < 1.0 {
        turn
    } else {
        0.0
    }
}

/// How much fits into a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reach<const RINGS: usize> {
    /// The rings, from the inside: each ends at this share of the radius and holds at most so many things. What lies
    /// behind the last one is not there.
    pub rings: [(f32, usize); RINGS],
    /// So many places are asked for their ties, the nearest first, whatever the size of the graph. All ties of a place
    /// that is asked are gone through; who has places with very many gives fewer.
    ///
    /// What is found after the last of these is as far as the shortest way **found**: a shorter one could lead through a
    /// place that was not asked any more.
    pub looks: usize,
}

impl Default for Reach<3> {
    fn default() -> Self {
        Self {
            rings: [(0.5, 4), (0.8, 8), (0.95, 12)],
            looks: 8,
        }
    }
}

/// A way that is known but not gone yet. The shortest is the greatest, so that it comes first out of the heap.
struct Way<K, T>(Seen<K, T>);

impl<K: Ord, T> Ord for Way<K, T> {
    fn cmp(&self, other: &Self) -> Ordering {
        let key = |w: &Self| Reverse(w.0.far.to_bits()); // for lengths of 0 and more the bits are in their order
        key(self)
            .cmp(&key(other))
            .then_with(|| other.0.at.cmp(&self.0.at))
            .then_with(|| other.0.through.cmp(&self.0.through))
    }
}
impl<K: Ord, T> PartialOrd for Way<K, T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<K: Ord, T> PartialEq for Way<K, T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<K: Ord, T> Eq for Way<K, T> {}

/// What lies around this place, the nearest first; of those that are equally far and known by then the one with the
/// smallest address.
/// `ties` says what a place is tied to.
#[must_use]
pub fn around<K: Copy + Ord, T, I, const RINGS: usize>(
    at: K,
    reach: &Reach<RINGS>,
    mut ties: impl FnMut(K) -> I,
) -> Vec<Seen<K, T>>
where
    I: IntoIterator<Item = Tie<K, T>>,
{
    let ends = reach.rings.map(|(r, _)| long(r));
    let mut left = reach.rings.map(|(_, most)| most);
    let (mut open, mut gone, mut looks) = (BinaryHeap::new(), vec![at], 0);
    let mut out: Vec<Seen<K, T>> = Vec::new();
    let mut here = (at, 0.0);
    if left.iter().all(|n| *n == 0) {
        return out;
    }
    loop {
        if looks < reach.looks {
            looks += 1;
            // Beside a long way a little less than nothing would not be noticed any more, so it is asked by itself.
            for Tie { to, kind, far } in ties(here.0).into_iter().filter(|t| t.far >= 0.0) {
                let far = here.1 + far;
                let ring = ends.iter().position(|end| far <= *end);
                if let Some(ring) = ring.filter(|_| gone.binary_search(&to).is_err()) {
                    open.push(Way(Seen {
                        at: to,
                        kind,
                        through: here.0,
                        far,
                        ring,
                    }));
                }
            }
        }
        // No way is shorter than nothing, so the nearest of all that is open is as near as it gets.
        let Some(Way(next)) =
            std::iter::from_fn(|| open.pop()).find(|w| gone.binary_search(&w.0.at).is_err())
        else {
            return out;
        };
        let place = gone.partition_point(|k| *k < next.at);
        gone.insert(place, next.at);
        here = (next.at, next.far);
        // What it lies in has to be there.
        if left[next.ring] > 0 && (next.through == at || out.iter().any(|s| s.at == next.through)) {
            left[next.ring] -= 1;
            out.push(next);
            if left.iter().all(|n| *n == 0) {
                return out;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ALL: Reach<1> = Reach {
        rings: [(0.999_999, usize::MAX)],
        looks: usize::MAX,
    };

    /// The ties of each place.
    type Graph = Vec<Vec<(u32, f32)>>;

    /// A graph that is always the same: 40 places with a few ties each, in both directions.
    fn graph() -> Graph {
        let (mut ties, mut x) = (vec![Vec::new(); 40], 7_u64);
        let mut next = |n: u64| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) % n
        };
        for _ in 0..90 {
            let (a, b, far) = (
                next(40) as u32,
                next(40) as u32,
                0.1 + next(100) as f32 / 100.0,
            );
            ties[a as usize].push((b, far));
            ties[b as usize].push((a, far));
        }
        ties
    }

    fn of(graph: &Graph) -> impl FnMut(u32) -> Vec<Tie<u32, ()>> + '_ {
        |at| {
            graph[at as usize]
                .iter()
                .map(|(to, far)| Tie {
                    to: *to,
                    kind: (),
                    far: *far,
                })
                .collect()
        }
    }

    #[test]
    fn nobody_is_asked_once_the_frame_is_full() {
        let reach = Reach {
            rings: [(0.9, 2)],
            looks: 100,
        };
        let mut asked = Vec::new();
        let frame = around(0_u32, &reach, |at| {
            asked.push(at);
            (1..50).map(|to| Tie {
                to,
                kind: (),
                far: 0.1,
            })
        });
        assert_eq!((frame.len(), asked), (2, vec![0, 1]));
        let none = Reach {
            rings: [(0.9, 0)],
            looks: 9,
        };
        assert!(around(0, &none, |_: u32| -> Vec<Tie<u32, ()>> {
            panic!("there is no room")
        })
        .is_empty());
    }

    #[test]
    fn after_the_last_look_it_is_the_shortest_way_found() {
        let ties = |at: u32| match at {
            0 => vec![(1, 0.1), (2, 1.0)],
            1 => vec![(2, 0.1)],
            _ => vec![],
        };
        let far = |looks| {
            let reach = Reach {
                rings: [(0.9, 9)],
                looks,
            };
            let frame = around(0, &reach, |at| {
                ties(at)
                    .into_iter()
                    .map(|(to, far)| Tie { to, kind: (), far })
            });
            (frame[1].through, (frame[1].far * 10.0).round())
        };
        assert_eq!((far(2), far(1)), ((1, 2.0), (0, 10.0)));
    }

    #[test]
    fn everything_is_as_far_as_the_shortest_way_to_it() {
        let graph = graph();
        // The same by trying all ways, in another manner.
        let mut best = [f32::INFINITY; 40];
        best[0] = 0.0;
        for _ in 0..40 {
            for (a, ties) in graph.iter().enumerate() {
                for (b, far) in ties {
                    best[*b as usize] = best[*b as usize].min(best[a] + far);
                }
            }
        }
        let frame = around(0, &ALL, of(&graph));
        assert!(
            frame.len() > 30
                && frame.len() + 1 == best.iter().filter(|far| far.is_finite()).count()
        );
        assert!(frame
            .iter()
            .all(|s| (s.far - best[s.at as usize]).abs() < 1e-5));
        assert!(
            frame.windows(2).all(|w| w[0].far <= w[1].far),
            "the nearest first"
        );
    }

    #[test]
    fn a_frame_is_a_tree_and_holds_no_more_than_it_may() {
        let graph = graph();
        for at in 0..40 {
            let reach = Reach::default();
            let frame = around(at, &reach, of(&graph));
            let mut before = vec![at];
            for s in &frame {
                assert!(before.contains(&s.through), "what it lies in comes first");
                assert!(!before.contains(&s.at), "nothing is there twice");
                before.push(s.at);
                assert!(
                    s.r() <= reach.rings[s.ring].0 + 1e-6
                        && (s.ring == 0 || s.r() > reach.rings[s.ring - 1].0 - 1e-6)
                );
            }
            for (ring, (_, most)) in reach.rings.iter().enumerate() {
                assert!(frame.iter().filter(|s| s.ring == ring).count() <= *most);
            }
        }
    }

    #[test]
    fn a_ring_that_is_full_keeps_the_nearest() {
        let star = |at: u32| {
            (0..if at == 0 { 50 } else { 0 }).map(|k| Tie {
                to: 100 - k,
                kind: k,
                far: long(0.2) + k as f32 * 0.01,
            })
        };
        let frame = around(0, &Reach::default(), star);
        assert_eq!(
            frame
                .iter()
                .filter(|s| s.ring == 0)
                .map(|s| s.kind)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        let same = |at: u32| {
            (0..if at == 0 { 50 } else { 0 }).map(|k| Tie {
                to: 100 - k,
                kind: (),
                far: long(0.2),
            })
        };
        assert_eq!(
            around(0, &Reach::default(), same)
                .iter()
                .map(|s| s.at)
                .collect::<Vec<_>>(),
            [51, 52, 53, 54],
            "equally far: by address"
        );
    }

    #[test]
    fn the_work_does_not_grow_with_the_graph() {
        let mut asked = 0;
        let endless = |at: u64| {
            asked += 1;
            (1..=9).map(move |k| Tie {
                to: at * 10 + k,
                kind: (),
                far: 0.01,
            })
        };
        let frame = around(1, &Reach::default(), endless);
        assert_eq!(
            (asked, frame.len()),
            (8, 4),
            "all of it would be near, and four have room there"
        );
    }

    #[test]
    fn a_tie_that_is_no_length_ties_nothing() {
        for far in [f32::NAN, -1.0, f32::INFINITY] {
            assert!(
                around(0, &ALL, |at: u32| [Tie {
                    to: at + 1,
                    kind: (),
                    far
                }])
                .is_empty(),
                "{far}"
            );
        }
        // Also less than nothing after a way beside which it vanishes.
        let frame = around(0, &ALL, |at: u32| {
            let far = if at == 0 { 1.0 } else { -1e-9 };
            [Tie {
                to: at + 1,
                kind: (),
                far,
            }]
        });
        assert_eq!(frame.len(), 1);
        // Nothing between two things is a length, also where they lead back to each other.
        let frame = around(0, &ALL, |at: u32| {
            [Tie {
                to: (at + 1) % 3,
                kind: (),
                far: 0.0,
            }]
        });
        assert_eq!(frame.iter().map(|s| s.at).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn a_direction_stays_and_neighbours_do_not_lie_close() {
        let apart = |a: f32, b: f32| ((a - b + 1.5).fract() - 0.5).abs();
        for at in 0..2_000 {
            assert!((0.0..1.0).contains(&turn(at)));
            assert!((1..8).all(|k| apart(turn(at), turn(at + k)) > 0.05), "{at}");
        }
        // A whole turn but for a hundred millionth.
        assert!(turn(14_930_352) < 1.0);
    }
}
