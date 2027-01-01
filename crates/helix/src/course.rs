//! # course — a way through a graph, one byte a step
//!
//! Who browses goes from [`frame`](crate::frame) to frame. A [`Course`] is that way: where it began, and a logbook with
//! a byte for each step. The same logbook in the same world leads through the same places, so a way can be kept, sent and
//! gone again ([`Course::replay`]), and whoever reads along needs only what is new at each step ([`Course::news`]).
//!
//! It is steered as a paddle steamer is in a race on a river. What is near costs nothing. To go further at once takes
//! **coal**, a shovel for each ring, and so does a change of **heading**: the heading is the kind of tie gone along last,
//! and to follow the same kind again is free. There is only so much coal. So a course is drawn to what belongs together
//! and pays for a leap, which is what keeps somebody's attention from being everywhere at once.
//!
//! Going back the way one came is always free, and so is [`OUT`], out to what the place belongs to, if the world has such
//! a thing.
//!
//! ```
//! use helix::course::{BACK, Course, World};
//! use helix::frame::{Reach, Seen, Tie, around, long};
//!
//! /// 1 – 2 – 3 – …, each close to the next.
//! struct River;
//! impl World for River {
//!     type Key = u32;
//!     type Kind = &'static str;
//!     fn frame(&self, at: u32) -> Vec<Seen<u32, &'static str>> {
//!         around(at, &Reach::default(), |at| [Tie { to: at + 1, kind: "down", far: long(0.45) }])
//!     }
//! }
//!
//! let mut course = Course::start(&River, 1, 3);
//! course.go(&River, 0).unwrap();
//! course.go(&River, 0).unwrap();
//! assert_eq!((course.at(), course.log()), (3, &[0, 0][..]));
//! course.go(&River, BACK).unwrap();
//! assert_eq!(Course::replay(&River, 1, 3, &[0, 0, BACK]).unwrap(), course);
//! ```

use crate::frame::Seen;

/// The step back to where one was before.
pub const BACK: u8 = 255;
/// The step out to what this place belongs to.
pub const OUT: u8 = 254;

/// What a course leads through.
pub trait World {
    type Key: Copy + Ord;
    type Kind: PartialEq;

    /// What lies around a place. Always the same for the same place, or logbooks lead somewhere else. Of more than
    /// there are steps for, 254, only the first are taken.
    fn frame(&self, at: Self::Key) -> Vec<Seen<Self::Key, Self::Kind>>;

    /// What a place belongs to, such as the middle of its family.
    fn out(&self, at: Self::Key) -> Option<Self::Key> {
        let _ = at;
        None
    }
}

/// Why a step cannot be taken. Nothing has changed then.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// There is nothing to go to by it.
    Nothing,
    /// It takes more coal than is left: so much.
    Coal(u16),
}

/// A way through a world, and where it has come to.
#[derive(Debug, Clone, PartialEq)]
pub struct Course<K, T> {
    /// Where one was, the beginning first and the place one is at last.
    way: Vec<K>,
    log: Vec<u8>,
    heading: Option<T>,
    coal: u16,
    frame: Vec<Seen<K, T>>,
    /// Which of the frame were not in any before.
    new: Vec<bool>,
    /// All that was shown, in order.
    shown: Vec<K>,
}

impl<K: Copy + Ord, T: PartialEq> Course<K, T> {
    /// Sets out from a place with so much coal.
    pub fn start(world: &impl World<Key = K, Kind = T>, at: K, coal: u16) -> Self {
        let mut course = Self {
            way: vec![at],
            log: Vec::new(),
            heading: None,
            coal,
            frame: Vec::new(),
            new: Vec::new(),
            shown: vec![at],
        };
        course.arrive(world);
        course
    }

    /// Goes the whole of a logbook.
    ///
    /// # Errors
    /// A step that cannot be taken, and which. That is another world than the one it was written in, or another beginning.
    pub fn replay(
        world: &impl World<Key = K, Kind = T>,
        at: K,
        coal: u16,
        log: &[u8],
    ) -> Result<Self, (usize, Stop)> {
        let mut course = Self::start(world, at, coal);
        for (k, step) in log.iter().enumerate() {
            course.go(world, *step).map_err(|stop| (k, stop))?;
        }
        Ok(course)
    }

    /// Where one is.
    #[must_use]
    pub fn at(&self) -> K {
        self.way[self.way.len() - 1]
    }

    /// What lies around it. The place of a thing in here is the step that goes to it.
    #[must_use]
    pub fn frame(&self) -> &[Seen<K, T>] {
        &self.frame
    }

    /// What of it was not there at any step before, with the step that goes to it.
    pub fn news(&self) -> impl Iterator<Item = (u8, &Seen<K, T>)> {
        (0..OUT)
            .zip(&self.frame)
            .zip(&self.new)
            .filter_map(|(s, new)| new.then_some(s))
    }

    /// The steps so far.
    #[must_use]
    pub fn log(&self) -> &[u8] {
        &self.log
    }

    /// What is left.
    #[must_use]
    pub fn coal(&self) -> u16 {
        self.coal
    }

    /// The kind of tie gone along last.
    #[must_use]
    pub fn heading(&self) -> Option<&T> {
        self.heading.as_ref()
    }

    /// What it costs to go to the thing at this place of the frame: a shovel for each ring after the innermost, and one if
    /// it is tied by another kind than that of the heading.
    #[must_use]
    pub fn costs(&self, step: u8) -> Option<u16> {
        let to = self.frame.get(usize::from(step)).filter(|_| step < OUT)?;
        let turns = self.heading.as_ref().is_some_and(|h| *h != to.kind);
        Some(
            u16::try_from(to.ring)
                .unwrap_or(u16::MAX)
                .saturating_add(u16::from(turns)),
        )
    }

    /// Takes a step: to the thing at this place of the frame, [`OUT`] or [`BACK`].
    ///
    /// # Errors
    /// It cannot be taken.
    pub fn go(&mut self, world: &impl World<Key = K, Kind = T>, step: u8) -> Result<(), Stop> {
        match step {
            BACK if self.way.len() < 2 => return Err(Stop::Nothing),
            BACK => {
                self.way.pop();
                self.heading = None;
            }
            OUT => {
                let here = self.at();
                let to = world
                    .out(here)
                    .filter(|to| *to != here)
                    .ok_or(Stop::Nothing)?;
                self.way.push(to);
                self.heading = None;
            }
            _ => {
                let costs = self.costs(step).ok_or(Stop::Nothing)?;
                self.coal = self.coal.checked_sub(costs).ok_or(Stop::Coal(costs))?;
                let to = self.frame.swap_remove(usize::from(step));
                self.way.push(to.at);
                self.heading = Some(to.kind);
            }
        }
        self.log.push(step);
        self.arrive(world);
        Ok(())
    }

    fn arrive(&mut self, world: &impl World<Key = K, Kind = T>) {
        let here = self.at();
        if let Err(place) = self.shown.binary_search(&here) {
            self.shown.insert(place, here);
        }
        self.frame = world.frame(here);
        // What no step could go to is not there, or it would count as shown. What the others lie in comes before them.
        self.frame.truncate(usize::from(OUT));
        self.new.clear();
        for s in &self.frame {
            let place = self.shown.binary_search(&s.at);
            self.new.push(place.is_err());
            if let Err(place) = place {
                self.shown.insert(place, s.at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{around, long, Reach, Tie};

    /// A river with towns: from each place one goes on down (to the next), and over to the other bank (+100), which is
    /// further. Every tenth is a harbour that those after it belong to.
    struct River;
    impl World for River {
        type Key = u32;
        type Kind = char;
        fn frame(&self, at: u32) -> Vec<Seen<u32, char>> {
            around(at, &Reach::default(), |at| {
                let over = if at < 100 { at + 100 } else { at - 100 };
                let tie = |to, kind, r| Tie {
                    to,
                    kind,
                    far: long(r),
                };
                [tie(at + 1, 'd', 0.4), tie(over, 'o', 0.7)]
            })
        }
        fn out(&self, at: u32) -> Option<u32> {
            Some(at - at % 10)
        }
    }

    /// The step to this place.
    fn to(course: &Course<u32, char>, at: u32) -> u8 {
        course.frame().iter().position(|s| s.at == at).unwrap() as u8
    }

    #[test]
    fn near_and_straight_on_is_free_and_all_else_takes_coal() {
        let mut course = Course::start(&River, 1, 3);
        for at in [2, 3] {
            course.go(&River, to(&course, at)).unwrap();
        }
        assert_eq!((course.coal(), course.heading()), (3, Some(&'d')));
        let over = to(&course, 103);
        assert_eq!(course.costs(over), Some(2), "a ring further, and a turn");
        course.go(&River, over).unwrap();
        assert_eq!((course.at(), course.coal()), (103, 1));
        // Over again is the same heading, and a ring.
        assert_eq!(course.costs(to(&course, 3)), Some(1));
        let down = to(&course, 104);
        assert_eq!(course.costs(down), Some(1));
        course.go(&River, down).unwrap();
        assert_eq!(course.coal(), 0);
    }

    #[test]
    fn what_cannot_be_done_changes_nothing() {
        let mut course = Course::start(&River, 1, 0);
        let before = course.clone();
        let over = to(&course, 101);
        assert_eq!(course.go(&River, over), Err(Stop::Coal(1)));
        assert_eq!(course.go(&River, 200), Err(Stop::Nothing));
        assert_eq!(course.go(&River, BACK), Err(Stop::Nothing));
        assert_eq!(course, before);
        let mut harbour = Course::start(&River, 10, 0);
        assert_eq!(
            harbour.go(&River, OUT),
            Err(Stop::Nothing),
            "it is there already"
        );
    }

    #[test]
    fn back_and_out_are_free_and_leave_the_heading_open() {
        let mut course = Course::start(&River, 14, 0);
        course.go(&River, to(&course, 15)).unwrap();
        course.go(&River, OUT).unwrap();
        assert_eq!((course.at(), course.heading()), (10, None));
        course.go(&River, BACK).unwrap();
        course.go(&River, BACK).unwrap();
        assert_eq!((course.at(), course.log().len()), (14, 4));
        // Once more down, and back: what comes then may be of any kind.
        course.go(&River, to(&course, 15)).unwrap();
        course.go(&River, BACK).unwrap();
        assert_eq!(course.heading(), None);
    }

    #[test]
    fn nothing_is_new_twice() {
        let mut course = Course::start(&River, 1, 20);
        let mut been = vec![1];
        for _ in 0..12 {
            for (step, s) in course.news() {
                assert!(!been.contains(&s.at));
                assert_eq!(course.frame()[usize::from(step)].at, s.at);
                been.push(s.at);
            }
            assert!(course.frame().iter().all(|s| been.contains(&s.at)));
            course.go(&River, 0).unwrap();
        }
        let all = course.frame().len();
        course.go(&River, BACK).unwrap();
        assert!(all > 3 && course.news().count() == 0, "one was there");
        // Nor is a place that one came to without having seen it.
        let mut course = Course::start(&River, 14, 9);
        course.go(&River, OUT).unwrap();
        course.go(&River, to(&course, 110)).unwrap();
        assert!(course.frame().iter().any(|s| s.at == 10));
        assert!(course.news().all(|(_, s)| s.at != 10));
    }

    #[test]
    fn what_no_step_goes_to_was_not_shown() {
        /// From 0 one sees 1 to 300, from elsewhere only the last of them.
        struct Crowd;
        impl World for Crowd {
            type Key = u32;
            type Kind = ();
            fn frame(&self, at: u32) -> Vec<Seen<u32, ()>> {
                let all = if at == 0 { 1..=300 } else { 300..=300 };
                let seen = |to| Seen {
                    at: to,
                    kind: (),
                    through: at,
                    far: 0.1,
                    ring: 0,
                };
                all.map(seen).collect()
            }
        }
        let mut course = Course::start(&Crowd, 0, 0);
        assert_eq!((course.frame().len(), course.news().count()), (254, 254));
        course.go(&Crowd, 253).unwrap();
        assert_eq!(course.at(), 254);
        assert_eq!(
            course.news().map(|(k, s)| (k, s.at)).collect::<Vec<_>>(),
            [(0, 300)]
        );
    }

    #[test]
    fn a_logbook_leads_through_the_same_places() {
        let (mut course, mut x) = (Course::start(&River, 5, 40), 7_u32);
        let mut been = vec![5];
        for _ in 0..60 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let step = [0, 1, 2, 3, BACK, OUT][(x >> 16) as usize % 6];
            if course.go(&River, step).is_ok() {
                been.push(course.at());
            }
        }
        assert!(been.len() > 30 && course.log().len() == been.len() - 1);
        assert_eq!(Course::replay(&River, 5, 40, course.log()).unwrap(), course);
        for (k, at) in been.iter().enumerate() {
            let part = Course::replay(&River, 5, 40, &course.log()[..k]).unwrap();
            assert_eq!(part.at(), *at);
        }
        let other = Course::replay(&River, 5, 0, course.log());
        assert!(
            matches!(other, Err((_, Stop::Coal(_)))),
            "with less coal it ends on the way"
        );
    }
}
