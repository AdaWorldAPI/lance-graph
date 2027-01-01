//! # floret: how a head grows, as a romanesco does
//!
//! Parts of one whole, each in the next direction of the golden angle from the one before and as near to the middle as
//! there is room. Who comes first stands at the tip. A part may be such a head itself: what is given back lies in the unit
//! disk, so it can be put into the disk of its part, and again, as deep as it goes.
//!
//! The golden angle is why this works at every size: no two directions ever fall on each other, so nothing lines up and no
//! gaps are left, whether it is five parts or five hundred.
//!
//! ```
//! use helix::floret::head;
//!
//! let parts = head(&[1.0, 1.0, 2.0, 3.0]);
//! assert!(parts.iter().all(|p| p.x.hypot(p.y) + p.r <= 1.0 + 1e-5));
//! assert!((parts[3].r / parts[0].r - 3.0).abs() < 1e-5);
//! ```

/// How near two parts get: this share of what would let them just touch. They lie over each other a little, as scales do.
const SNUG: f64 = 0.9;

/// A part of a head, as a disk in the unit disk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Floret {
    /// To the right of the middle.
    pub x: f32,
    /// Below the middle.
    pub y: f32,
    /// How large it is.
    pub r: f32,
}

/// Where the parts of a head stand, whose sizes are to each other like these radii. What is not above zero has no size
/// and stands in the middle.
#[must_use]
pub fn head(radii: &[f32]) -> Vec<Floret> {
    let mut done: Vec<[f64; 3]> = Vec::with_capacity(radii.len());
    let mut taken = Vec::new();
    for (k, r) in radii.iter().enumerate() {
        let r = if *r > 0.0 { f64::from(*r) } else { 0.0 };
        let (sin, cos) = (k as f64 * crate::GOLDEN_RATIO_INV * std::f64::consts::TAU).sin_cos();
        // On the way out in this direction each of the others takes up a stretch.
        taken.clear();
        for [x, y, other] in done.iter().filter(|d| r > 0.0 && d[2] > 0.0) {
            let (along, apart) = (x * cos + y * sin, (r + other) * SNUG);
            let half = apart * apart - (x * x + y * y - along * along);
            if half > 0.0 {
                taken.push((along - half.sqrt(), along + half.sqrt()));
            }
        }
        taken.sort_by(|a, b| a.0.total_cmp(&b.0));
        let out = taken.iter().fold(0.0, |at, (from, to)| {
            if *from < at + 1e-9 && *to > at {
                *to
            } else {
                at
            }
        });
        done.push([out * cos, out * sin, r]);
    }
    let ([x, y], all) = around(&done);
    let scale = if all > 0.0 { 1.0 / all } else { 0.0 };
    done.iter()
        .map(|d| Floret {
            x: ((d[0] - x) * scale) as f32,
            y: ((d[1] - y) * scale) as f32,
            r: (d[2] * scale) as f32,
        })
        .collect()
}

/// The middle and the radius of a disk around all of these that is hardly larger than it has to be.
fn around(all: &[[f64; 3]]) -> ([f64; 2], f64) {
    let furthest = |[x, y]: [f64; 2]| {
        all.iter()
            .filter(|d| d[2] > 0.0)
            .map(|d| ((d[0] - x).hypot(d[1] - y) + d[2], d))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let mut at = [0.0, 0.0];
    // Always a little towards whoever sticks out most, less each time.
    for k in 1..=256 {
        let Some((far, d)) = furthest(at) else { break };
        let to = [d[0] - at[0], d[1] - at[1]];
        let long = to[0].hypot(to[1]);
        if long > 0.0 {
            let step = far / f64::from(k + 1);
            at = [
                at[0] + to[0] / long * step.min(long),
                at[1] + to[1] / long * step.min(long),
            ];
        }
    }
    (at, furthest(at).map_or(0.0, |(far, _)| far))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apart(a: &Floret, b: &Floret) -> f32 {
        (a.x - b.x).hypot(a.y - b.y) / (a.r + b.r)
    }

    #[test]
    fn nobody_covers_another_and_all_are_within() {
        for n in [1, 2, 3, 7, 40, 300] {
            let radii: Vec<f32> = (0..n).map(|k| 1.0 + (k * 7 % 5) as f32 * 0.4).collect();
            let parts = head(&radii);
            for (k, a) in parts.iter().enumerate() {
                assert!(a.x.hypot(a.y) + a.r < 1.0 + 1e-5, "{n}: {k} sticks out");
                assert!((a.r / parts[0].r - radii[k] / radii[0]).abs() < 1e-4);
                for b in &parts[..k] {
                    assert!(apart(a, b) > SNUG as f32 - 1e-3, "{n}: {k} is on another");
                }
            }
        }
    }

    #[test]
    fn there_is_hardly_room_left() {
        for (n, full) in [(7, 0.5), (40, 0.6), (300, 0.65)] {
            let area: f32 = head(&vec![1.0; n]).iter().map(|p| p.r * p.r).sum();
            assert!(area > full, "{n}: {area}");
        }
        let one = head(&[3.0])[0];
        assert!(one.x.hypot(one.y) < 1e-5 && (one.r - 1.0).abs() < 1e-5);
        let two = head(&[1.0, 1.0]);
        assert!(
            two[0].r > 0.5,
            "the disk is around both, not around the first"
        );
    }

    #[test]
    fn it_grows_outwards_in_the_golden_angle() {
        let parts = head(&[1.0; 200]);
        let out = |k: usize| (parts[k].x - parts[0].x).hypot(parts[k].y - parts[0].y);
        let mean = |from: usize| (from..from + 20).map(out).sum::<f32>() / 20.0;
        assert!(mean(20) < mean(80) && mean(80) < mean(180));
        let angle = |k: usize| (parts[k].y - parts[0].y).atan2(parts[k].x - parts[0].x);
        for k in 1..199 {
            let step =
                (angle(k + 1) - angle(k)).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
            assert!((f64::from(step) - crate::GOLDEN_RATIO_INV).abs() < 1e-3);
        }
    }

    #[test]
    fn what_has_no_size_takes_no_room() {
        assert!(head(&[]).is_empty());
        let none = Floret {
            x: 0.0,
            y: 0.0,
            r: 0.0,
        };
        assert_eq!(head(&[0.0, f32::NAN]), [none, none]);
        let parts = head(&[1.0, 0.0, 1.0]);
        assert_eq!(parts[1].r, 0.0);
        assert!(parts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }
}
