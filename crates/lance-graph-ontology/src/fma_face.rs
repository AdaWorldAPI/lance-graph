//! Facial parts bound to FMA classes, with the bones that anchor them.
//!
//! A video's I-frame says *which* cells are the lower lip; its motion vectors
//! say where those cells go. This table gives the parts an identity outside the
//! landmark model, so a vector becomes a statement about an anatomical class.
//!
//! Three levels of motion, separated by bone:
//!
//! - **Global:** the [`SKULL`] is rigid. Head pose is fitted on
//!   [`SKULL_LANDMARKS`] only (skin close to bone), never on the whole mesh: a
//!   whole-mesh fit takes part of the jaw's motion for head motion.
//! - **Jaw:** the [`MANDIBLE`] moves against the skull at one joint.
//! - **Local:** what is left is soft tissue, moved by muscles that start at one
//!   of those bones ([`MUSCLES`]).
//!
//! # Sources
//!
//! Class ids are FMAIDs, checked against `fma.owl` 5.1.0. FMA states no origin
//! or insertion for most facial muscles, so the [`MUSCLES`] edges come from
//! Uberon (release 2026-11-05, CC BY 3.0) through its FMA cross-references.
//! The eyebrow muscles (frontalis, corrugator supercilii, procerus) are missing
//! because neither source gives them a bony origin.
//! Uberon has one class for both sides; the sided bones and insertions are the
//! FMA classes of the muscle's own side. The frontal bone, the sphenoid, the
//! mandible and the skin of the upper lip have no sided class of that kind.
//!
//! Two fields are this module's own reading, not a statement of either source:
//! which bone a part rides on ([`FacePart::rides`]), and which bound part shows
//! a muscle ([`Muscle::moves`]). For the muscles that end in the modiolus that
//! is the corner of the mouth beside it; FMA puts the modiolus in the cheek.
//!
//! The side of a lip or the chin a muscle pulls is where its motion would
//! show, not proof that it shows: measured on interview footage, motion vectors
//! carry one-sided motion there only weakly.
//!
//! Landmark indices are MediaPipe Face Landmarker's 478-point mesh. Left and
//! right are the subject's, in both sources.
//!
//! # Address depth
//!
//! The bound parts sit 10 to 12 `is_a` levels deep. The six-level pair rail
//! ([`RAIL_PAIR_LEVELS`]) cannot hold them; a 16-level rail can. No address is
//! minted here; `tests/fma_face_binding.rs` shows that all of FMA fits a
//! 16-byte `is_a` rail once its first five levels are folded into one byte.
//! What the parts and muscles belong to is [`crate::fma_relations`].
//!
//! [`RAIL_PAIR_LEVELS`]: lance_graph_contract::rail_geometry::RAIL_PAIR_LEVELS

/// FMA `Skull`.
pub const SKULL: u32 = 46565;
/// FMA `Mandible`.
pub const MANDIBLE: u32 = 52748;
/// FMA `Temporomandibular joint`: mandible against skull.
pub const JAW_JOINT: u32 = 54832;
/// FMA `Atlanto-occipital joint`: skull against the spine.
pub const HEAD_JOINT: u32 = 24939;
/// FMA `Cervical vertebral column`, which carries the head.
pub const CERVICAL_SPINE: u32 = 24138;

/// Landmarks over the nasal bridge, eye corners, temples and cheekbones.
pub const SKULL_LANDMARKS: [u16; 20] = [
    168, 6, 197, 195, 133, 362, 33, 263, 127, 356, 234, 454, 162, 389, 21, 251, 116, 345, 227, 447,
];

/// One visible facial part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FacePart {
    /// The FMA class label.
    pub label: &'static str,
    pub fmaid: u32,
    /// Its points in the 478-point mesh.
    pub landmarks: &'static [u16],
    /// The bones it moves with before any muscle acts: [`SKULL`],
    /// [`MANDIBLE`], or both.
    pub rides: &'static [u32],
    /// For one side of a lip or the chin, the whole part (its FMAID). The whole
    /// part's own entry holds only the points on the midline.
    pub side_of: Option<u32>,
}

/// The subject's side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Right,
    Left,
}

/// One muscle of one side: the bones it starts at and the FMA classes it ends
/// in. Paired bones and insertions are the ones of the same side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Muscle {
    pub side: Side,
    pub label: &'static str,
    pub fmaid: u32,
    /// The class of both sides, which this one is a subclass of.
    pub unsided: u32,
    pub origins: &'static [u32],
    pub insertions: &'static [u32],
    /// The [`FACE_PARTS`] entry whose points show this muscle (its FMAID).
    pub moves: u32,
}

const FRONTAL: u32 = 52734;
const SPHENOID: u32 = 52736;
const SKIN_OF_UPPER_LIP: u32 = 24765;
const UPPER_LIP: u32 = 59817;
const LOWER_LIP: u32 = 59818;
const CHIN: u32 = 46495;
const RIGHT_UPPER_EYELID: u32 = 54440;
const LEFT_UPPER_EYELID: u32 = 54441;
const RIGHT_ANGLE_OF_MOUTH: u32 = 319_532;
const LEFT_ANGLE_OF_MOUTH: u32 = 319_534;

const RIGHT_MAXILLA: u32 = 53649;
const LEFT_MAXILLA: u32 = 53650;
const RIGHT_ZYGOMATIC: u32 = 52892;
const LEFT_ZYGOMATIC: u32 = 52893;
const RIGHT_LACRIMAL: u32 = 53645;
const LEFT_LACRIMAL: u32 = 53646;
const RIGHT_MODIOLUS: u32 = 55602;
const LEFT_MODIOLUS: u32 = 55603;
/// Tarsal plates of the upper and the lower eyelid.
const RIGHT_TARSAL_PLATES: [u32; 2] = [59091, 59089];
const LEFT_TARSAL_PLATES: [u32; 2] = [59092, 59090];
const RIGHT_OF_UPPER_LIP: u32 = 224_400;
const LEFT_OF_UPPER_LIP: u32 = 224_402;
const RIGHT_OF_LOWER_LIP: u32 = 236_978;
const LEFT_OF_LOWER_LIP: u32 = 236_980;
const RIGHT_OF_CHIN: u32 = 225_806;
const LEFT_OF_CHIN: u32 = 225_808;

/// The bound parts. Both lips and the chin have three entries: right side, left
/// side, and the points on the midline.
pub const FACE_PARTS: [FacePart; 16] = [
    FacePart {
        label: "Right eyebrow",
        fmaid: 54238,
        landmarks: &[46, 52, 53, 55, 63, 65, 66, 70, 105, 107],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Left eyebrow",
        fmaid: 54239,
        landmarks: &[276, 282, 283, 285, 293, 295, 296, 300, 334, 336],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Right upper eyelid",
        fmaid: RIGHT_UPPER_EYELID,
        landmarks: &[159, 158, 160, 157, 161],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Left upper eyelid",
        fmaid: LEFT_UPPER_EYELID,
        landmarks: &[386, 385, 387, 384, 388],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Upper lip",
        fmaid: UPPER_LIP,
        landmarks: &[0, 11, 12, 13],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Lower lip",
        fmaid: LOWER_LIP,
        landmarks: &[14, 15, 16, 17],
        rides: &[MANDIBLE],
        side_of: None,
    },
    FacePart {
        label: "Right angle of mouth",
        fmaid: RIGHT_ANGLE_OF_MOUTH,
        landmarks: &[61, 76, 62, 78, 146, 185],
        rides: &[SKULL, MANDIBLE],
        side_of: None,
    },
    FacePart {
        label: "Left angle of mouth",
        fmaid: LEFT_ANGLE_OF_MOUTH,
        landmarks: &[291, 306, 292, 308, 375, 409],
        rides: &[SKULL, MANDIBLE],
        side_of: None,
    },
    FacePart {
        label: "Chin",
        fmaid: CHIN,
        landmarks: &[152, 175, 199],
        rides: &[MANDIBLE],
        side_of: None,
    },
    FacePart {
        label: "Tip of nose",
        fmaid: 59518,
        landmarks: &[1, 4, 5, 44, 274],
        rides: &[SKULL],
        side_of: None,
    },
    FacePart {
        label: "Right side of upper lip",
        fmaid: RIGHT_OF_UPPER_LIP,
        landmarks: &[37, 39, 40, 72, 73, 74, 38, 41, 42, 82, 81, 80],
        rides: &[SKULL],
        side_of: Some(UPPER_LIP),
    },
    FacePart {
        label: "Left side of upper lip",
        fmaid: LEFT_OF_UPPER_LIP,
        landmarks: &[267, 269, 270, 302, 303, 304, 268, 271, 272, 312, 311, 310],
        rides: &[SKULL],
        side_of: Some(UPPER_LIP),
    },
    FacePart {
        label: "Right side of lower lip",
        fmaid: RIGHT_OF_LOWER_LIP,
        landmarks: &[84, 181, 91, 85, 180, 90, 86, 179, 89, 87, 178, 88],
        rides: &[MANDIBLE],
        side_of: Some(LOWER_LIP),
    },
    FacePart {
        label: "Left side of lower lip",
        fmaid: LEFT_OF_LOWER_LIP,
        landmarks: &[314, 405, 321, 315, 404, 320, 316, 403, 319, 317, 402, 318],
        rides: &[MANDIBLE],
        side_of: Some(LOWER_LIP),
    },
    FacePart {
        label: "Right side of chin",
        fmaid: RIGHT_OF_CHIN,
        landmarks: &[148, 176, 171, 140, 32, 208],
        rides: &[MANDIBLE],
        side_of: Some(CHIN),
    },
    FacePart {
        label: "Left side of chin",
        fmaid: LEFT_OF_CHIN,
        landmarks: &[377, 400, 396, 369, 262, 428],
        rides: &[MANDIBLE],
        side_of: Some(CHIN),
    },
];

/// Nine muscles that start on bone and pull a bound part or the tissue next to
/// it, each on the right and on the left. A selection, not every facial muscle.
pub const MUSCLES: [Muscle; 18] = [
    Muscle {
        side: Side::Right,
        label: "Right orbicularis oculi",
        fmaid: 46792,
        unsided: 46779,
        origins: &[FRONTAL, RIGHT_LACRIMAL],
        insertions: &RIGHT_TARSAL_PLATES,
        moves: RIGHT_UPPER_EYELID,
    },
    Muscle {
        side: Side::Left,
        label: "Left orbicularis oculi",
        fmaid: 46793,
        unsided: 46779,
        origins: &[FRONTAL, LEFT_LACRIMAL],
        insertions: &LEFT_TARSAL_PLATES,
        moves: LEFT_UPPER_EYELID,
    },
    Muscle {
        side: Side::Right,
        label: "Right levator palpebrae superioris",
        fmaid: 49048,
        unsided: 49041,
        origins: &[SPHENOID],
        insertions: &[RIGHT_TARSAL_PLATES[0]],
        moves: RIGHT_UPPER_EYELID,
    },
    Muscle {
        side: Side::Left,
        label: "Left levator palpebrae superioris",
        fmaid: 49049,
        unsided: 49041,
        origins: &[SPHENOID],
        insertions: &[LEFT_TARSAL_PLATES[0]],
        moves: LEFT_UPPER_EYELID,
    },
    Muscle {
        side: Side::Right,
        label: "Right levator labii superioris alaeque nasi",
        fmaid: 46803,
        unsided: 46802,
        origins: &[RIGHT_MAXILLA],
        insertions: &[RIGHT_OF_UPPER_LIP],
        moves: RIGHT_OF_UPPER_LIP,
    },
    Muscle {
        side: Side::Left,
        label: "Left levator labii superioris alaeque nasi",
        fmaid: 46804,
        unsided: 46802,
        origins: &[LEFT_MAXILLA],
        insertions: &[LEFT_OF_UPPER_LIP],
        moves: LEFT_OF_UPPER_LIP,
    },
    Muscle {
        side: Side::Right,
        label: "Right zygomaticus minor",
        fmaid: 46814,
        unsided: 46811,
        origins: &[RIGHT_ZYGOMATIC],
        insertions: &[SKIN_OF_UPPER_LIP],
        moves: RIGHT_OF_UPPER_LIP,
    },
    Muscle {
        side: Side::Left,
        label: "Left zygomaticus minor",
        fmaid: 46815,
        unsided: 46811,
        origins: &[LEFT_ZYGOMATIC],
        insertions: &[SKIN_OF_UPPER_LIP],
        moves: LEFT_OF_UPPER_LIP,
    },
    Muscle {
        side: Side::Right,
        label: "Right zygomaticus major",
        fmaid: 46812,
        unsided: 46810,
        origins: &[RIGHT_ZYGOMATIC],
        insertions: &[RIGHT_MODIOLUS],
        moves: RIGHT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Left,
        label: "Left zygomaticus major",
        fmaid: 46813,
        unsided: 46810,
        origins: &[LEFT_ZYGOMATIC],
        insertions: &[LEFT_MODIOLUS],
        moves: LEFT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Right,
        label: "Right levator anguli oris",
        fmaid: 46823,
        unsided: 46822,
        origins: &[RIGHT_MAXILLA],
        insertions: &[RIGHT_MODIOLUS],
        moves: RIGHT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Left,
        label: "Left levator anguli oris",
        fmaid: 46824,
        unsided: 46822,
        origins: &[LEFT_MAXILLA],
        insertions: &[LEFT_MODIOLUS],
        moves: LEFT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Right,
        label: "Right depressor anguli oris",
        fmaid: 46829,
        unsided: 46828,
        origins: &[MANDIBLE],
        insertions: &[RIGHT_MODIOLUS],
        moves: RIGHT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Left,
        label: "Left depressor anguli oris",
        fmaid: 46830,
        unsided: 46828,
        origins: &[MANDIBLE],
        insertions: &[LEFT_MODIOLUS],
        moves: LEFT_ANGLE_OF_MOUTH,
    },
    Muscle {
        side: Side::Right,
        label: "Right depressor labii inferioris",
        fmaid: 46817,
        unsided: 46816,
        origins: &[MANDIBLE],
        insertions: &[RIGHT_OF_LOWER_LIP],
        moves: RIGHT_OF_LOWER_LIP,
    },
    Muscle {
        side: Side::Left,
        label: "Left depressor labii inferioris",
        fmaid: 46818,
        unsided: 46816,
        origins: &[MANDIBLE],
        insertions: &[LEFT_OF_LOWER_LIP],
        moves: LEFT_OF_LOWER_LIP,
    },
    Muscle {
        side: Side::Right,
        label: "Right mentalis",
        fmaid: 46826,
        unsided: 46825,
        origins: &[MANDIBLE],
        insertions: &[RIGHT_OF_CHIN],
        moves: RIGHT_OF_CHIN,
    },
    Muscle {
        side: Side::Left,
        label: "Left mentalis",
        fmaid: 46827,
        unsided: 46825,
        origins: &[MANDIBLE],
        insertions: &[LEFT_OF_CHIN],
        moves: LEFT_OF_CHIN,
    },
];

impl FacePart {
    /// The part a mesh point belongs to, if it is bound.
    #[must_use]
    pub fn at_landmark(index: u16) -> Option<&'static Self> {
        FACE_PARTS.iter().find(|p| p.landmarks.contains(&index))
    }
}

impl Muscle {
    /// Whether the muscle starts on the moving jaw rather than the skull.
    #[must_use]
    pub fn on_jaw(&self) -> bool {
        self.origins.contains(&MANDIBLE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_landmark_names_at_most_one_part_and_never_a_skull_anchor() {
        let mut seen = BTreeSet::new();
        for p in &FACE_PARTS {
            for &i in p.landmarks {
                assert!(i < 478, "{}: {i}", p.label);
                assert!(seen.insert(i), "{}: {i} is bound twice", p.label);
                assert_eq!(FacePart::at_landmark(i), Some(p));
            }
        }
        for i in SKULL_LANDMARKS {
            assert!(!seen.contains(&i), "anchor {i} lies on a moving part");
            assert_eq!(FacePart::at_landmark(i), None);
        }
        assert_eq!(BTreeSet::from(SKULL_LANDMARKS).len(), 20);
    }

    #[test]
    fn jaw_muscles_move_only_parts_that_ride_on_the_jaw() {
        for m in &MUSCLES {
            let part = FACE_PARTS
                .iter()
                .find(|p| p.fmaid == m.moves)
                .expect("a bound part");
            let bone = if m.on_jaw() { MANDIBLE } else { SKULL };
            assert!(part.rides.contains(&bone), "{} -> {}", m.label, part.label);
        }
        assert_eq!(MUSCLES.iter().filter(|m| m.on_jaw()).count(), 6);
    }

    #[test]
    fn every_muscle_is_bound_once_per_side_and_moves_a_part_of_its_own_side() {
        let ids: BTreeSet<u32> = MUSCLES.iter().map(|m| m.fmaid).collect();
        assert_eq!(ids.len(), MUSCLES.len());
        for m in &MUSCLES {
            let twin = MUSCLES
                .iter()
                .filter(|t| t.unsided == m.unsided && t.side != m.side)
                .count();
            assert_eq!(twin, 1, "{}", m.label);
            let part = FACE_PARTS
                .iter()
                .find(|p| p.fmaid == m.moves)
                .expect("bound");
            let own = match m.side {
                Side::Right => "Right",
                Side::Left => "Left",
            };
            assert!(part.label.starts_with(own), "{}", m.label);
        }
    }

    #[test]
    fn a_side_rides_with_its_whole_and_mirrors_the_other_side() {
        let mut sides = 0;
        for p in &FACE_PARTS {
            let Some(whole) = p.side_of else { continue };
            sides += 1;
            let w = FACE_PARTS.iter().find(|w| w.fmaid == whole).expect("bound");
            assert_eq!((w.side_of, w.rides), (None, p.rides), "{}", p.label);
            let twins: Vec<_> = FACE_PARTS
                .iter()
                .filter(|t| t.side_of == p.side_of && t.fmaid != p.fmaid)
                .collect();
            assert_eq!(twins.len(), 1, "{}", p.label);
            assert_eq!(twins[0].landmarks.len(), p.landmarks.len());
        }
        assert_eq!(sides, 6);
    }
}
