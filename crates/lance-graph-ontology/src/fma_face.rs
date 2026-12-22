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
//! Which bone a part rides on ([`FacePart::rides`]) is this module's own
//! reading of those edges.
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
}

/// One muscle: the bones it starts at and the FMA classes it pulls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Muscle {
    pub label: &'static str,
    pub fmaid: u32,
    pub origins: &'static [u32],
    pub insertions: &'static [u32],
}

const MAXILLA: u32 = 9711;
const ZYGOMATIC: u32 = 52747;
const FRONTAL: u32 = 52734;
const LACRIMAL: u32 = 52741;
const SPHENOID: u32 = 52736;
const MODIOLUS: u32 = 46837;
const TARSAL_PLATE: u32 = 59086;
const SKIN_OF_UPPER_LIP: u32 = 24765;
const UPPER_LIP: u32 = 59817;
const LOWER_LIP: u32 = 59818;
const CHIN: u32 = 46495;

/// The ten parts measured against the vectors.
pub const FACE_PARTS: [FacePart; 10] = [
    FacePart {
        label: "Right eyebrow",
        fmaid: 54238,
        landmarks: &[46, 52, 53, 55, 63, 65, 66, 70, 105, 107],
        rides: &[SKULL],
    },
    FacePart {
        label: "Left eyebrow",
        fmaid: 54239,
        landmarks: &[276, 282, 283, 285, 293, 295, 296, 300, 334, 336],
        rides: &[SKULL],
    },
    FacePart {
        label: "Right upper eyelid",
        fmaid: 54440,
        landmarks: &[159, 158, 160, 157, 161],
        rides: &[SKULL],
    },
    FacePart {
        label: "Left upper eyelid",
        fmaid: 54441,
        landmarks: &[386, 385, 387, 384, 388],
        rides: &[SKULL],
    },
    FacePart {
        label: "Upper lip",
        fmaid: UPPER_LIP,
        landmarks: &[0, 11, 12, 13, 37, 267, 82, 312],
        rides: &[SKULL],
    },
    FacePart {
        label: "Lower lip",
        fmaid: LOWER_LIP,
        landmarks: &[14, 15, 16, 17, 87, 317, 84, 314],
        rides: &[MANDIBLE],
    },
    FacePart {
        label: "Right angle of mouth",
        fmaid: 319_532,
        landmarks: &[61, 76, 62, 78, 146, 185],
        rides: &[SKULL, MANDIBLE],
    },
    FacePart {
        label: "Left angle of mouth",
        fmaid: 319_534,
        landmarks: &[291, 306, 292, 308, 375, 409],
        rides: &[SKULL, MANDIBLE],
    },
    FacePart {
        label: "Chin",
        fmaid: CHIN,
        landmarks: &[152, 148, 377, 175, 199, 171, 396],
        rides: &[MANDIBLE],
    },
    FacePart {
        label: "Tip of nose",
        fmaid: 59518,
        landmarks: &[1, 4, 5, 44, 274],
        rides: &[SKULL],
    },
];

/// Muscles that start on bone and pull a bound part or the tissue next to it.
/// A selection, not every facial muscle.
pub const MUSCLES: [Muscle; 9] = [
    Muscle {
        label: "Orbicularis oculi",
        fmaid: 46779,
        origins: &[FRONTAL, LACRIMAL],
        insertions: &[TARSAL_PLATE],
    },
    Muscle {
        label: "Levator palpebrae superioris",
        fmaid: 49041,
        origins: &[SPHENOID],
        insertions: &[TARSAL_PLATE],
    },
    Muscle {
        label: "Levator labii superioris alaeque nasi",
        fmaid: 46802,
        origins: &[MAXILLA],
        insertions: &[UPPER_LIP],
    },
    Muscle {
        label: "Zygomaticus minor",
        fmaid: 46811,
        origins: &[ZYGOMATIC],
        insertions: &[SKIN_OF_UPPER_LIP],
    },
    Muscle {
        label: "Zygomaticus major",
        fmaid: 46810,
        origins: &[ZYGOMATIC],
        insertions: &[MODIOLUS],
    },
    Muscle {
        label: "Levator anguli oris",
        fmaid: 46822,
        origins: &[MAXILLA],
        insertions: &[MODIOLUS],
    },
    Muscle {
        label: "Depressor anguli oris",
        fmaid: 46828,
        origins: &[MANDIBLE],
        insertions: &[MODIOLUS],
    },
    Muscle {
        label: "Depressor labii inferioris",
        fmaid: 46816,
        origins: &[MANDIBLE],
        insertions: &[LOWER_LIP],
    },
    Muscle {
        label: "Mentalis",
        fmaid: 46825,
        origins: &[MANDIBLE],
        insertions: &[CHIN],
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
    fn jaw_muscles_pull_only_parts_that_ride_on_the_jaw() {
        for m in &MUSCLES {
            for part in FACE_PARTS
                .iter()
                .filter(|p| m.insertions.contains(&p.fmaid))
            {
                let bone = if m.on_jaw() { MANDIBLE } else { SKULL };
                assert!(part.rides.contains(&bone), "{} -> {}", m.label, part.label);
            }
        }
        assert_eq!(MUSCLES.iter().filter(|m| m.on_jaw()).count(), 3);
    }
}
