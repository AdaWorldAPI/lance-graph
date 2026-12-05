//! Global polyfill families: the LEFT half `0xF000..=0xFFFF` of a classid.
//!
//! A behaviour is addressed `class :: F###` (D-DT64-7 D11''): the right half in
//! `0xF000..=0xFFFF` names the behaviour ([`crate::class_view::is_behaviour_lens`]).
//! The left half normally names a minted OGAR concept (below `0xF000`), and a
//! consumer's behaviour on it is minted in OGAR and pulled through
//! [`crate::hotplug`].
//!
//! A left half in `0xF000..=0xFFFF` is not a concept: it names a **global
//! polyfill family**, a pattern shared by every consumer (owner ruling,
//! 2026-12-05):
//!
//! - `0xFFFF :: F###` is the core algebra (mask-RISC, relalg).
//! - `0xF000..=0xFFFE :: F###` are the other global patterns: an operator set
//!   such as ONNX or TFLite, and later shared domains such as work time, doc-ir
//!   or tickets.
//! - A consumer's own behaviour (zammad-rs, odoo-rs, the OCR recognizers on
//!   the `0x08XX` concepts) keeps a minted concept below `0xF000`.
//!
//! The families used inside lance-graph do not pass through `ogar-vocab`, so
//! they are not minted there. In return a family's behaviour is **public**:
//! every family is listed in [`FAMILIES`], any consumer may resolve it, and no
//! access gate sits in front of it. Access is decided by the calling
//! consumer's own RBAC, never by the family.
//!
//! A family number is assigned by a ledger entry, never computed. The ledger
//! is append-only: an entry is never renumbered or removed. Families are taken
//! downward from `0xFFFF`. `0xF000` (the right half) is the family's own
//! polyfill lens, the `0x020C_F000` precedent of D-DT64-7 §1g.

use crate::ogar_codebook::split_classid;

/// The lowest left half that names a global family.
pub const GLOBAL_FAMILY_FLOOR: u16 = 0xF000;

/// The right half of a family's own polyfill lens.
pub const FAMILY_LENS: u16 = 0xF000;

/// One global polyfill family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolyfillFamily {
    /// The left half of every classid in the family.
    pub left: u16,
    /// The family's name.
    pub name: &'static str,
    /// What the family's behaviours are.
    pub scope: &'static str,
}

impl PolyfillFamily {
    /// The family's own polyfill lens: `left :: 0xF000`.
    #[must_use]
    pub const fn lens(&self) -> u32 {
        compose(self.left, FAMILY_LENS)
    }
}

/// The core algebra family.
pub const CORE: u16 = 0xFFFF;
/// The ONNX operator family.
pub const ONNX: u16 = 0xFFFE;
/// The TFLite operator family.
pub const TFLITE: u16 = 0xFFFD;

/// Every global family, in ledger order. Append-only.
pub const FAMILIES: &[PolyfillFamily] = &[
    PolyfillFamily {
        left: CORE,
        name: "core",
        scope: "the core algebra: mask-RISC and relalg polyfills",
    },
    PolyfillFamily {
        left: ONNX,
        name: "onnx",
        scope: "ONNX operator signatures polyfilled over lance-graph-onnx and ndarray",
    },
    PolyfillFamily {
        left: TFLITE,
        name: "tflite",
        scope: "TFLite builtin operator signatures polyfilled over ndarray",
    },
];

/// Whether `left` is in the global family range.
#[must_use]
pub const fn is_global_family(left: u16) -> bool {
    left >= GLOBAL_FAMILY_FLOOR
}

/// The ledger entry for `left`, if one exists.
#[must_use]
pub fn family(left: u16) -> Option<&'static PolyfillFamily> {
    FAMILIES.iter().find(|f| f.left == left)
}

/// Why a classid is not a behaviour of a global family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyRefusal {
    /// The left half is below [`GLOBAL_FAMILY_FLOOR`]: a minted concept, whose
    /// behaviour is minted in OGAR.
    NotGlobal { left: u16 },
    /// The left half is in the global range but no ledger entry assigns it.
    Unlisted { left: u16 },
    /// The right half is below `0xF000`: not a behaviour.
    NotBehaviour { right: u16 },
}

/// The family a classid's behaviour belongs to, or why it belongs to none.
///
/// # Errors
///
/// A [`FamilyRefusal`] naming the half that disqualifies the classid.
pub fn admit(classid: u32) -> Result<&'static PolyfillFamily, FamilyRefusal> {
    let (left, right) = split_classid(classid);
    if !is_global_family(left) {
        return Err(FamilyRefusal::NotGlobal { left });
    }
    if right < FAMILY_LENS {
        return Err(FamilyRefusal::NotBehaviour { right });
    }
    family(left).ok_or(FamilyRefusal::Unlisted { left })
}

/// `left :: right` as a classid under the active
/// [`crate::ogar_codebook::CLASSID_ORDER`].
#[must_use]
pub const fn compose(left: u16, right: u16) -> u32 {
    match crate::ogar_codebook::CLASSID_ORDER {
        crate::ogar_codebook::ClassidOrder::CanonHigh => ((left as u32) << 16) | right as u32,
        crate::ogar_codebook::ClassidOrder::CanonLow => ((right as u32) << 16) | left as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class_view::is_behaviour_lens;
    use crate::ogar_codebook::{canonical_concept_domain, ConceptDomain};

    #[test]
    fn the_ledger_is_pinned() {
        let got: Vec<(u16, &str)> = FAMILIES.iter().map(|f| (f.left, f.name)).collect();
        assert_eq!(
            got,
            [(0xFFFF, "core"), (0xFFFE, "onnx"), (0xFFFD, "tflite")]
        );
    }

    #[test]
    fn every_family_is_global_unique_and_unassigned_in_the_codebook() {
        for (i, f) in FAMILIES.iter().enumerate() {
            assert!(is_global_family(f.left), "{}", f.name);
            assert!(FAMILIES[..i]
                .iter()
                .all(|g| g.left != f.left && g.name != f.name));
            // A minted concept domain here would collide with the family.
            assert_eq!(canonical_concept_domain(f.left), ConceptDomain::Unassigned);
            assert!(is_behaviour_lens(f.lens()));
            assert_eq!(admit(f.lens()), Ok(f));
        }
    }

    #[test]
    fn no_concept_domain_is_assigned_in_the_global_range() {
        let assigned = (GLOBAL_FAMILY_FLOOR..=u16::MAX)
            .step_by(0x100)
            .filter(|&l| canonical_concept_domain(l) != ConceptDomain::Unassigned)
            .count();
        assert_eq!(assigned, 0);
        // Can fire: the range just below the floor holds assigned domains.
        assert_ne!(canonical_concept_domain(0x0F00), ConceptDomain::Unassigned);
    }

    #[test]
    fn admit_names_the_disqualifying_half() {
        // The old ONNX lab lens: a Geo concept, not a family.
        assert_eq!(admit(0x0F00), Err(FamilyRefusal::NotGlobal { left: 0 }));
        assert_eq!(
            admit(compose(0x0F00, 0xF000)),
            Err(FamilyRefusal::NotGlobal { left: 0x0F00 })
        );
        assert_eq!(
            admit(compose(0xF123, 0xF000)),
            Err(FamilyRefusal::Unlisted { left: 0xF123 })
        );
        assert_eq!(
            admit(compose(ONNX, 0x0F00)),
            Err(FamilyRefusal::NotBehaviour { right: 0x0F00 })
        );
        assert_eq!(admit(compose(ONNX, 0xF2A0)).map(|f| f.name), Ok("onnx"));
        assert_eq!(admit(compose(CORE, 0xFFFF)).map(|f| f.name), Ok("core"));
    }

    #[test]
    fn compose_inverts_split() {
        for f in FAMILIES {
            assert_eq!(split_classid(compose(f.left, 0xF2A0)), (f.left, 0xF2A0));
        }
    }
}
