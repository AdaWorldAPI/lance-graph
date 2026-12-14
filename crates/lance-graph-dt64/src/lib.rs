//! DT64: the ClassId-addressed binding store.
//!
//! D-DRDT §1: "DT is the existing DTO binding store, addressed by ClassId:
//! `ClassId → class schema + method schema`". D-DT64-6 §1 (D4, D5, D6) and §3
//! give its rules; D-DRDT §4 lists what the contract did not yet carry, and
//! this crate closes those four gaps:
//!
//! 1. **Method identity independent of its name.** [`MethodId`] plus a
//!    [`SigRev`] signature revision. The source name
//!    (`MethodSig::name`, `ActionDef::predicate`) rides along as
//!    [`MethodBinding::name`] and is never the identity.
//! 2. **K3, conjunctive guards.** [`Guard`] is a
//!    [`set_algebra::SetExpr`](lance_graph_contract::set_algebra::SetExpr)
//!    under a declared [`Logic`]: the same description Quack's WHERE
//!    evaluates (D-DT64-6 §3, "WHEN is a Quack WHERE into a guard mask G").
//!    The store keeps it; it evaluates nothing.
//! 3. **Effect order.** [`MethodBinding::effects`] is an ordered list, so two
//!    methods with the same read and write sets and different order stay
//!    distinct (the CR-H0 negative mold, D-DT64-6 §3).
//! 4. **One lookup.** [`BindStore::resolve`] joins the class schema (read
//!    through a [`ClassView`], never copied) with the method schema for one
//!    classid at one schema revision.
//!
//! # What is stored, and what is not
//!
//! Bindings and their version log only (the D-DT64-6 §4 reading of the Q0
//! contract): per classid, its [`ClassSchema`] and [`MethodBinding`]s; and the
//! append-only route log from a DR position to a classid. No business value,
//! no field label (labels come from the [`ClassView`] at resolution), no
//! evaluator, no persistence path.
//!
//! # Immutability (D5) and replay
//!
//! A classid's behaviour never changes once registered.
//! [`BindStore::register`] is idempotent for an identical binding and refuses
//! any other with [`Refusal::BehaviourImmutable`]. An override is a new
//! derived classid ([`BindStore::register_derived`]) plus a re-route
//! ([`BindStore::route`]). Only routing is versioned: [`BindStore::routed_at`]
//! answers which classid a position routed to at a [`RouteVersion`], and that
//! classid's behaviour is the same today as then.
//!
//! # UNKNOWN is never empty
//!
//! An unregistered classid, an unrouted position, an unknown method, a
//! dropped guard, a mismatched revision: each is a named [`Refusal`], never an
//! empty answer that reads as "no behaviour" (D-SAG-6 F06).
//!
//! # Classids
//!
//! A bound class is a `u32`, the key [`ActionDef::object_class`] and
//! [`ClassMethods::classid`] already use. A classid is a codebook lens: its
//! field basis is the [`ClassView`] of its concept half ([`view_class`], the
//! codebook's own `classid_concept` split), labels are resolved late through
//! that view, and its entries are the [`MethodId`]s inside it. A codebook item
//! never gets a classid of its own. A behaviour lens (right half `0xF###`,
//! [`is_behaviour_lens`]) is the exception: its basis is read by its FULL
//! classid ([`ClassView::lens_fields`], O9), never from its concept half.
//! Either basis is read at the bound revision: the source's own record of
//! that revision ([`ClassView::fields_at`], [`ClassView::lens_fields_at`])
//! when it keeps one, else its current basis. At registration that current
//! basis is the caller's claim for the declared revision and becomes the
//! anchor (it cannot be proved: a view does not say which revision it is
//! now); at resolution the current basis is accepted only when it equals the
//! anchor.
//!
//! # Agnostic algebra, switched by the classid
//!
//! Addresses and algebra methods are agnostic. The algebra is the polyfill
//! (D-DT64-6 D4), classid-free global behaviour (D6): `lance-graph-relalg`
//! describes, `lance-graph-mask-risc`'s op vocabulary folds, `ndarray::simd`
//! computes. The polyfill vocabulary is one meaning surface like any other: one
//! lens classid, its words are the fields of that lens, their labels come
//! from its [`ClassView`], and a word is a field position ([`AlgebraRef`]), so
//! a set of words is a [`WideFieldMask`]. No word gets a classid of its own.
//! The store binds the lens ([`BindStore::declare_algebra`]: schema revision
//! and each word's operand count) so a binding can be checked; it decides
//! nothing about what a word does. A consumer classid switches labels (its
//! [`ClassView`]) and polyfill (its bindings' [`Effect`]s, each a word with
//! ordered operands) over them. Two consumers reuse a word by naming its
//! position; [`BindStore::users_of`] lists them, and
//! [`BindStore::words_used`] gives a class's words as a mask over the lens.
//!
//! [`ActionDef::object_class`]: lance_graph_contract::action::ActionDef::object_class
//! [`ClassMethods::classid`]: lance_graph_contract::codegen_manifest::ClassMethods::classid

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

use lance_graph_contract::class_view::{is_behaviour_lens, ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ogar_codebook::classid_concept;
use lance_graph_contract::ontology::FieldRef;
use lance_graph_contract::property::{PropertySchema, PropertySpec};
use lance_graph_contract::set_algebra::{normalize, normalize_kleene, Logic, Res, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};

#[cfg(all(not(debug_assertions), feature = "disable-bound-digest"))]
compile_error!("disable-bound-digest is for disable runs in debug builds only");
#[cfg(all(not(debug_assertions), feature = "disable-source-basis"))]
compile_error!("disable-source-basis is for disable runs in debug builds only");
#[cfg(all(not(debug_assertions), feature = "disable-borrow-all-at-frame"))]
compile_error!("disable-borrow-all-at-frame is for disable runs in debug builds only");

pub mod dr;

pub use dr::{
    Axis, Claim, CodeRead, CodeSpaceId, CodeTable, Extent, KeepRefusal, KeptId, RouteVersion,
    ValueKey, Width, MAX_RESERVED,
};
pub mod lane;
pub mod relation;
pub mod rubicon;
pub mod tflite;
use dr::{RouteLog, RouteRefusal};
pub use lane::{
    BoundLanes, CoordSpace, LaneAddr, LaneBinding, LaneRefusal, LaneRequest, LaneSource, LawId,
    LawLane, PresenceSource, PresentLane, PresentLanes, RouteAt, SelAddr, SelectionSource,
};
pub use relation::{
    reach_path, relation_reach, relation_rows, ReachBuf, ReachPart, ReachRefusal, ReachStats,
    RelNo, RelationRefusal, RelationRows, RelationSource, UNREACHED,
};

/// A method's identity within its class, independent of its source name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MethodId(pub u32);

/// A method's signature revision. A reference made against one revision is
/// refused under another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SigRev(pub u32);

/// A class's schema revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SchemaRev(pub u32);

/// A polyfill word: a field position under the polyfill's lens classid. The
/// word's name (a mask-risc op, an `ndarray::simd` facade word) is that
/// field's label in the lens's [`ClassView`], resolved late like any other
/// label; the store never resolves or runs the word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlgebraRef {
    pub lens: u32,
    pub word: u8,
}

/// A bound polyfill lens: its schema, as for any class, and the operand count
/// of each word (one per field position).
#[derive(Debug, Clone, PartialEq, Eq)]
struct AlgebraLens {
    schema: ClassSchema,
    arity: Vec<u8>,
}

/// One DO step: which field position of the class it writes, the polyfill
/// word that writes it, and what it reads. A method's effects are an ORDERED
/// list.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Effect {
    /// Field position in the class basis (the `WideFieldMask` bit).
    pub target: u8,
    pub algebra: AlgebraRef,
    /// What the step reads, in order. Order is load-bearing (a `Sub` or a
    /// keyed count), so two steps with the same entry and different arguments
    /// are different steps.
    pub args: Vec<Arg>,
}

/// One input of an effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arg {
    /// A field position of the bound class (checked against its basis).
    Field(u8),
    /// A constant parameter: a key column index, a lane.
    Const(i64),
    /// The presence plane of field `p`'s stored lane: a row's bit is 1 when
    /// the value is present and 0 when it is absent (EXO-294: absent means
    /// presence bit 0 with value 0). The operand is a mask, not a value, so
    /// a step can read `IS NULL` as `IntNot` of it. `p` must be a field the
    /// method declares it reads: a value computed by an earlier step has no
    /// stored presence (EXO-296).
    Present(u8),
}

/// WHEN: a guard over the population, stated as the set description Quack's
/// WHERE evaluates, under a declared logic. Conjunction is
/// [`SetExpr::And`]; a [`Logic::Kleene`] guard is three-valued, and a row
/// where it is UNKNOWN does not fire.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Guard {
    pub expr: SetExpr,
    pub logic: Logic,
}

impl Guard {
    pub fn new(expr: SetExpr, logic: Logic) -> Guard {
        Guard { expr, logic }
    }

    /// What a router carries to prove it kept this guard: the expression's
    /// normal form under the guard's own logic. Two guards with equal
    /// witnesses fire on the same rows. Under [`Logic::Kleene`] the witness is
    /// the TRUE-rows form ([`normalize_kleene`]), which is all a guard is read
    /// as.
    pub fn witness(&self) -> GuardWitness {
        let normal = match self.logic {
            Logic::TwoValued => normalize(&self.expr),
            Logic::Kleene => normalize_kleene(&self.expr).into_where_true(),
        };
        GuardWitness {
            normal,
            logic: self.logic,
        }
    }
}

/// See [`Guard::witness`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GuardWitness {
    normal: SetExpr,
    logic: Logic,
}

/// Whether a method needs field values, or only the map (D-DRAV-1 §2: map and
/// value lifetimes are separate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueDemand {
    MapOnly,
    Values,
}

/// One method's binding: identity, ON × WHEN × DO, and what it needs from the
/// population. Several bindings may share a cell; all are kept.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MethodBinding {
    pub id: MethodId,
    pub sig_rev: SigRev,
    /// The source name (`MethodSig::name`, `ActionDef::predicate`). Carried,
    /// never used as identity.
    pub name: String,
    /// ON: the field positions whose change triggers the method.
    pub on: WideFieldMask,
    /// WHEN: `None` for an unguarded method.
    pub when: Option<Guard>,
    pub reads: WideFieldMask,
    /// DO, in order.
    pub effects: Vec<Effect>,
    pub population: Population,
    pub truth: Truth,
    pub demand: ValueDemand,
}

impl MethodBinding {
    /// The field positions the effects write, as an unordered set. Equal
    /// write sets do not make two bindings equal: the order is in
    /// [`MethodBinding::effects`].
    pub fn writes(&self) -> WideFieldMask {
        let targets: Vec<u8> = self.effects.iter().map(|e| e.target).collect();
        WideFieldMask::from_positions(&targets)
    }

    /// Every field the method touches: ON, reads and writes. Intersected with
    /// a meaning mask it says what behaviour touches risk.
    pub fn footprint(&self) -> WideFieldMask {
        self.on.union(&self.reads).union(&self.writes())
    }
}

/// A class's schema as bound: the schema revision, the field count the
/// methods were bound against, and the extent the consumer chose. The field
/// basis itself is the [`ClassView`] class [`view_class`] of the classid,
/// never declared here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClassSchema {
    pub schema_rev: SchemaRev,
    pub field_count: usize,
    pub extent: Extent,
}

/// The [`ClassView`] class a classid is read through: its concept half, by
/// the codebook's own split ([`classid_concept`]). The classid is the lens;
/// this crate does no bit arithmetic of its own. A behaviour lens
/// ([`is_behaviour_lens`]) is not read through it: its basis is keyed by the
/// full classid (O9).
pub fn view_class(class: u32) -> ClassId {
    classid_concept(class)
}

/// The widest basis a [`WideFieldMask`] addresses (positions are `u8`).
pub const MAX_FIELDS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ClassEntry {
    schema: ClassSchema,
    methods: Vec<MethodBinding>,
    derived_from: Option<u32>,
    /// The witness of the ordered field basis the methods were bound against
    /// (Decision J): read from the source at registration, never a copy.
    basis: BasisDigest,
    /// Each method's binding digest ([`binding_digest`]), in the order of
    /// `methods`. Computed once at registration; [`BindStore::admit`] compares
    /// a reference's stamp against this stored value, never against one the
    /// reference carries in.
    bindings: Vec<u128>,
}

/// The witness of one ordered field basis (D-DT64-7 Decision J, O10's
/// "versioned schema/basis witness"): a 128-bit FNV-1a digest of a canonical,
/// length-prefixed encoding of the basis's `predicate_iri`s in position order.
/// Labels, templates and anything locale-bound are not part of it, so a
/// label-only rename keeps the digest and a reorder, a replaced predicate, an
/// added or a removed field each change it.
///
/// What it does and does not prove. The store keeps the digest, not the
/// predicates (DT64 copies no meaning). Equal digests mean equal ordered
/// predicate sequences UNLESS two encodings collide; the encoding is
/// injective (every length is prefixed), so a collision needs two distinct
/// byte strings with one FNV-1a 128 value. That is negligible for a source
/// that drifts by accident and NOT excluded for one that is built to collide:
/// FNV is not a cryptographic hash. The digest detects change of a source; it
/// does not authenticate one (that is O10's owner/activation binding, still
/// open) and it never grants execution.
///
/// A lane source keeps the digest of the basis it built its position table
/// from and hands it back through [`LaneSource::basis`](crate::LaneSource::basis);
/// binding and every check compare it with the store's as one `u128`, so a
/// source built over another ordering of the same fields is refused instead
/// of read (EXO-469, cold basis integrity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BasisDigest(u128);

impl BasisDigest {
    /// Cold: the witness of the basis [`BindStore::register`] reads `class`
    /// through at `rev` (see [`registered_basis`]). `None` for a lens the
    /// view holds no basis for. A lane source calls this once, where it
    /// builds its position table from the same basis.
    pub fn registered<V: ClassView + ?Sized>(
        view: &V,
        class: u32,
        rev: SchemaRev,
    ) -> Option<BasisDigest> {
        registered_basis(view, class, rev).map(BasisDigest::of)
    }

    /// Cold: the witness of an ordered basis.
    pub fn of_basis(fields: &[FieldRef]) -> BasisDigest {
        BasisDigest::of(fields)
    }

    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

    fn of(fields: &[FieldRef]) -> BasisDigest {
        let mut h = Self::OFFSET;
        h = Self::eat(h, b"dt64.basis.v1");
        h = Self::eat(h, &(fields.len() as u64).to_le_bytes());
        for f in fields {
            let iri = f.predicate_iri.as_bytes();
            h = Self::eat(h, &(iri.len() as u64).to_le_bytes());
            h = Self::eat(h, iri);
        }
        BasisDigest(h)
    }

    fn eat(mut h: u128, bytes: &[u8]) -> u128 {
        for &b in bytes {
            h ^= u128::from(b);
            h = h.wrapping_mul(Self::PRIME);
        }
        h
    }
}

/// Which answer of the [`ClassView`] a basis was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasisSource {
    /// [`ClassView::fields_at`] or [`ClassView::lens_fields_at`]: the
    /// source's own record of the basis at the bound revision.
    Historical,
    /// [`ClassView::fields`] or [`ClassView::lens_fields`]: the basis now. At
    /// resolution it is accepted only when it is proved equal to the bound
    /// one; at registration it is taken, unproved, as the declared
    /// revision's.
    Current,
}

/// A reference a router (DR #4) carries to a method: the class, the method
/// identity, the signature revision it was made against, the witness of the
/// guard it kept, and the [`Stamp`] of the store that issued it.
///
/// Only [`BindStore::method_ref`] issues one. The stamp's fields are private,
/// so a reference built elsewhere can only copy the stamp of a reference that
/// store issued; [`BindStore::admit`] still checks every other field against
/// the binding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MethodRef {
    pub class: u32,
    pub method: MethodId,
    pub sig_rev: SigRev,
    pub guard: Option<GuardWitness>,
    pub stamp: Stamp,
}

/// Which store issued a [`MethodRef`] and which binding it was issued for.
///
/// `issuer` points at the issuing [`BindStore`]'s identity; `binding` is the
/// binding digest the store held for the method when it issued the reference.
/// Neither can be set outside this crate:
///
/// ```compile_fail
/// let _ = lance_graph_dt64::Stamp { issuer: std::sync::Weak::new(), binding: 0 };
/// ```
#[derive(Debug, Clone)]
pub struct Stamp {
    issuer: Weak<()>,
    binding: u128,
}

impl Stamp {
    /// The binding digest the issuing store held for the method. Read-only:
    /// a consumer may hash it into its own identities (R2IL's `plan_id`), but
    /// [`BindStore::admit`] never trusts it over the stored one.
    pub fn binding(&self) -> u128 {
        self.binding
    }
}

impl PartialEq for Stamp {
    fn eq(&self, other: &Stamp) -> bool {
        Weak::ptr_eq(&self.issuer, &other.issuer) && self.binding == other.binding
    }
}

impl Eq for Stamp {}

impl Hash for Stamp {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Weak::as_ptr(&self.issuer).hash(state);
        self.binding.hash(state);
    }
}

/// The digest of one method's binding in its class: the classid, the class's
/// basis witness, the method identity and signature revision, ON and reads,
/// the ordered effects with their tagged arguments, each effect's lens
/// revision and word arity, and the population, truth and value demand.
///
/// FNV-1a 128 with [`BasisDigest`]'s constants under the domain tag
/// `dt64.binding.v1`; every variable-length part is length-prefixed. The
/// source `name` is not part of it (it is never identity), and neither is the
/// guard: [`BindStore::admit`] compares the guard witness structurally. Like
/// the basis witness, it detects a different binding; it does not
/// authenticate one.
fn binding_digest(
    class: u32,
    basis: BasisDigest,
    m: &MethodBinding,
    algebra: &BTreeMap<u32, AlgebraLens>,
) -> u128 {
    let eat = BasisDigest::eat;
    let mut h = BasisDigest::OFFSET;
    h = eat(h, b"dt64.binding.v1");
    h = eat(h, &class.to_le_bytes());
    h = eat(h, &basis.0.to_le_bytes());
    h = eat(h, &m.id.0.to_le_bytes());
    h = eat(h, &m.sig_rev.0.to_le_bytes());
    for mask in [&m.on, &m.reads] {
        let positions: Vec<u8> = mask_positions(mask).collect();
        h = eat(h, &(positions.len() as u64).to_le_bytes());
        h = eat(h, &positions);
    }
    h = eat(h, &(m.effects.len() as u64).to_le_bytes());
    for e in &m.effects {
        h = eat(h, &[e.target]);
        h = eat(h, &e.algebra.lens.to_le_bytes());
        h = eat(h, &[e.algebra.word]);
        // Registration has already refused an effect whose lens or word is
        // unbound, so both are present here.
        let lens = algebra.get(&e.algebra.lens);
        let rev = lens.map_or(u32::MAX, |l| l.schema.schema_rev.0);
        let arity = lens
            .and_then(|l| l.arity.get(usize::from(e.algebra.word)))
            .copied()
            .unwrap_or(u8::MAX);
        h = eat(h, &rev.to_le_bytes());
        h = eat(h, &[arity]);
        h = eat(h, &(e.args.len() as u64).to_le_bytes());
        for a in &e.args {
            match a {
                Arg::Field(p) => h = eat(h, &[0, *p]),
                Arg::Const(c) => {
                    h = eat(h, &[1]);
                    h = eat(h, &c.to_le_bytes());
                }
                Arg::Present(p) => h = eat(h, &[2, *p]),
            }
        }
    }
    let population = match m.population {
        Population::Distinct => 0u8,
        Population::Bag => 1,
    };
    let truth = match m.truth {
        Truth::TwoValued => 0u8,
        Truth::ThreeValued => 1,
    };
    let demand = match m.demand {
        ValueDemand::MapOnly => 0u8,
        ValueDemand::Values => 1,
    };
    eat(h, &[population, truth, demand])
}

/// Why the store refused. Every arm is a named UNKNOWN or conflict; none is an
/// empty answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The classid has no binding.
    UnknownClass(u32),
    /// A behaviour lens (right half `0xF###`) whose basis the view does not
    /// know by its full classid. It is never read from its left half.
    UnknownLensBasis(u32),
    /// The classid is bound to other behaviour (D5). Override with a derived
    /// classid and a re-route.
    BehaviourImmutable(u32),
    /// Two bindings in one class share a MethodId.
    DuplicateMethodId { class: u32, method: MethodId },
    /// A binding names a field position at or past the class's field count.
    FieldOutOfBasis {
        class: u32,
        method: MethodId,
        position: u8,
    },
    /// A guard's residual names a lane at or past the class's field count. A
    /// guard lane is a field position of the class the method is bound to.
    GuardLaneOutOfBasis {
        class: u32,
        method: MethodId,
        lane: u16,
    },
    /// The declared field count exceeds [`MAX_FIELDS`].
    BasisTooWide { class: u32, field_count: usize },
    /// More fields than the class reserved on its Property axis.
    FieldsExceedExtent {
        class: u32,
        field_count: usize,
        reserved: usize,
    },
    /// More methods than the class reserved on its Predicate axis.
    MethodsExceedExtent {
        class: u32,
        methods: usize,
        reserved: usize,
    },
    /// A reservation wider than the axis can address: identity and predicate
    /// up to [`MAX_RESERVED`], property up to [`MAX_FIELDS`] (a
    /// `WideFieldMask` position is a `u8`).
    ReservationTooWide {
        class: u32,
        axis: &'static str,
        reserved: usize,
    },
    /// A route to a position outside the class's identity reservation.
    OutsideReservation {
        class: u32,
        position: u16,
        reserved: usize,
    },
    /// Asked at another schema revision than the one bound.
    SchemaRevisionMismatch {
        class: u32,
        bound: SchemaRev,
        asked: SchemaRev,
    },
    /// The [`ClassView`] no longer has the field count the methods were bound
    /// against. At registration, the view's basis does not have the declared
    /// field count.
    FieldBasisChanged {
        class: u32,
        bound: usize,
        view: usize,
    },
    /// Two classids read through one basis (the same concept half, or the
    /// same full lens classid) at the same schema revision bind two different
    /// bases. A revision has one basis (Decision J), so the later registration
    /// is refused. This is a fail-closed refusal, not an adjudication: the
    /// first registration anchors the revision, whether or not it was right.
    /// Polyfill lenses (`declare_algebra`) are not part of this check.
    BasisConflict {
        class: u32,
        other: u32,
        schema_rev: SchemaRev,
    },
    /// Same revision and field count, other ordered `predicate_iri`s than the
    /// basis the methods were bound against: a reorder or a replaced field
    /// (Decision J). `source` says which answer of the view disagreed: its
    /// own history for that revision, or (when it keeps none) its current
    /// basis.
    PredicateBasisChanged {
        class: u32,
        schema_rev: SchemaRev,
        source: BasisSource,
    },
    /// The class has no method with this identity.
    UnknownMethod { class: u32, method: MethodId },
    SignatureRevisionMismatch {
        class: u32,
        method: MethodId,
        bound: SigRev,
        asked: SigRev,
    },
    /// The method is guarded and the reference carries no guard witness.
    GuardDropped { class: u32, method: MethodId },
    /// The reference carries a guard the method does not have.
    GuardAdded { class: u32, method: MethodId },
    /// The reference carries another guard than the bound one.
    GuardMismatch { class: u32, method: MethodId },
    /// The reference's stamp carries another binding digest than the one this
    /// store holds for the method: it was issued for other behaviour (for
    /// example, by another store that bound other effects under the same
    /// classid and method identity).
    BindingMismatch { class: u32, method: MethodId },
    /// The reference (or a plan prepared from it) was issued by another
    /// store. A clone of a store is another store.
    ForeignStore { class: u32 },
    /// An effect names a lens that is not bound, or a position outside it.
    UnknownAlgebra {
        class: u32,
        method: MethodId,
        algebra: AlgebraRef,
    },
    /// An effect passes another number of operands than the entry takes.
    ArityMismatch {
        class: u32,
        method: MethodId,
        algebra: AlgebraRef,
        expected: u8,
        got: usize,
    },
    /// Step `effect` reads a field that is neither in the method's `reads`
    /// nor written by an earlier step: read before written.
    UndeclaredRead {
        class: u32,
        method: MethodId,
        effect: usize,
        position: u8,
    },
    /// The polyfill lens is already bound with other content.
    AlgebraImmutable(u32),
    /// No classid was routed to the position at that version.
    Unrouted {
        position: u16,
        version: RouteVersion,
    },
    /// The version is past the end of the route log.
    FutureVersion {
        asked: RouteVersion,
        current: RouteVersion,
    },
    /// A method reference of `class` was offered for a position that did not
    /// route to `class` at the captured version, or does not now
    /// ([`BindStore::admit_routed`]).
    NotRoutedClass {
        position: u16,
        captured: Option<u32>,
        now: Option<u32>,
        class: u32,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Refusal {}

impl From<RouteRefusal> for Refusal {
    fn from(r: RouteRefusal) -> Refusal {
        match r {
            RouteRefusal::OutsideReservation {
                class,
                position,
                reserved,
            } => Refusal::OutsideReservation {
                class,
                position,
                reserved,
            },
            RouteRefusal::FutureVersion { asked, current } => {
                Refusal::FutureVersion { asked, current }
            }
        }
    }
}

/// The result of one lookup: the class schema as bound, its fields as the
/// [`ClassView`] answered them for the bound revision (borrowed), and its
/// methods. A value of this type is the answer of a lookup, not a witness:
/// its fields are public, so one assembled by hand proves nothing. A
/// `Resolved` returned by [`BindStore::resolve`] has passed the revision,
/// count and predicate-witness checks; one returned by
/// [`BindStore::resolve_algebra`] has passed revision and count only.
#[derive(Debug, Clone, Copy)]
pub struct Resolved<'s, 'v> {
    pub class: u32,
    pub schema: &'s ClassSchema,
    pub fields: &'v [FieldRef],
    pub methods: &'s [MethodBinding],
    pub derived_from: Option<u32>,
}

/// One row of the fieldview projection (the Redmine ERB fieldview pattern,
/// OGAR `ogar-render-askama::field_view::FieldView` minus the value): the
/// field's mask position is its layout address, and its label and predicate
/// are borrowed late from the [`ClassView`]. The store holds no values; a
/// renderer pairs each row with the consumer's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldRow<'v> {
    pub position: u8,
    pub label: &'v str,
    pub predicate: &'v str,
}

/// A fieldview row with its meaning (see [`Resolved::field_meaning`]).
#[derive(Debug, Clone, Copy)]
pub struct FieldMeaning<'v, 'p> {
    pub row: FieldRow<'v>,
    /// The field's semantics by predicate; `None` is UNKNOWN.
    pub spec: Option<&'p PropertySpec>,
}

impl<'s, 'v> Resolved<'s, 'v> {
    /// Every method whose ON includes `field`, in registration order. Several
    /// are normal and all are returned.
    pub fn methods_on(&self, field: u8) -> impl Iterator<Item = &'s MethodBinding> {
        self.methods.iter().filter(move |m| m.on.has(field))
    }

    /// The fieldview: the fields `mask` selects, ascending by position, with
    /// their labels. A position past the class's basis selects nothing.
    pub fn field_view<'m>(&self, mask: &'m WideFieldMask) -> impl Iterator<Item = FieldRow<'v>> + 'm
    where
        'v: 'm,
    {
        let fields = self.fields;
        mask_positions(mask).filter_map(move |p| {
            fields.get(usize::from(p)).map(|f| FieldRow {
                position: p,
                label: f.label.as_str(),
                predicate: f.predicate_iri.as_str(),
            })
        })
    }

    /// The fieldview with meaning: each selected row joined by predicate to
    /// its [`PropertySpec`] (obligation, semantic type, marking). `spec` is
    /// `None` when the schema has no entry: UNKNOWN meaning, never a default.
    pub fn field_meaning<'m, 'p>(
        &self,
        mask: &'m WideFieldMask,
        schema: &'p PropertySchema,
    ) -> impl Iterator<Item = FieldMeaning<'v, 'p>> + 'm
    where
        'v: 'm,
        'p: 'm,
    {
        self.field_view(mask).map(move |row| FieldMeaning {
            row,
            spec: schema.get(row.predicate),
        })
    }

    /// A mask from meaning: the lens's fields whose spec satisfies `pred`
    /// (a risk mask is `|s| s.marking >= Marking::Pii`, a presence obligation
    /// is `|s| s.kind == PropertyKind::Required`). A field with no spec is
    /// never selected, whatever `pred` would say about a default.
    pub fn mask_where(
        &self,
        schema: &PropertySchema,
        pred: impl Fn(&PropertySpec) -> bool,
    ) -> WideFieldMask {
        self.positions(|f| schema.get(&f.predicate_iri).is_some_and(&pred))
    }

    /// The lens's fields the schema says nothing about: UNKNOWN meaning,
    /// surfaced rather than defaulted.
    pub fn unspecified(&self, schema: &PropertySchema) -> WideFieldMask {
        self.positions(|f| schema.get(&f.predicate_iri).is_none())
    }

    fn positions(&self, keep: impl Fn(&FieldRef) -> bool) -> WideFieldMask {
        let picked: Vec<u8> = self
            .fields
            .iter()
            .enumerate()
            .filter(|(_, f)| keep(f))
            .filter_map(|(i, _)| u8::try_from(i).ok())
            .collect();
        WideFieldMask::from_positions(&picked)
    }

    /// The methods whose [`MethodBinding::footprint`] meets `mask`: the
    /// behaviour a risk or RBAC mask reaches, in registration order.
    pub fn methods_touching<'m>(
        &self,
        mask: &'m WideFieldMask,
    ) -> impl Iterator<Item = &'s MethodBinding> + 'm
    where
        's: 'm,
    {
        self.methods
            .iter()
            .filter(move |m| !m.footprint().intersect(mask).is_empty())
    }

    /// The action addresses the class exposes: its method ordinals, in
    /// registration order (fieldview charter T2: behaviour by address only).
    pub fn action_ordinals(&self) -> impl Iterator<Item = MethodId> + 's {
        self.methods.iter().map(|m| m.id)
    }
}

/// The binding store. Building it takes `&mut self`; every read is `&self`.
///
/// Each store has its own identity, which the [`Stamp`] of every
/// [`MethodRef`] it issues points at. A clone gets a fresh identity: it
/// refuses the original's references ([`Refusal::ForeignStore`]) and the
/// original refuses the clone's.
#[derive(Debug, Default)]
pub struct BindStore {
    classes: BTreeMap<u32, ClassEntry>,
    /// The bound polyfill lenses, by lens classid (D6).
    algebra: BTreeMap<u32, AlgebraLens>,
    /// DR's route log. The store binds; DR routes.
    routes: RouteLog,
    /// The store's identity. Never shared: `Clone` mints a new one.
    identity: Arc<()>,
}

impl Clone for BindStore {
    fn clone(&self) -> BindStore {
        BindStore {
            classes: self.classes.clone(),
            algebra: self.algebra.clone(),
            routes: self.routes.clone(),
            identity: Arc::new(()),
        }
    }
}

impl BindStore {
    pub fn new() -> BindStore {
        BindStore::default()
    }

    /// Bind `class` against the ordered field basis `view` gives it at
    /// `schema.schema_rev` (Decision J): the source's history for that
    /// revision when it keeps one, else its current basis. The basis must
    /// have `schema.field_count` fields; the store keeps its witness, never the
    /// fields. Another classid read through the same basis at the same
    /// revision must have bound the same one ([`Refusal::BasisConflict`]).
    ///
    /// Not proved: when the view keeps no history for that revision, its
    /// CURRENT basis is taken as that revision's. A [`ClassView`] does not say
    /// which revision its current basis is, so the store cannot tell a source
    /// that has since moved on; the caller vouches for it. Nor does the store
    /// know who supplied the view (O10's owner binding is open).
    ///
    /// Idempotent for an identical binding over an identical basis; any other
    /// binding of an already bound class, including the same methods over
    /// another basis, is refused (D5).
    pub fn register<V: ClassView + ?Sized>(
        &mut self,
        view: &V,
        class: u32,
        schema: ClassSchema,
        methods: Vec<MethodBinding>,
    ) -> Result<(), Refusal> {
        self.insert(view, class, schema, methods, None)
    }

    /// Bind `class` as an override of the bound class `base` (D-DT64-6 §3).
    /// `base` keeps its behaviour; route positions to `class` to use it.
    pub fn register_derived<V: ClassView + ?Sized>(
        &mut self,
        view: &V,
        base: u32,
        class: u32,
        schema: ClassSchema,
        methods: Vec<MethodBinding>,
    ) -> Result<(), Refusal> {
        if !self.classes.contains_key(&base) {
            return Err(Refusal::UnknownClass(base));
        }
        if base == class {
            return Err(Refusal::BehaviourImmutable(class));
        }
        self.insert(view, class, schema, methods, Some(base))
    }

    fn insert<V: ClassView + ?Sized>(
        &mut self,
        view: &V,
        class: u32,
        schema: ClassSchema,
        methods: Vec<MethodBinding>,
        derived_from: Option<u32>,
    ) -> Result<(), Refusal> {
        validate(class, &schema, &methods)?;
        for m in &methods {
            for e in &m.effects {
                let (method, algebra) = (m.id, e.algebra);
                let inputs = self.arity(algebra).ok_or(Refusal::UnknownAlgebra {
                    class,
                    method,
                    algebra,
                })?;
                if usize::from(inputs) != e.args.len() {
                    return Err(Refusal::ArityMismatch {
                        class,
                        method,
                        algebra,
                        expected: inputs,
                        got: e.args.len(),
                    });
                }
            }
        }
        let (fields, _) = basis_at(view, class, schema.schema_rev)?;
        if fields.len() != schema.field_count {
            return Err(Refusal::FieldBasisChanged {
                class,
                bound: schema.field_count,
                view: fields.len(),
            });
        }
        let basis = BasisDigest::of(fields);
        let key = basis_key(class);
        if let Some((&other, _)) = self.classes.iter().find(|(&c, e)| {
            c != class
                && basis_key(c) == key
                && e.schema.schema_rev == schema.schema_rev
                && e.basis != basis
        }) {
            return Err(Refusal::BasisConflict {
                class,
                other,
                schema_rev: schema.schema_rev,
            });
        }
        let bindings = methods
            .iter()
            .map(|m| binding_digest(class, basis, m, &self.algebra))
            .collect();
        let entry = ClassEntry {
            schema,
            methods,
            derived_from,
            basis,
            bindings,
        };
        match self.classes.get(&class) {
            Some(bound) if *bound == entry => Ok(()),
            Some(_) => Err(Refusal::BehaviourImmutable(class)),
            None => {
                self.classes.insert(class, entry);
                Ok(())
            }
        }
    }

    /// Bind a polyfill lens: one classid whose fields are the polyfill's
    /// words, `arity[p]` being the operand count of the word at position `p`.
    /// Idempotent for an identical binding; any other is refused (D5).
    pub fn declare_algebra(
        &mut self,
        lens: u32,
        schema_rev: SchemaRev,
        extent: Extent,
        arity: Vec<u8>,
    ) -> Result<(), Refusal> {
        let schema = ClassSchema {
            schema_rev,
            field_count: arity.len(),
            extent,
        };
        validate(lens, &schema, &[])?;
        let bound = AlgebraLens { schema, arity };
        match self.algebra.get(&lens) {
            Some(b) if *b == bound => Ok(()),
            Some(_) => Err(Refusal::AlgebraImmutable(lens)),
            None => {
                self.algebra.insert(lens, bound);
                Ok(())
            }
        }
    }

    /// The operand count of `word`, if its lens is bound and the position is
    /// inside it.
    pub fn arity(&self, word: AlgebraRef) -> Option<u8> {
        self.algebra
            .get(&word.lens)?
            .arity
            .get(usize::from(word.word))
            .copied()
    }

    /// The polyfill lens read through its [`ClassView`], exactly as a class
    /// is: [`Resolved::field_view`] gives each word's position and label. It
    /// has no methods; its words are its fields.
    pub fn resolve_algebra<'s, 'v, V: ClassView + ?Sized>(
        &'s self,
        view: &'v V,
        lens: u32,
        schema_rev: SchemaRev,
    ) -> Result<Resolved<'s, 'v>, Refusal> {
        let bound = self.algebra.get(&lens).ok_or(Refusal::UnknownClass(lens))?;
        // A polyfill lens is bound by its arities, not against a basis, so it
        // is checked by revision and count only: a reorder of two words with
        // the same arity is NOT detected here, and a consumer that selects
        // behaviour by a word's label (R2IL's opcode) is not protected by the
        // class witness. Pinned as a finding; open under L5c/L5d.
        check_basis(view, lens, &bound.schema, schema_rev, None).map(|fields| Resolved {
            class: lens,
            schema: &bound.schema,
            fields,
            methods: &[],
            derived_from: None,
        })
    }

    /// The words of `lens` that `class`'s methods use, as a mask over the
    /// lens.
    pub fn words_used(&self, class: u32, lens: u32) -> Result<WideFieldMask, Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        let words: Vec<u8> = entry
            .methods
            .iter()
            .flat_map(|m| &m.effects)
            .filter(|e| e.algebra.lens == lens)
            .map(|e| e.algebra.word)
            .collect();
        Ok(WideFieldMask::from_positions(&words))
    }

    /// Every `(classid, method)` whose DO uses `word`: which classids switch
    /// over it.
    pub fn users_of(&self, word: AlgebraRef) -> Vec<(u32, MethodId)> {
        let mut out = Vec::new();
        for (&class, entry) in &self.classes {
            for m in &entry.methods {
                if m.effects.iter().any(|e| e.algebra == word) {
                    out.push((class, m.id));
                }
            }
        }
        out
    }

    /// Number of bound classes.
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// The current end of the route log.
    pub fn current_version(&self) -> RouteVersion {
        self.routes.current_version()
    }

    /// Route `position` to the bound `class`; returns the new version. A
    /// position past the class's identity reservation is refused.
    pub fn route(&mut self, position: u16, class: u32) -> Result<RouteVersion, Refusal> {
        let identity = self.route_identity(position, class)?;
        Ok(self.routes.route(position, class, identity)?)
    }

    /// Whether [`BindStore::route`] would accept routing `position` to
    /// `class`, without routing it: the same two refusals
    /// ([`Refusal::UnknownClass`], [`Refusal::OutsideReservation`]), no route
    /// event, no new [`RouteVersion`]. `route` runs this exact check before
    /// it writes, so the two cannot disagree.
    ///
    /// A route intent that passes stays valid: classes are only ever added
    /// (a bound class is never removed or changed, D5) and the answer does
    /// not depend on the route log. A prepared land (G10/G11) can therefore
    /// check its route intents up front and apply them later without an
    /// error path.
    pub fn check_route(&self, position: u16, class: u32) -> Result<(), Refusal> {
        self.route_identity(position, class).map(|_| ())
    }

    /// The class's identity reservation, after the route check.
    fn route_identity(&self, position: u16, class: u32) -> Result<Axis, Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        let identity = entry.schema.extent.identity;
        self.routes.check(position, class, identity)?;
        Ok(identity)
    }

    /// What `class` has claimed of its reservation at `version`: the identity
    /// tiles that hold a position routed to it then. A reservation alone
    /// claims nothing.
    pub fn claimed(&self, class: u32, version: RouteVersion) -> Result<Claim, Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        Ok(self.routes.claimed(class, entry.schema.extent, version)?)
    }

    /// Remove `position`'s route; returns the new version. The classid it
    /// routed to keeps its behaviour.
    pub fn retract(&mut self, position: u16) -> RouteVersion {
        self.routes.retract(position)
    }

    /// The classid `position` routed to at `version`, `None` if it was
    /// unrouted then.
    pub fn routed_at(&self, version: RouteVersion, position: u16) -> Result<Option<u32>, Refusal> {
        Ok(self.routes.routed_at(version, position)?)
    }

    /// The one lookup: `(classid, schema revision) → { fields, methods }`.
    pub fn resolve<'s, 'v, V: ClassView + ?Sized>(
        &'s self,
        view: &'v V,
        class: u32,
        schema_rev: SchemaRev,
    ) -> Result<Resolved<'s, 'v>, Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        let fields = check_basis(view, class, &entry.schema, schema_rev, Some(entry.basis))?;
        Ok(Resolved {
            class,
            schema: &entry.schema,
            fields,
            methods: &entry.methods,
            derived_from: entry.derived_from,
        })
    }

    /// [`BindStore::resolve`] without the predicate witness: revision and
    /// field count only, returned as the arity. For [`BindStore::bind_lanes`]
    /// and [`LaneBinding::check`]: the basis was witnessed when the class was
    /// registered, so neither reads a field's name or IRI (EXO-469). Not a
    /// way to resolve a class's meaning.
    pub(crate) fn resolve_counted<V: ClassView + ?Sized>(
        &self,
        view: &V,
        class: u32,
        schema_rev: SchemaRev,
    ) -> Result<(usize, BasisDigest), Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        let fields = check_basis(view, class, &entry.schema, schema_rev, None)?;
        Ok((fields.len(), entry.basis))
    }

    /// The basis witness `class` is bound with, if it is bound.
    pub(crate) fn bound_basis(&self, class: u32) -> Option<BasisDigest> {
        self.classes.get(&class).map(|e| e.basis)
    }

    /// The schema revision `class` is registered at, if it is registered.
    pub(crate) fn bound_rev(&self, class: u32) -> Option<SchemaRev> {
        self.classes.get(&class).map(|e| e.schema.schema_rev)
    }

    /// The lookup by DR position: the classid routed there at `version`, then
    /// [`BindStore::resolve`].
    pub fn resolve_at<'s, 'v, V: ClassView + ?Sized>(
        &'s self,
        view: &'v V,
        version: RouteVersion,
        position: u16,
        schema_rev: SchemaRev,
    ) -> Result<Resolved<'s, 'v>, Refusal> {
        let class = self
            .routed_at(version, position)?
            .ok_or(Refusal::Unrouted { position, version })?;
        self.resolve(view, class, schema_rev)
    }

    /// Issue the reference to method `method` of `class`: its signature
    /// revision, its guard witness, and a [`Stamp`] naming this store and the
    /// binding digest it holds for the method. The only way to obtain a
    /// stamped reference.
    pub fn method_ref(&self, class: u32, method: MethodId) -> Result<MethodRef, Refusal> {
        let entry = self
            .classes
            .get(&class)
            .ok_or(Refusal::UnknownClass(class))?;
        let i = entry
            .methods
            .iter()
            .position(|m| m.id == method)
            .ok_or(Refusal::UnknownMethod { class, method })?;
        let binding = &entry.methods[i];
        Ok(MethodRef {
            class,
            method,
            sig_rev: binding.sig_rev,
            guard: binding.when.as_ref().map(Guard::witness),
            stamp: Stamp {
                issuer: Arc::downgrade(&self.identity),
                binding: entry.bindings[i],
            },
        })
    }

    /// Whether this store issued `r`: [`Refusal::ForeignStore`] otherwise.
    /// Only the issuer is compared; [`BindStore::admit`] checks the rest.
    pub fn check_issuer(&self, r: &MethodRef) -> Result<(), Refusal> {
        if Weak::as_ptr(&r.stamp.issuer) == Arc::as_ptr(&self.identity) {
            Ok(())
        } else {
            Err(Refusal::ForeignStore { class: r.class })
        }
    }

    /// [`BindStore::admit`] for a POSITION: the reference's class must be the
    /// one `route.position` routed to at `route.version` and routes to now.
    /// `admit` alone checks a reference against the store, so it accepts a
    /// method of any registered class; this is the admission a caller holding
    /// a routed address uses.
    pub fn admit_routed(&self, route: RouteAt, r: &MethodRef) -> Result<&MethodBinding, Refusal> {
        let captured = self.routed_at(route.version, route.position)?;
        let now = self.routed_at(self.current_version(), route.position)?;
        if captured != Some(r.class) || now != Some(r.class) {
            return Err(Refusal::NotRoutedClass {
                position: route.position,
                captured,
                now,
                class: r.class,
            });
        }
        self.admit(r)
    }

    /// Check a router's method reference against the binding and return the
    /// binding (D-DRDT §5): the method must exist, at the referenced signature
    /// revision, with exactly the guard the reference witnesses, and the
    /// reference must have been issued by this store for this binding.
    ///
    /// The order is fixed: the identity, revision and guard checks first,
    /// then the stamp's binding digest against the STORED one
    /// ([`Refusal::BindingMismatch`]), then the stamp's issuer
    /// ([`Refusal::ForeignStore`]). A store never rebinds a method (D5), so a
    /// digest mismatch can only come from a reference issued elsewhere; with
    /// the issuer checked first it would never be reported.
    pub fn admit(&self, r: &MethodRef) -> Result<&MethodBinding, Refusal> {
        let entry = self
            .classes
            .get(&r.class)
            .ok_or(Refusal::UnknownClass(r.class))?;
        let (class, method) = (r.class, r.method);
        let i = entry
            .methods
            .iter()
            .position(|m| m.id == method)
            .ok_or(Refusal::UnknownMethod { class, method })?;
        let binding = &entry.methods[i];
        if binding.sig_rev != r.sig_rev {
            return Err(Refusal::SignatureRevisionMismatch {
                class,
                method,
                bound: binding.sig_rev,
                asked: r.sig_rev,
            });
        }
        match (&binding.when, &r.guard) {
            (None, None) => {}
            (Some(_), None) => return Err(Refusal::GuardDropped { class, method }),
            (None, Some(_)) => return Err(Refusal::GuardAdded { class, method }),
            (Some(g), Some(w)) if g.witness() == *w => {}
            (Some(_), Some(_)) => return Err(Refusal::GuardMismatch { class, method }),
        }
        if entry.bindings[i] != r.stamp.binding {
            return Err(Refusal::BindingMismatch { class, method });
        }
        self.check_issuer(r)?;
        Ok(binding)
    }
}

/// The class's fields from the [`ClassView`], refused when the schema revision
/// or the field basis is not the bound one. The revision is checked first, so
/// the view is only ever asked about the bound revision. With a `witness`, the
/// ordered `predicate_iri`s must also be the bound ones (Decision J); without
/// one, revision and count only.
fn check_basis<'v, V: ClassView + ?Sized>(
    view: &'v V,
    class: u32,
    schema: &ClassSchema,
    schema_rev: SchemaRev,
    witness: Option<BasisDigest>,
) -> Result<&'v [FieldRef], Refusal> {
    if schema.schema_rev != schema_rev {
        return Err(Refusal::SchemaRevisionMismatch {
            class,
            bound: schema.schema_rev,
            asked: schema_rev,
        });
    }
    let (fields, source) = basis_at(view, class, schema_rev)?;
    let fields = check_count(class, schema, fields)?;
    if let Some(bound) = witness {
        if BasisDigest::of(fields) != bound {
            return Err(Refusal::PredicateBasisChanged {
                class,
                schema_rev,
                source,
            });
        }
    }
    Ok(fields)
}

/// Which basis of the [`ClassView`] `class` is read through: a behaviour lens
/// by its full classid, any other class by its concept half. Two classids with
/// the same key share one basis per revision.
fn basis_key(class: u32) -> (bool, u32) {
    if is_behaviour_lens(class) {
        (true, class)
    } else {
        (false, u32::from(view_class(class)))
    }
}

/// The basis `class` is read through at `schema_rev` (D-DT64-7 Decision J,
/// item 5): the source's historical answer for that revision when it holds
/// one, else its current basis (which only [`check_basis`]'s witness, at
/// resolution, can prove; at registration it is the caller's claim).
///
/// A behaviour lens (right half `0xF###`) is looked up by its FULL classid in
/// both cases (O9), so two lenses sharing a left half never share a basis or
/// a history. Every other class is looked up by its concept half
/// ([`view_class`]).
fn basis_at<V: ClassView + ?Sized>(
    view: &V,
    class: u32,
    schema_rev: SchemaRev,
) -> Result<(&[FieldRef], BasisSource), Refusal> {
    if is_behaviour_lens(class) {
        if let Some(fields) = view.lens_fields_at(class, schema_rev.0) {
            return Ok((fields, BasisSource::Historical));
        }
        let fields = view
            .lens_fields(class)
            .ok_or(Refusal::UnknownLensBasis(class))?;
        return Ok((fields, BasisSource::Current));
    }
    let concept = view_class(class);
    Ok(match view.fields_at(concept, schema_rev.0) {
        Some(fields) => (fields, BasisSource::Historical),
        None => (view.fields(concept), BasisSource::Current),
    })
}

/// The basis [`BindStore::register`] reads `class` through at `schema_rev`:
/// the same lookup, exposed so a lane source can build its position table
/// from the basis the store digested (EXO-469). A behaviour lens is read by
/// its full classid, any other class by its concept half. `None` for a lens
/// the view holds no basis for, which `register` refuses as
/// [`Refusal::UnknownLensBasis`].
pub fn registered_basis<V: ClassView + ?Sized>(
    view: &V,
    class: u32,
    schema_rev: SchemaRev,
) -> Option<&[FieldRef]> {
    basis_at(view, class, schema_rev)
        .ok()
        .map(|(fields, _)| fields)
}

/// The field-count check of [`check_basis`], over a basis already looked up
/// at the bound revision.
fn check_count<'v>(
    class: u32,
    schema: &ClassSchema,
    fields: &'v [FieldRef],
) -> Result<&'v [FieldRef], Refusal> {
    if fields.len() != schema.field_count {
        return Err(Refusal::FieldBasisChanged {
            class,
            bound: schema.field_count,
            view: fields.len(),
        });
    }
    Ok(fields)
}

/// Registration checks: the basis fits a [`WideFieldMask`] and the chosen
/// extent, the methods fit the extent's predicate axis, MethodIds are unique
/// in the class, and every field position a binding names is inside the
/// declared basis, including the lanes its guard's residuals name.
fn validate(class: u32, schema: &ClassSchema, methods: &[MethodBinding]) -> Result<(), Refusal> {
    if schema.field_count > MAX_FIELDS {
        return Err(Refusal::BasisTooWide {
            class,
            field_count: schema.field_count,
        });
    }
    let extent = schema.extent;
    for (axis, reserved, max) in [
        ("identity", extent.identity.reserved(), MAX_RESERVED),
        ("property", extent.property.reserved(), MAX_FIELDS),
        ("predicate", extent.predicate.reserved(), MAX_RESERVED),
    ] {
        if reserved > max {
            return Err(Refusal::ReservationTooWide {
                class,
                axis,
                reserved,
            });
        }
    }
    if schema.field_count > extent.property.reserved() {
        return Err(Refusal::FieldsExceedExtent {
            class,
            field_count: schema.field_count,
            reserved: extent.property.reserved(),
        });
    }
    if methods.len() > extent.predicate.reserved() {
        return Err(Refusal::MethodsExceedExtent {
            class,
            methods: methods.len(),
            reserved: extent.predicate.reserved(),
        });
    }
    for (i, m) in methods.iter().enumerate() {
        if methods[..i].iter().any(|p| p.id == m.id) {
            return Err(Refusal::DuplicateMethodId {
                class,
                method: m.id,
            });
        }
    }
    let inside = |p: u8| usize::from(p) < schema.field_count;
    for m in methods {
        let positions = mask_positions(&m.on)
            .chain(mask_positions(&m.reads))
            .chain(m.effects.iter().map(|e| e.target))
            .chain(m.effects.iter().flat_map(|e| {
                e.args.iter().filter_map(|a| match a {
                    Arg::Field(p) | Arg::Present(p) => Some(*p),
                    Arg::Const(_) => None,
                })
            }));
        for position in positions {
            if !inside(position) {
                return Err(Refusal::FieldOutOfBasis {
                    class,
                    method: m.id,
                    position,
                });
            }
        }
        if let Some(lane) = m
            .when
            .as_ref()
            .and_then(|g| guard_lane_outside(&g.expr, schema.field_count))
        {
            return Err(Refusal::GuardLaneOutOfBasis {
                class,
                method: m.id,
                lane,
            });
        }
        // Dataflow: a step reads only what the method declares it reads or
        // what an earlier step of the same method wrote. Otherwise the order
        // of the recipe is not what it says.
        let mut available = m.reads.clone();
        for (effect, e) in m.effects.iter().enumerate() {
            for a in &e.args {
                // A presence plane belongs to a stored lane, so only a
                // declared read has one; a field an earlier step wrote does
                // not.
                let (position, declared) = match *a {
                    Arg::Field(p) => (p, available.has(p)),
                    Arg::Present(p) => (p, m.reads.has(p)),
                    Arg::Const(_) => continue,
                };
                if !declared {
                    return Err(Refusal::UndeclaredRead {
                        class,
                        method: m.id,
                        effect,
                        position,
                    });
                }
            }
            available = available.with(e.target);
        }
    }
    Ok(())
}

/// The first residual lane of `e` that is not a field position below
/// `field_count`, in the expression's own order. `Sym` leaves name no lane.
fn guard_lane_outside(e: &SetExpr, field_count: usize) -> Option<u16> {
    match e {
        SetExpr::Res(Res::I32 { lane, .. }) | SetExpr::Res(Res::U32 { lane, .. }) => {
            (usize::from(*lane) >= field_count).then_some(*lane)
        }
        SetExpr::And(cs) | SetExpr::Or(cs) => {
            cs.iter().find_map(|c| guard_lane_outside(c, field_count))
        }
        SetExpr::Not(c) => guard_lane_outside(c, field_count),
        SetExpr::All | SetExpr::Empty | SetExpr::Sym(_) => None,
    }
}

/// The set positions of a mask, ascending.
fn mask_positions(mask: &WideFieldMask) -> impl Iterator<Item = u8> + '_ {
    (0..=u8::MAX).filter(move |&p| mask.has(p))
}
