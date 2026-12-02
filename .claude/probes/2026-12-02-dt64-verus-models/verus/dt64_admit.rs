// A Verus model of `BindStore::method_ref` and `BindStore::admit`
// (crates/lance-graph-dt64/src/lib.rs), and the claims `.mermaid/05-methods.md`
// makes about them. A model, not the crate code: the store is a map from class
// to entry, a guard is opaque and only its witness is compared, and a stamp's
// issuer is a number standing for the store's identity pointer.
//
// Each check appears in the same order as in the source. Each lemma restates
// one claim from the diagram or the doc comment. The `can_*` lemmas build a
// concrete store on which a lemma's precondition holds, so no lemma is true
// only because its precondition is unsatisfiable.
use vstd::prelude::*;

verus! {

pub struct Guard {
    pub g: int,
}

// `Guard::witness`. Only equality of witnesses is ever used.
pub uninterp spec fn witness(g: Guard) -> int;

pub struct Binding {
    pub id: u32,
    pub sig_rev: u32,
    pub when: Option<Guard>,
}

// One class: its method bindings and, at the same index, the digest stored for each.
pub struct Entry {
    pub methods: Seq<Binding>,
    pub bindings: Seq<u64>,
}

pub struct Store {
    pub classes: Map<u32, Entry>,
    pub identity: int,
}

pub struct MethodRef {
    pub class: u32,
    pub method: u32,
    pub sig_rev: u32,
    pub guard: Option<int>,
    pub issuer: int,
    pub binding: u64,
}

pub enum Refusal {
    UnknownClass,
    UnknownMethod,
    SignatureRevisionMismatch,
    GuardDropped,
    GuardAdded,
    GuardMismatch,
    BindingMismatch,
    ForeignStore,
}

// `Panics`: the source indexes `entry.bindings[i]`, which panics when the class holds
// fewer digests than methods. A spec-level `Seq` index past the end does not panic; it
// yields an arbitrary value, the same one on every read. Without this arm the model
// would hide the panic.
pub enum Admit {
    Admitted(int),
    Refused(Refusal),
    Panics,
}

pub enum Issue {
    Issued(MethodRef),
    Refused(Refusal),
    Panics,
}

// Every class holds one digest per method binding. The source keeps the two
// vectors side by side; `entry.bindings[i]` would panic otherwise.
pub open spec fn well_formed(st: Store) -> bool {
    forall|c: u32| #[trigger] st.classes.contains_key(c)
        ==> st.classes[c].methods.len() == st.classes[c].bindings.len()
}

// `methods.iter().position(|m| m.id == method)`: the first index, or -1.
pub open spec fn pos(s: Seq<Binding>, id: u32) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        -1
    } else if s[0].id == id {
        0
    } else {
        let p = pos(s.drop_first(), id);
        if p < 0 { -1 } else { p + 1 }
    }
}

pub open spec fn witness_of(when: Option<Guard>) -> Option<int> {
    match when {
        Some(g) => Some(witness(g)),
        None => None,
    }
}

// The `match (&binding.when, &r.guard)` in `admit`.
pub open spec fn guard_refusal(when: Option<Guard>, asked: Option<int>) -> Option<Refusal> {
    match when {
        None => match asked {
            None => None,
            Some(_) => Some(Refusal::GuardAdded),
        },
        Some(g) => match asked {
            None => Some(Refusal::GuardDropped),
            Some(w) => if witness(g) == w { None } else { Some(Refusal::GuardMismatch) },
        },
    }
}

// `BindStore::method_ref`.
pub open spec fn method_ref(st: Store, class: u32, method: u32) -> Issue {
    if !st.classes.contains_key(class) {
        Issue::Refused(Refusal::UnknownClass)
    } else {
        let e = st.classes[class];
        let i = pos(e.methods, method);
        if i < 0 {
            Issue::Refused(Refusal::UnknownMethod)
        } else if i >= e.bindings.len() {
            Issue::Panics
        } else {
            let b = e.methods[i];
            Issue::Issued(
                MethodRef {
                    class,
                    method,
                    sig_rev: b.sig_rev,
                    guard: witness_of(b.when),
                    issuer: st.identity,
                    binding: e.bindings[i],
                },
            )
        }
    }
}

// `BindStore::admit`, check by check in the source order.
pub open spec fn admit(st: Store, r: MethodRef) -> Admit {
    if !st.classes.contains_key(r.class) {
        Admit::Refused(Refusal::UnknownClass)
    } else {
        let e = st.classes[r.class];
        let i = pos(e.methods, r.method);
        if i < 0 {
            Admit::Refused(Refusal::UnknownMethod)
        } else {
            let b = e.methods[i];
            if b.sig_rev != r.sig_rev {
                Admit::Refused(Refusal::SignatureRevisionMismatch)
            } else if guard_refusal(b.when, r.guard) is Some {
                Admit::Refused(guard_refusal(b.when, r.guard)->0)
            } else if i >= e.bindings.len() {
                Admit::Panics
            } else if e.bindings[i] != r.binding {
                Admit::Refused(Refusal::BindingMismatch)
            } else if r.issuer != st.identity {
                Admit::Refused(Refusal::ForeignStore)
            } else {
                Admit::Admitted(i)
            }
        }
    }
}

// `pos` returns the first matching index, or -1 when there is none.
pub proof fn pos_spec(s: Seq<Binding>, id: u32)
    ensures
        pos(s, id) == -1 || (0 <= pos(s, id) < s.len() && s[pos(s, id)].id == id),
        pos(s, id) == -1 ==> forall|j: int| 0 <= j < s.len() ==> s[j].id != id,
    decreases s.len(),
{
    if s.len() > 0 && s[0].id != id {
        let t = s.drop_first();
        pos_spec(t, id);
        assert forall|j: int| 0 <= j < s.len() && pos(s, id) == -1 implies s[j].id != id by {
            if j > 0 {
                assert(s[j] == t[j - 1]);
            }
        }
        if pos(t, id) >= 0 {
            assert(s[pos(s, id)] == t[pos(t, id)]);
        }
    }
}

// Claim (05-methods.md, ADM node): "checks revision, guard witness, binding
// digest, issuer". An admitted reference passed every one of them.
pub proof fn admitted_passed_every_check(st: Store, r: MethodRef, i: int)
    requires
        admit(st, r) == Admit::Admitted(i),
    ensures
        st.classes.contains_key(r.class),
        0 <= i < st.classes[r.class].methods.len(),
        st.classes[r.class].methods[i].id == r.method,
        st.classes[r.class].methods[i].sig_rev == r.sig_rev,
        witness_of(st.classes[r.class].methods[i].when) == r.guard,
        st.classes[r.class].bindings[i] == r.binding,
        r.issuer == st.identity,
{
    pos_spec(st.classes[r.class].methods, r.method);
}

// Claim (method_ref doc): the reference this store issues for a method is
// admitted by this store. No refusal edge fires for an issued reference. It
// needs no `well_formed`: `method_ref` returning `Issued` already means the
// digest exists, or it would have panicked.
pub proof fn issued_reference_is_admitted(st: Store, class: u32, method: u32, r: MethodRef)
    requires
        method_ref(st, class, method) == Issue::Issued(r),
    ensures
        admit(st, r) == Admit::Admitted(pos(st.classes[class].methods, method)),
{
    pos_spec(st.classes[class].methods, method);
}

// Claim (the store's invariant): in a well-formed store neither function panics.
pub proof fn well_formed_never_panics(st: Store, r: MethodRef, class: u32, method: u32)
    requires
        well_formed(st),
    ensures
        admit(st, r) != Admit::Panics,
        method_ref(st, class, method) != Issue::Panics,
{
    if st.classes.contains_key(r.class) {
        pos_spec(st.classes[r.class].methods, r.method);
    }
    if st.classes.contains_key(class) {
        pos_spec(st.classes[class].methods, method);
    }
}

// Can-fire for the panic arm: a class with a method and no digest panics, so
// `well_formed` is a real precondition, not decoration.
pub proof fn can_panic_without_digests()
    ensures
        ({
            let b = Binding { id: 3, sig_rev: 1, when: None };
            let st = Store {
                classes: Map::empty().insert(7u32, Entry { methods: seq![b], bindings: seq![] }),
                identity: 9,
            };
            &&& !well_formed(st)
            &&& method_ref(st, 7, 3) == Issue::Panics
        }),
{
    let b = Binding { id: 3, sig_rev: 1, when: None };
    let st = Store {
        classes: Map::empty().insert(7u32, Entry { methods: seq![b], bindings: seq![] }),
        identity: 9,
    };
    assert(st.classes.contains_key(7u32));
    assert(pos(st.classes[7u32].methods, 3u32) == 0);
    assert(st.classes[7u32].methods.len() != st.classes[7u32].bindings.len());
}

// Claims (05-methods.md, "ADM -- fails --> Refusal"): each guard refusal fires
// exactly when the method is found at the asked revision and the guard check
// fails in that way.
pub open spec fn reaches_guard_check(st: Store, r: MethodRef) -> bool {
    &&& st.classes.contains_key(r.class)
    &&& pos(st.classes[r.class].methods, r.method) >= 0
    &&& st.classes[r.class].methods[pos(st.classes[r.class].methods, r.method)].sig_rev
        == r.sig_rev
}

pub open spec fn bound_guard(st: Store, r: MethodRef) -> Option<Guard> {
    st.classes[r.class].methods[pos(st.classes[r.class].methods, r.method)].when
}

pub proof fn guard_dropped_exactly(st: Store, r: MethodRef)
    ensures
        admit(st, r) == Admit::Refused(Refusal::GuardDropped) <==> (reaches_guard_check(st, r)
            && bound_guard(st, r) is Some && r.guard is None),
{
}

pub proof fn guard_added_exactly(st: Store, r: MethodRef)
    ensures
        admit(st, r) == Admit::Refused(Refusal::GuardAdded) <==> (reaches_guard_check(st, r)
            && bound_guard(st, r) is None && r.guard is Some),
{
}

pub proof fn guard_mismatch_exactly(st: Store, r: MethodRef)
    ensures
        admit(st, r) == Admit::Refused(Refusal::GuardMismatch) <==> (reaches_guard_check(st, r)
            && bound_guard(st, r) is Some && r.guard is Some && witness(bound_guard(st, r)->0)
            != r.guard->0),
{
}

// Claim (admit doc): the digest is compared before the issuer, so a reference
// from another store whose digest differs reports BindingMismatch, not
// ForeignStore.
pub proof fn foreign_digest_reports_binding_mismatch(st: Store, r: MethodRef)
    requires
        well_formed(st),
        reaches_guard_check(st, r),
        guard_refusal(bound_guard(st, r), r.guard) is None,
        st.classes[r.class].bindings[pos(st.classes[r.class].methods, r.method)] != r.binding,
        r.issuer != st.identity,
    ensures
        admit(st, r) == Admit::Refused(Refusal::BindingMismatch),
{
    pos_spec(st.classes[r.class].methods, r.method);
}

// Can-fire witnesses: one concrete store with one class (7) and one guarded
// method (3). The admitted reference and each guard refusal occur on it.
pub open spec fn one_class() -> Store {
    let b = Binding { id: 3, sig_rev: 1, when: Some(Guard { g: 0 }) };
    Store {
        classes: Map::empty().insert(7u32, Entry { methods: seq![b], bindings: seq![42u64] }),
        identity: 9,
    }
}

pub proof fn can_admit()
    ensures
        method_ref(one_class(), 7, 3) is Issued,
        admit(one_class(), method_ref(one_class(), 7, 3)->Issued_0) == Admit::Admitted(0),
{
    let st = one_class();
    assert(st.classes.contains_key(7u32));
    assert(pos(st.classes[7u32].methods, 3u32) == 0);
}

pub proof fn can_refuse_each_guard()
    ensures
        ({
            let st = one_class();
            let r = method_ref(st, 7, 3)->Issued_0;
            &&& admit(st, MethodRef { guard: None, ..r }) == Admit::Refused(Refusal::GuardDropped)
            &&& admit(st, MethodRef { guard: Some(witness(Guard { g: 0 }) + 1), ..r })
                == Admit::Refused(Refusal::GuardMismatch)
            &&& admit(st, MethodRef { issuer: 8, binding: 41, ..r }) == Admit::Refused(
                Refusal::BindingMismatch,
            )
            &&& admit(st, MethodRef { issuer: 8, ..r }) == Admit::Refused(Refusal::ForeignStore)
        }),
{
    let st = one_class();
    assert(st.classes.contains_key(7u32));
    assert(pos(st.classes[7u32].methods, 3u32) == 0);
}

pub proof fn can_refuse_added_guard()
    ensures
        ({
            let b = Binding { id: 3, sig_rev: 1, when: None };
            let st = Store {
                classes: Map::empty().insert(7u32, Entry { methods: seq![b], bindings: seq![42u64] }),
                identity: 9,
            };
            let r = MethodRef { class: 7, method: 3, sig_rev: 1, guard: Some(5), issuer: 9, binding: 42 };
            admit(st, r) == Admit::Refused(Refusal::GuardAdded)
        }),
{
    let b = Binding { id: 3, sig_rev: 1, when: None };
    let st = Store {
        classes: Map::empty().insert(7u32, Entry { methods: seq![b], bindings: seq![42u64] }),
        identity: 9,
    };
    assert(st.classes.contains_key(7u32));
    assert(pos(st.classes[7u32].methods, 3u32) == 0);
}

fn main() {
}

} // verus!
