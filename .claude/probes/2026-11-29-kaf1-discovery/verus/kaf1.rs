// KAF-1 in Verus: the base-cancellation law and the representation condition
// it needs. A model of `RowDelta`, not the crate code: a delta is a set of
// present slots and one 16-byte word (u128) per slot; an absent slot is 0.
use vstd::prelude::*;

verus! {

pub spec const SLOTS: int = 32;

// 1. One slot: XOR cancels a shared base.
pub proof fn xor_cancels(b: u128, x: u128, y: u128)
    ensures (b ^ x == b ^ y) <==> (x == y),
{
    assert((b ^ x == b ^ y) ==> (x == y)) by (bit_vector);
    assert((x == y) ==> (b ^ x == b ^ y)) by (bit_vector);
}

pub struct Delta {
    pub slots: Set<int>,
    pub words: Map<int, u128>,
}

// The XOR value a delta contributes at slot s.
pub open spec fn value(d: Delta, s: int) -> u128 {
    if d.slots.contains(s) && d.words.contains_key(s) { d.words[s] } else { 0 }
}

// What a head reads at slot s: base XOR delta.
pub open spec fn read(base: Map<int, u128>, d: Delta, s: int) -> u128 {
    base[s] ^ value(d, s)
}

pub open spec fn well_formed(d: Delta) -> bool {
    &&& forall|s: int| d.slots.contains(s) ==> 0 <= s < SLOTS && d.words.contains_key(s)
}

// `RowDelta::between` keeps only nonzero words.
pub open spec fn canonical(d: Delta) -> bool {
    &&& well_formed(d)
    &&& forall|s: int| d.slots.contains(s) ==> d.words[s] != 0u128
}

// 2. A row: two heads read alike at every slot iff their values agree.
pub proof fn reads_alike_iff_values_agree(base: Map<int, u128>, a: Delta, b: Delta)
    ensures
        (forall|s: int| 0 <= s < SLOTS ==> read(base, a, s) == read(base, b, s))
            <==> (forall|s: int| 0 <= s < SLOTS ==> value(a, s) == value(b, s)),
{
    assert forall|s: int| 0 <= s < SLOTS implies
        (read(base, a, s) == read(base, b, s)) == (value(a, s) == value(b, s)) by {
        xor_cancels(base[s], value(a, s), value(b, s));
    }
}

// 3. Representation: for canonical deltas, equal values mean equal fields,
// so comparing the stored fields is comparing the reads.
pub proof fn canonical_values_determine_fields(a: Delta, b: Delta)
    requires
        canonical(a),
        canonical(b),
        forall|s: int| 0 <= s < SLOTS ==> value(a, s) == value(b, s),
    ensures
        a.slots == b.slots,
        forall|s: int| a.slots.contains(s) ==> a.words[s] == b.words[s],
{
    assert forall|s: int| a.slots.contains(s) implies b.slots.contains(s) by {
        assert(value(a, s) != 0u128);
    }
    assert forall|s: int| b.slots.contains(s) implies a.slots.contains(s) by {
        assert(value(b, s) != 0u128);
    }
    assert(a.slots =~= b.slots);
    assert forall|s: int| a.slots.contains(s) implies a.words[s] == b.words[s] by {
        assert(value(a, s) == value(b, s));
    }
}

// 3b. Without canonicality the fields do not follow from the values: a delta
// holding slot 5 with a zero word reads exactly like one without slot 5.
pub proof fn non_canonical_counterexample() {
    let w = Map::<int, u128>::empty().insert(4, 0x5a).insert(5, 0);
    let a = Delta { slots: Set::<int>::empty().insert(4), words: w };
    let b = Delta { slots: Set::<int>::empty().insert(4).insert(5), words: w };
    assert(well_formed(a) && well_formed(b));
    assert forall|s: int| 0 <= s < SLOTS implies value(a, s) == value(b, s) by {}
    assert(b.slots.contains(5) && !a.slots.contains(5));
    assert(a.slots != b.slots);
    assert(b.words[5] == 0u128);
    assert(!canonical(b));
}

fn main() {}

} // verus!
