# KAF-1: base cancellation in `diff`

A known-answer fixture for structural learning. These files are not compiled.
They record a real optimization made by hand, so that a discovery pipeline
can be checked against a known answer instead of against its own judgement.

| file | what it is |
|---|---|
| `before.rs` | `ThoughtTables::diff` as #2235 shipped it (`a78c392fa`): rebuild both heads' rows and compare them |
| `after.rs` | the same `diff` in #2237: compare the slot-restricted deltas in place |

## The law

Both heads read `base XOR delta_h` over one shared base `B`:

    (B ⊕ D_a) = (B ⊕ D_b)   ⟺   D_a = D_b

XOR is a group and `B` cancels. `diff` only needs the deltas.

## Representation conditions the law needs

The law is about the XOR *values*. The code compares the stored
*representation* (`RowDelta { slots, words }`), so two conditions on that
representation make value equality and field equality coincide:

1. **Canonical delta.** A stored delta never keeps an all-zero slot word.
   Every stored delta is built by `RowDelta::between`, which keeps only nonzero
   words, and `restrict` only drops words.
2. **Restriction.** A head reads only the slots it owns (`Self::allowed`), so
   both sides are compared after restricting to their own slots.

Without condition 1 the transformation is wrong: two deltas with the same XOR
value but a zero word kept in one of them would compare unequal.

## What a discovery pipeline must find

- **The transformation:** replace `read(a) != read(b)` by
  `restricted(D_a) != restricted(D_b)`.
- **The two conditions above**, as the preconditions that make it valid. A
  pipeline that proposes the transformation without condition 1 has found a
  wrong rule that happens to pass on this codebase.
- **The cost claim**, which is measured, not derived: in release over 8,192
  touched rows, 270–340 ns per row before and 54–56 ns after.

## Executable oracle

`src/spaces/reads.rs`, test `delta_comparison_equals_row_comparison`, keeps
`before` as `diff_by_rows` and checks it against `after` for every pair of
heads over 2,048 rows. Three disables are seen red: compare masks only, ignore
the restriction, read the wrong word. The fixture has rows where two thoughts
differ only in the second word; before that was added, the wrong-word disable
passed.
