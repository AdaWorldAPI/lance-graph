# xlog-coverage-probe

A lab probe that answers one question about XLOG's fork on the lance-graph
cube: for each compiled rule, how much evidence is there that the cube's
answer is right?

XLOG's census (`xlog-cube/examples/coverage.rs`) counts the rules the cube
admits, with every base relation empty, so "admitted" says nothing about
correctness. This probe runs the same compiled plan on the cube with
non-empty base relations and compares the cube's output with an oracle that
works from the parsed AST, never from the compiled plan the cube runs.

## The oracles

- `naive` (`src/naive.rs`): this crate's own bottom-up Datalog evaluator. Set
  semantics; positive atoms, negated atoms (stratified only), comparisons,
  floats, `is` expressions, and `count`, `sum`, `min` and `max` in a head;
  each component iterated to its least fixpoint. Anything else is refused by
  name. It decides the rung.
- `xlog-ref`: XLOG's reference evaluator
  (`xlog_logic::hypergraph::evaluate_scc_fixpoint`), run on the same seeds as
  a cross-check column. It decides the rung only when the naive oracle has no
  answer (in the committed census, never).

## Datafrog cross-check (D-XLOG-KNOWLEDGE-G1)

A third evaluator, `src/datafrog_arm.rs`, runs the same parsed rules over the
same seed rows through the Datafrog engine (AdaWorldAPI fork): a semi-naive
fixpoint over `Variable`s, each body join lowered to keyed `from_join` /
`from_antijoin` statements. It shares no code with the naive oracle or with
XLOG's reference evaluator.

It covers a subset: positive and negated atoms over named variables and `_`
(an anonymous variable in a negated atom anti-joins the relation projected
onto the named columns), integer constants in positive atoms (a semijoin
against a one-row relation), comparisons between bound variables and integer
constants (a filtered join against a one-row relation), head terms that are
variables bound by a positive atom or integer constants, negation only of
predicates outside the component, every value and constant fitting `u32`. A
rule with no positive atom starts from one empty row, so only a ground body
makes it hold. Constants in negated atoms, aggregates, `is` expressions,
floats, repeated variables inside one atom and the rest are
`datafrog: not applicable: <why>`.

The census gains two columns, `datafrog` (`agree`, `disagree`,
`not-applicable`, empty when the rule never reached the oracle stage) and
`datafrog_reason`. It never decides a rung: rungs are the same as without it.

## Reference column: naive oracle vs Datafrog without the cube

The `datafrog` column only exists for rules the cube ran, so it cannot speak
for a refused rule. A second comparison runs the naive oracle and Datafrog
over the same seeds for EVERY compiled rule, with no cube involved, and
records whether the two independent evaluators agree on what the rule should
produce. Three columns: `reference` (`agree`, `disagree`, `unavailable`),
`reference_nonempty` (seeds on which the naive answer was non-empty; an
agreement with 0 is two empty answers) and `reference_reason`. A seed on
which the naive oracle hits its bound is skipped. It never decides a rung.

## Positive witnesses (D-XLOG-KNOWLEDGE-G1c)

`witness(src, rows)` runs the naive oracle and Datafrog over base rows the
caller supplies, with no seeds and no cube. `tests/witness.rs` uses it for the
programs whose refused rules agree only over empty answers in the census (their
bases are unary or ternary, so the seeds never fill them). Every head gets a
hand-derived non-empty expected set, and both evaluators must equal it exactly.
The census itself is unchanged.

## The seeds

Six random seeds (1..=12 rows per base relation over values 0..16 plus the
program's own integer constants) and two dense seeds: `DENSE_SEED`, where
every base relation is the complete graph over 0..6, self-loops included, and
`DENSE_SMALL_SEED`, the complete graph over 0..4. Random sparse rows almost
never close a triangle, cycle or clique; the dense seeds always do. A wide
rule can exceed the naive oracle's bound on the large dense seed (a 7-clique
over 6 values is 6^7 rows). That seed is then skipped for that head; it is
not judged. The small dense seed still gives such a rule a non-empty answer,
and it is the only seed that does for `clique7` and `clique8` in the corpus.
Base relations the program states facts for use those facts.

What the oracles read, per rule, not per program:

- A one-column `u32` base relation is seeded like a binary one (its stated
  facts, otherwise `0..6`, `0..4` or 1..=12 random values per seed) and is
  handed to the cube with `put_set`. Since xlog#9 the fork routes rules over
  such sets to cube set expressions (`route` column: `set` or `reach`).
- A base relation the cube cannot hold (neither binary nor one-column `u32`)
  gets no rows in the cube, so the cube refuses every rule that reads it. The
  naive oracle reads its stated integer facts. Rules that do not read it are
  judged as usual.
- A component that fails, or reads an unavailable predicate, makes only the
  components that depend on it unavailable.
- A query `?- p(X, Y).` is judged through the rule the compiler generates for
  it: `__xlog_query_i(<the query atom's distinct variables, in order>) :-
  <the query atom>`, with head `(1)` when there is no variable.
- Facts stated for a derived predicate seed it in the naive oracle and are
  handed to the cube with `put_relation` (two columns) or `put_set` (one
  column), as any host would.

## The ladder

Lowest to highest (`Rung`):

- `observed`: the literal did not compile (program level).
- `compiled`: compiled, but `execute_plan` returned `Err` for the whole plan.
- `refused`: the cube refused the rule's SCC over empty bases (admission).
- `refused-on-data`: admission over empty bases reported it as ran; over
  non-empty bases the cube refuses it. In a recursive SCC an empty seed delta
  ends the loop before any recursive body is lowered.
- `lowered-unverified`: the cube ran it and no oracle gave a usable answer.
  The reason says why. An agreement over answers empty on every seed is
  reported here (`agreed only on empty answers`), never as agreement.
- `oracle-disagrees`: the oracle's answer differs from the cube's on at least
  one seed.
- `oracle-agrees`: the oracle's answer equals the cube's on every seed, and
  is non-empty on at least one (`nonempty_seeds`).

A rule also carries `host_loop`: its SCC is recursive and the fork did not
route it, so the cube evaluates it with a host loop over owned rows, not on
cube masks. A `reach`-routed SCC is recursive but evaluated inside the cube
(`Cube::reach`), so its `host_loop` is false. "Native
tested" is `oracle-agrees` and not `host_loop`. Production-admitted is 0 by
construction: nothing in production calls `xlog-cube`.

## What it is, and is not

A lab probe and an oracle arm: cold, correctness only, never a timing gate.
There is no timing anywhere in it. It does not make the cube a production
path: nothing in production calls `xlog-cube`.

## Run

```
cargo test --release --manifest-path crates/xlog-coverage-probe/Cargo.toml
cargo run --release --manifest-path crates/xlog-coverage-probe/Cargo.toml --example reconcile -- --out /tmp/x.tsv /path/to/xlog/crates/xlog-integration/tests/*.rs
```

The probe depends on XLOG's fork (`AdaWorldAPI/xlog`, branch `main`) and
patches `lance-graph-xlog`, `lance-graph-dt64` and `lance-graph-contract` to
this checkout, so it tests the cube in this tree.

The TSV has a header row, then one row per rule, plus one row per program with
no rule (empty head; rung `observed` or `compiled`). Columns: file, literal
index, head, rung, host_loop, oracle, xlog_ref, nonempty_seeds, reason,
datafrog, datafrog_reason, reference, reference_nonempty, reference_reason,
route (empty, `set` or `reach`).
The census is committed as `census-8416bb6.tsv` (2026-12-27). It was taken at XLOG
`8416bb6` (xlog#41), which since the previous census runs rules that compute (`Z is X + Y`, #40)
and `sum`, `min`, `max` and `logsumexp` beside `count`, with any number of keys (#41). The naive
evaluator now computes `is` expressions and folds `count`, `sum`, `min` and `max`, from its own
arithmetic. An integer literal beside an `f32` column is a single, as XLOG compiles it.

Against `census-09158b3.tsv` (below, now in git history) 26 rows changed. Twenty-two rules now
agree, non-empty on all 8 seeds, and none was lost: 20 that were refused (the arithmetic of
`real_world_tests.rs` and one program of `e2e_integration_tests.rs`, with the queries that read
it, and `sales_by_cat_region`) and the two `out_degree` counts, which had no second evaluator.
Datafrog has neither arithmetic nor aggregates, so these 22 have one evaluator, not two. The other
four are in `test_ground_term_encoding.rs`, which holds a fact no `u32` id holds: three run now and
stay unverified, one changed its reason. Totals: 243 rules, 221 oracle-agrees, 13 refused, 5
refused-on-data, 4 lowered-unverified, 0 oracle-disagrees.

The previous census, `census-09158b3.tsv` (2026-12-27). It was taken at XLOG
`09158b3` (xlog#39), which since the previous census keeps recursion over several binary relations
on presence planes (#37) and compares typed columns (#38, #39). The probe now hands a base with a
float column to the cube as typed rows (`put_values`): the program's facts, or rows drawn from the
program's literals, their neighbours, both zeros, NaNs of both signs and the infinities. The naive
evaluator reads floats by its own numbering of the IEEE 754 total order; it shares no code with
XLOG's `arithmetic_eval`. Datafrog does not read floats, so these rules have one evaluator, not
two. In a program whose float columns are all `f32`, the probe rounds literals to `f32`, as XLOG
does.

Against `census-e6729c2.tsv` (below, now in git history) 22 rows changed. The 16 rules over floats
in `e2e_integration_tests.rs` were refused and now agree, non-empty on 2 to 8 seeds. The other six
changed only a reason. Totals: 243 rules, 199 oracle-agrees, 36 refused, 5 refused-on-data, 3
lowered-unverified, 0 oracle-disagrees.

The previous census, `census-e6729c2.tsv` (2026-12-26). It was taken at XLOG
`e6729c2` (xlog#32), which since the previous census runs negated atoms inside a body (#29),
counts by up to two keys (#31), and lets a wide head leave out body variables (#32, over
`Cube::materialize_kept_over`). Six rows changed against `census-01ccb42.tsv` (below, now in git
history). Three refused rules now agree with the oracle and with Datafrog, non-empty on all 8
seeds: `keep` and the query reading it in `executor_config_tests.rs`, and `user_perm` in
`real_world_tests.rs`. The two `out_degree` rules of `e2e_integration_tests.rs` now run, but
neither evaluator here knows aggregates, so they are `lowered-unverified`; `xlog-cube`'s own tests
check counts. `sales_by_cat_region` changed only its reason (`aggregate Sum`). Totals: 243 rules,
183 oracle-agrees, 52 refused, 5 refused-on-data, 3 lowered-unverified, 0 oracle-disagrees.

The previous census, `census-01ccb42.tsv` (2026-12-26). It was taken at XLOG
`01ccb42` (xlog#27: a body may join and filter relations of more than two columns). The probe now
hands such a base to the cube with `put_rows`: the program's facts, or random rows per seed.
Against `census-9fa7649.tsv` (below, now in git history) four refused rules now agree with the
oracle and with Datafrog, non-empty on all 8 seeds: `local_order`, and in `test_sort_labels.rs`
`usable`, `support_1` and `__xlog_query_0`. Totals: 243 rules, 180 oracle-agrees, 57 refused, 5
refused-on-data, 1 lowered-unverified, 0 oracle-disagrees.
- The five refused-on-data rules (`test_recursive_setop_profile.rs`) were refused before; they now
  get rows, and `support_2` then needs eleven body variables, past the cube's eight.
- `__xlog_query_0` of `test_ground_term_encoding.rs` reads facts no `u32` id holds. The cube is not
  given them, so its answer is not judged.
- A fact the cube has no id for now leaves its readers unverified at every width. It used to count
  the cube's empty answer as a disagreement; no corpus program had one.

The previous census, `census-9fa7649.tsv` (2026-12-26). It was taken at XLOG
`9fa7649` (xlog#26: a one-column head may have any admitted body, and a zero-column relation is
one truth). A zero-column base is now handed to the cube with `put_truth`, and an unstated one is
true on some seeds and false on others. Against `census-2bcb918.tsv` (below, now in git history)
five refused rules now agree with the oracle, and Datafrog agrees on all five: `has_internet` (2)
and `no_internet`, non-empty on all 8 seeds, and `dry` (2), true on 4 seeds and false on 4.
Totals: 243 rules, 176 oracle-agrees, 67 refused, 0 oracle-disagrees. One rule that stays refused
(`__xlog_constraint_0`) changed only its reason. Run one
process per file: the naive oracle takes minutes on `test_wcoj_clique_dispatch.rs`, and about a
second on every other file.

The previous census, `census-2bcb918.tsv` (2026-12-13). It was taken at XLOG
`2bcb918` (xlog#20: `xlog-cube` holds heads wider than two as cube n-ary relations,
`Cube::add_nary_relation`, lance-graph#2362). Against `census-0e36e3d.tsv` (below, now in git
history), all 49 refused-on-data rules now agree with the oracle (`tri`, `echo`, `cyc`,
`clique5` and their SCCs): 243 rules, 171 oracle-agrees, 72 refused, 0 refused-on-data, 0
oracle-disagrees; Datafrog agrees on all 171. These 49 run with the host loop (`host_loop` true).
One refused rule (`local_order`) changed only its reason, to the new `WideAtom` refusal. Routes
unchanged (29 set, 2 reach).

The previous census, `census-0e36e3d.tsv` (2026-12-13). It was taken at XLOG
`0e36e3d` (xlog#19: `xlog-cube` keeps no second copy of the cube's relations; a single-relation
body reads the cube through `Cube::materialize_view`, lance-graph#2355). Apart from the revision
label it is byte-identical to `census-b64dfb4.tsv` (below, now in git history), row for row in
the same order: 243 rules, 122 oracle-agrees, 72 refused, 49 refused-on-data, 0
oracle-disagrees; routes unchanged (29 set, 2 reach).

The previous census, `census-b64dfb4.tsv` (2026-12-13). It was taken at XLOG
`b64dfb4`: the fork's `main` after it was reset to upstream and the fork's changes were
replayed (xlog#17), plus backward Reach for one-column recursion (xlog#18, EXO-463), against
the native Cube at lance-graph `c88cb6d` (lance-graph#2351: `ReachDir`). Against
`census-d6de529.tsv` (below, now in git history) none of the 438 earlier rows changed. The
13 new rows come from upstream's new integration tests: 8 oracle-agrees in
`executor_config_tests.rs` and 5 refused in `test_ground_term_encoding.rs` (two `Project over
Project`, three reading a refused relation). Totals: 243 rules, 122 oracle-agrees,
72 refused, 49 refused-on-data, 0 oracle-disagrees; routes unchanged (29 set, 2 reach). No
corpus program has a backward one-column recursion, a recursion step without a filter, or a
one-column projection of a recipe head, so the cube changes since `d6de529` move no row here.

The previous census, `census-d6de529.tsv` (2026-11-25, EXO-457). It was taken at XLOG
`d6de529` (xlog#15: correlated two-bound magic demand as a binary seed relation; a `Project`
over a multi-key `Join` runs through the recipe flattening instead of being refused) against
the native Cube at lance-graph `fc90ba1`. Against `census-dff3270.tsv` (below, now in git
history) the counts are unchanged (114 oracle-agrees, 67 refused, 49 refused-on-data,
0 oracle-disagrees) and exactly 2 rows changed, both only in their refusal reason: the `dry`
rule of `test_epistemic_gpu_wcoj_execution.rs` (literals 262 and 264) now reaches the
flattening and is refused there (`multi-way fallback Join`, was `Project over Join`).

The previous census, `census-dff3270.tsv` (2026-11-25, EXO-457). It was taken at XLOG
`dff3270` (xlog#13 + #14: magic-set seeds lowered to cube semijoins, `Restrict` from
lance-graph#2207) against the native Cube at lance-graph `fc90ba1`. With the file-path prefix
stripped it is byte-identical to `census-28b41f5.tsv` (now in git history): 230 rules,
114 oracle-agrees, 67 refused, 49 refused-on-data, 0 oracle-disagrees, routes unchanged. No
corpus file uses `#pragma magic_sets` (0 of 47), so this census shows only that the magic
lowering changed nothing else; the magic witnesses are xlog-cube's `route_c` tests and its
`magic_scaling` example.

The previous census, `census-28b41f5.tsv` (2026-11-25, EXO-400). It was taken at XLOG
`28b41f5` (xlog#12: a non-recursive derived binary head is a recipe for its readers, EXO-396)
against the native Cube at lance-graph `11e8e01`. Against `census-1435111.tsv` (now in git
history), exactly 5 rows changed and nothing else moved: 114 oracle-agrees (was 109),
67 refused (was 72), 49 refused-on-data, 0 oracle-disagrees. The five are `fof` (two files),
`mutual` and the two `sg_result` rules, each from refused ("computed or out-of-range output
column") to oracle-agrees, with Datafrog agreeing on all five. Set routes stay at 29.

The previous census, `census-1435111.tsv` (2026-11-24, EXO-394), was taken at XLOG
`1435111` (xlog#11: stratified negation over one-column sets) against the native Cube at
lance-graph `2075f7b` (#2171: `SetExpr::Column`). Against `census-097c351.tsv` (now in git
history), exactly 16 rows changed and nothing else moved: 109 oracle-agrees (was 102),
72 refused (was 79), 49 refused-on-data, 0 oracle-disagrees. Seven rules moved from refused
to oracle-agrees, all with Datafrog agreeing: `isolated` ×2, `no_in` ×2, `leaf_part`, and
the two `__xlog_query_0` rules that read `no_in`. Nine rules that already agreed moved onto
the set route (`has_in` ×2, `part` ×2, `has_children`, `dummy_e1`/`e2`/`e3`); set routes went
from 13 to 29. `keep` and `dry` stay refused (negation over a join-shaped body).

The previous census, `census-097c351.tsv` (2026-11-24, EXO-390), was re-taken at XLOG
`097c351` (xlog#10, arrow 58) against the native Cube at lance-graph `855d051`. It is
byte-identical to the previous census `census-007bb19.tsv` (now in git history) once the
revision label is removed: same rungs, reasons, Datafrog, reference and route columns on all
438 rows. The XLOG test corpus and xlog-cube are unchanged since `007bb19`, and the
adapter consumes none of the Cube additions made since then (`body_answer`, `closure_wide`,
`base_closure`, tiled construction, the delta lifecycle; see
`.claude/plans/xlog-reactor-swap-inventory-v1.md`), so the result stays the same. The rest
of this paragraph describes the `007bb19` census, which still holds. It was taken over the XLOG fork at
`007bb19` (AdaWorldAPI/xlog#9: one-column heads routed to cube sets), with
the test corpus unchanged since `c9bd9dc`. Every compiled rule has a verdict:
102 oracle-agrees, 79 refused, 49 refused-on-data, 0 oracle-disagrees,
0 lowered-unverified; 58 of the 102 are native-tested. Against the previous
census (`census-656def9.tsv`, in git history) exactly 15 rows changed, and
they are the 15 rows with a `route` (13 `set`, 2 `reach`), each from refused
to oracle-agrees; the other 423 rows are byte-identical in the earlier 14
columns. Datafrog agrees on all 102 oracle-agrees rules and disagrees on none
(integer constants in positive atoms are lowered as semijoins). With its join
deliberately broken at `656def9`, Datafrog disagreed on 69 of the then 87
while every rung stayed the same.

The reference column (naive oracle vs Datafrog, no cube) gives an expected
answer for refused rules too. Over the 230 compiled rules: 102 oracle-agrees
and 49 refused-on-data agree; of the 79 refused, 26 agree on non-empty
answers, 9 agree only on empty answers, and 44 are unavailable (the naive
oracle has no floats, `is` expressions or aggregates, five ILP `learnable`
rules have no ordinary AST rule, and five read a base with non-integer
facts). 0 disagreements. With Datafrog's join deliberately broken (the right
row read from the wrong end), the reference column reported 114
disagreements at `656def9`, 43 of them on refused rules, while rungs and
reasons stayed byte-identical. A census takes about 15 minutes on this
container.

## Known limits

- Components are evaluated in the compiler's stratum order: only the ORDER
  comes from the plan, every row from the AST. A wrong order that both sides
  share would not show.
- The naive oracle refuses negation of a predicate inside its own component,
  unsafe rules, `logsumexp`, and terms such as strings and lists. Bounds:
  200,000 rows per relation, 2,000,000 partial bindings per firing, 10,000
  rounds (policy pins).
- XLOG's reference evaluator is exhaustive over a value domain; a rule whose
  bound `values ^ variables` exceeds 5,000,000 gets no `xlog-ref` answer.
- Bag counts are not checked: both sides are compared as sets, which is the
  declared semantics of these programs.
- A rule reading a base relation that is neither binary `u32` nor integer
  facts (strings, floats) has no naive oracle.
- XLOG's reference evaluator (the cross-check column) reads binary bases only
  (one-column bases are marked unavailable for it),
  and gives no answer for a derived predicate with facts.
- Derived integer columns are narrowed to `u32` before a later SCC reads them
  in the `xlog-ref` arm (its matcher does not equate `U32(1)` with `I64(1)`).
