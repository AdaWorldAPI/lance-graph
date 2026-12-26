# D-VCOMP-2: the composition is a registered method's DO

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/virtual_constitution_method.rs`, 7 tests). Tests only; `src/` of every crate is unchanged. Follows D-VCOMP-1 (merged in #2477). Reported on EXO-489.

**Question:** can the walk composition of D-VCOMP-1 be called through a registered class and method, instead of through test code that computes it?

**Answer:** yes, for relations constituted by properties, with the executor and the words that exist. The method's DO is the composition; `lance-graph-r2il::binding::run_gated` runs it. This closes D-VCOMP-1's gap 5 and, for this form, D-VCOMP-0's gap 6.

## The call

| part | what it is |
|---|---|
| ON | the member class |
| WHEN | the member's layer lies on the walk, three-valued. An absent member is UNKNOWN, so it is not in the gate |
| DO | per visited group `=` and `COUNT`; per step `+` over the routes and `*` by the group's size |
| path | `register` → `method_ref` → `prepare_gated` → `run_gated` under a permit |

An eight-station walk is 25 words and 8 counts. The receipt names the method and keeps the number of walks up to every station.

## Shown

- `k = 2..8`: the method, D-VCOMP-1's fold and D-VCOMP-0's stored pairs give one count.
- A property write needs a new plan and no new registration. The old plan is refused. An absent member is not counted, and a source without a presence plane is refused.
- Refused: an unknown method, another store's reference, a missing or wrong permit, another guard's gate, and either half of the call without the WHEN.
- Routes add (a diamond gives two), and a second occurrence of a group edge counts.
- Four tiles work. `256^8` is refused as an overflow, not wrapped.
- Two properties keep four parallel tracks apart: 4 walks, not 256.
- The nine-station ring runs, beyond the body recipe's eight variables.

## What is behaviour and what is data

The law, or the group edges, are laid out into the words. They are part of the method's identity: another law under a bound method is `BehaviourImmutable`. Members and their properties stay data. So a property write is a write, and a group edge write is a new method. D-VCOMP-1's arm B, where edges are data, is not reachable through a method today.

## Gaps

1. **Words grow with groups.** No polyfill word groups (`GROUP_SUM` is not executable at this seam), so each group costs its own count. At 64 fields, eight layers of four tracks are refused. Pinned by `a_correlation_costs_words_per_group`.
2. **Group edges as data** need a word that reads a second class. `run_gated` reads one population.
3. **The caller still evaluates the WHEN** and vouches for the gate plane, as `run_gated` documents.
4. **`Cube::body_answer` has no admission path.** The stored-pair form still runs by `RelId`.
5. Not timed.

## Falsifiers

Nine deliberate breaks, each red. Four in the test's layout: a route dropped, size not multiplied, track ignored, guard firing on absent rows. Five in the shipped executor: gate not applied, frame not rechecked, permit not asked, gate witness not compared, product wrapping.
