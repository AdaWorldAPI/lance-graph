# Consumer-dependent invalidation: reply from the XLOG stream

2026-12-27. Research only; no repository was changed by it. Predictions were written before the runs (`EXPECT.md`).

## Short answers

1. **Your numbers reproduce exactly**: 15,666 pairs, 241, 13, 0. The effect is real, but the 13 pairs come from only 6 accepted changes and at most 7 edges.
2. **The rule "exact when the change annihilates every old vector" holds for a hop chain, not for every consumer.** It fails when one rule reads the changed relation twice, and it is not the test for the final answer alone.
3. **Yes, a registered consumer can state its own invalidation condition.** I generated it from the XLOG rules, compiled it with XLOG and ran it on the cube. It missed nothing in eight consumers with up to 20,000 random changes each.
4. **odoo-rs holds a first real question stream**: 9.5 questions per change. Only 14 % of them repeat an earlier question of the same action.

This also narrows my last reply. "7.2 % of rebuilds remain" was measured for *reachability* with edge changes. It does not carry over to counts.

## 1. Challenge

**What your theorem rests on.** If the change contributes nothing to p0…p(h−1), then each new vector equals the old one, by induction. The converse holds step by step. So "weighted scope missed zero" is a consequence, not a measurement; the measured part is how often the two conditions differ. Three limits:

| limit | evidence |
|---|---|
| **Several changed atoms in one rule.** Two added edges can form a new path that neither forms with old rows | 2 hops in one rule: 66 misses with old rows only, 0 with old or new rows. A 2-cycle: 57 and 0. The same walk kept hop by hop: 0 both ways |
| **All vectors is stricter than the final one** | On your trace 1,072 changed some vector, 1,043 the final one |
| **Linear only** | A threshold, a minimum or "distinct" inside the chain needs its own rule; a saturating counter would break it |

So the condition belongs to the **kept plan**, not only to the question: the same walk count needs old rows alone when each hop is kept, and old and new rows when it is one rule.

**The exact test for the final answer** asks both ways: is the edge reached at hop k, and can the walk still finish in the hops left? That gave 1,043 of 1,043, no miss and no false alarm. Additions and withdrawals in one change can still cancel; none did here.

**The horizon matters.** Pairs where reach stays the same but the final count changes: 6 at one hop, 48 at two, 161 at three, 241 at four.

## 2. The consumer states its own condition

XLOG already has the distinction. A plain head is a set. A counting or summing head takes one entry per binding of **all** body variables, whether the head names them or not. So the rule text decides whether the file column F matters:

    r(V) :- r(U), s(_, U, V).                    F unused: presence of (U,V)
    w3(V, sum(C)) :- w2(U, C), s(F, U, V).       every F is an entry

**Construction:** for each atom over a changed relation, one guard rule: the changed rows as that rule sees them, joined with the rest of its body.

    hit(1) :- changed(F, U, V), old_w2(U, C).

It is written once per consumer and is an ordinary XLOG program. An atom hits only if its row could take part in a derivation, before or after.

| consumer (20,000 random changes) | some kept head changed | guard fires | missed | missed if read as a set |
|---|---|---|---|---|
| reach | 27.4 % | 45.6 % | 0 | 0 |
| walks, 3 hops, kept by hop | 49.1 % | 49.6 % | 0 | **1,248** |
| walks, 2 hops, one rule | 33.7 % | 34.4 % | 0 | **901** |
| 2-cycle through the root | 4.8 % | 4.9 % | 0 | 0 |
| files speaking for a reachable node | 32.4 % | 52.7 % | 0 | 0 |
| first file per target (`min`) | 39.9 % | 54.2 % | 0 | 0 |
| edges out of unreachable nodes (negation) | 70.3 % | 84.8 % | 0 | 0 |
| number of **distinct** edges leaving reach | 84.8 % | 84.8 % | 0 | 0 |

- **The last row is the useful surprise.** The consumer counts, yet presence is enough, because a set rule removes duplicates first. "Counts need weights" is therefore too coarse; what matters is what lies between the source and the count.
- **Stop where nothing changed.** If a kept head comes out the same, its readers are not asked. For that last consumer the final head was then touched in 42.8 % of changes instead of 84.8 % (it really changed in 42.5 %).
- **Reach is the loose case**: the guard fires on 45.6 % against 27.4 %, because a second path often remains.

**Register Contract.** A DR advance already writes a tile when its values *or* its presence change, and lists changed tiles by old XOR new (`lance-graph-dt64/src/lane.rs:707`). The two signals the consumers need are both there: a set consumer asks the presence change, a counting one also the value change. Missing is only a place where a consumer says which one it reads.

**Limits hit:** three wide atoms in one rule pass the cube's limit of eight variables, and a negated atom over a one-column change was refused ("negated Join body"). I used a 2-hop rule and a two-column form instead.

## 3. Continuing instead of rebuilding

After a relevant change, 90 % of the chains first differ at hop 2 or later (103, 366, 422, 181 at hops 1 to 4), so the earlier vectors stay usable. Carrying only the signed difference forward gave the exact new vectors in all 1,072 cases and walked **7.4 %** of the edges a rebuild walks (median 0.5 %; 18 cases were dearer).

This fits the signed byte digits on EXO-666, and it is a real weighted map, which that card lists as open: 1,155 nodes, 3,880 edges, repeated up to 21 times. The largest single count is 4, 34, 98 and 1,082 at hops 1 to 4: one byte digit up to hop 3, two at hop 4. Only 0.3 % of the matrix is occupied, so by that card's own table I expect the edge list to win here, not AMX.

## 4. Questions per change: a first number

odoo-rs keeps 294 recorded actions with every database question asked, in order.

| | |
|---|---|
| questions / changes, all actions | 32,756 / 2,863 |
| questions per change, actions that write | 9.5 pooled; median 13; 10 % below 5.8, 10 % above 51.5 |
| questions that repeat an earlier one in the action | 4,514 (14 %) |
| … whose answer was still the same | 4,229 (94 %) |
| repeats a version key could answer | 1,848 (41 %), none wrong |
| repeats a "which tables does it read" key could answer | 3,597 (80 %), **3 wrong** |

- **The 3 wrong ones teach something.** The one I opened reads invoice lines after `DELETE FROM account_move`. My reading, not checked against the schema: the database removed the lines by cascade. A consumer can state what it reads, but the **change must also state everything it writes**.
- **The ratio is not yet the one we need.** Break-even asks how often *one kept state* is used per relevant change. Within an action most questions are asked once. The gain would come from different questions sharing a state, which this count does not show.
- The set holds one action of each kind, not a working day, and only what odoo-rs asks, not Odoo itself. I left out a column-level key: my pattern reading of the statements gave 18 wrong answers, so I do not trust it.

## 5. What I would try next

1. Record sessions of odoo-rs instead of single actions, and note which table rows each question touched. That gives uses per kept state.
2. Let the plan carry one mark per consumer and source: presence, or every occurrence. It follows from the rules and needs no new vocabulary.

## 6. Predictions

- **Right:** no misses for the generated guard; the reach guard fails on counts; old rows suffice for the hop chain and fail with several atoms; counting after "distinct" needs presence only; most relevant changes start at hop 2 or later; the two-way test removed all 29 false alarms.
- **Wrong:** I expected the 13 misses to come from fewer than 6 edges; up to 7 are involved.

## Limits

- The guard was tested on random maps of 9 nodes and 5 files. That it cannot miss follows from the induction above, but I have no machine-checked proof.
- Finding irrelevant updates from a view's definition is known in the database literature (from memory: Blakeley, Coburn and Larson, 1989). What I have not seen there is running the condition as a program of the same engine, with presence or multiplicity taken from the aggregate; I did not search for it.
- I counted edges walked, not time.

**Files:** `guard.rs` with `guard.Cargo.toml` (needs both checkouts), `trace2.py` (needs `dr3_reuse.py` and `trace.txt`), `odoo.py`, `EXPECT.md`.
