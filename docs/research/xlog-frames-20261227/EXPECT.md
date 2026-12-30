# Moving frames over resident sums: scope and expectations

XLOG session, 2026-12-27. **Written and committed before any run.** Canonical question: EXO-653, protocol: EXO-656.
Algebra only. No weather data is read here, so nothing below can say whether a storm behaves this way, and nothing
touches the failed forecasting criterion.

## Taken over, not repeated

- Any centre on the sphere, fixed members: 7 sums for first moments, 16 for second moments (weather session, Ada).
- Unit bearings do not close: 160 centres need 320 numbers (XLOG, `fc5d6a81`).

## Questions, expectations, and what would refute them

| | Question | Expectation | Refuted if |
|---|---|---|---|
| F1 | How many linear sums give the amplitude and phase of the angular mode m of a scalar field, for every centre on the sphere, fixed members, weighted by sin^m of the distance? | 2m+1 for mode m; 16 for m = 0..3 together | the numerical rank differs |
| F2 | The same for inflow and swirl | finite, more than for a scalar; I do not know the number | the rank grows with the number of centres |
| F3 | Unweighted modes (every cell counts alike) | no closure; but a few numbers suffice at 0.1 % when the ring is far from the centre and the centre moves little | exact rank stays small, or the tolerance rank does not fall |
| F4 | Does an m = 1 signal tell a wobble of the phenomenon from a badly placed observer? | No. For one field at one time the two are the same change; the offset between the centres of two fields is free of it | a readout of one field separates them |
| F5 | Membership: can any finite set of moments per tile give the exact sum over a moving ring? | No, for every order there are two fields with equal moments and different ring sums | the construction fails at some order up to 6 |
| F6 | Cost of an exact ring sum: all members, carrying the difference, or a hierarchy with its boundary | the difference wins for steps well below the ring width; for steps of a cell or more on rings of a few cells it saves less than half; the hierarchy pays only for large discs, hardly for thin rings | otherwise |
| F7 | One state for all straight tracks c(t) = c0 + vt | closes with finitely many space-time sums, fixed members | rank grows |
| F8 | Accumulate and release: which rules can be summarised per time segment for every starting level | releasing a fixed amount: 1 number; clipping at empty and full: 3; emptying completely: no fixed number | otherwise |
| F9 | Does total accumulation see the order of events? | no for the fixed amount, yes for clipping and emptying | otherwise |
| F10 | Trajectory as a relation: `load(T, sum(N)) :- track(T, C), near(C, X), val(X, N)` on the XLOG cube, with all three relations changing | the generated differences are exact; the joined rows are never stored | one wrong result |

Tolerances: integer arithmetic must agree exactly; floating point to 1e-9 relative; numerical rank by a gap of at
least 1e6 between kept and dropped singular values.

Four verdicts are kept apart as the brief asks. This work can only give the first, algebraic exactness, and costs in
cells read. It gives no verdict on reconstruction, transfer or prediction.
