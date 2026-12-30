Written before the runs, 2026-12-27.
1. A guard generated from each rule (changed atom + rest of the body) never misses, for every consumer.
2. Used on walk counts, the guard made for reach misses some changes (Ada's effect), on the cube too.
3. Reading only OLD relations is enough when each rule holds one changed atom (hop chain); it misses for a rule with several (triangle).
4. A count behind a set rule (edges deduplicated first) needs presence only, although the consumer counts.
5. Trace: the 13 misses come from few distinct statements (guess: under 6 edges).
6. Trace: more than half of the relevant changes first touch the chain at hop 2 or later, so kept early vectors stay usable.
7. Trace: a two-sided scope (reached before, and still able to finish after) removes most of the 29 pairs whose final vector did not change.
