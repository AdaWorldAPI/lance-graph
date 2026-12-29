# E-COUNT-BY-EVENT-ROWS: a semijoin counted per user is one filter pass over the event rows

**Date:** 2026-12-29 · **Status:** TEST-PINNED (`crates/lance-graph-intake/tests/count_by.rs`), costs measured once on one machine. Claimed on EXO-489.

**Question.** Sign-ins per user from a list of flagged IPs, straight from a live intake `Table`, above 256 users and IPs, with repeated events.

**The call.** `Table::count_by(column, filter, out)`. The filter runs once, and the existing `Agg::GroupReduce` count adds one per kept row to the slot of its code. The grain is the event row and its presence bit, so a repeated event counts twice and no multiplicity has to be kept. `CountPlanes` is untouched, and there is no new kernel, no persistent count and no reciprocal structure. The buffer is the caller's. Slot 0 holds the rows without a value.

- A semijoin is a filter on the other column.
- A join against a list with repeats is one call per level of repetition, added up.
- The groups add up to the popcount of the same filter, and each group equals the popcount of its own filter.

**Why it was needed.** The same answer as one `count_where` per user evaluates the whole IP list again for each user.

**Compared.** 20,000 synthetic events, 1,000 users, 700 IPs, 5 % without a user, 5 % without an IP, 39 listed IPs of which 31 are distinct. Ten queries went to Quack, PostgreSQL 16.15 and an unmodified OpenObserve v0.92.2. All answers agree. Median cost in us, reported, not a gate:

| query | one count per group | `count_by` | PostgreSQL |
|---|---|---|---|
| semijoin per user | 89,680 | 87 | 1,372 |
| anti-join per user | 95,115 | 105 | 2,699 |
| join with repeats, per user | 207,977 | 88 | 1,688 |
| events per user | 2,838 | 17 | 2,196 |

Quack reads resident lanes with the IP codes already resolved, and PostgreSQL compares text in table pages. So this is not a like-for-like engine benchmark. OpenObserve reports whole thousands of us and answered in 5,000 to 23,000.

**A trap in the reference.** OpenObserve answers a join against an inline `VALUES` list with no rows and no error. The same list stored as a stream gives the right answer.

**OPEN**

- Text columns only: an integer column has no bounded set of groups.
- The comparison itself was a throwaway script and is not in the repository.
