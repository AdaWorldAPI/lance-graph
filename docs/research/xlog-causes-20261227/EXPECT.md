# Can taking support away find weather causes? Expectations before the run

XLOG session, 2026-12-27. Research only. **Question:** an answer has many supports (past cases that share a feature).
Take one candidate cause away. Does the *number* of supports lost point to true causes better than whether the answer
flips?

## Readers

Candidates are cut into thirds. A support is a pair (candidate, past case in the same third). The answer is "event" if
the supports for it outweigh those against, balanced for how often the event happens.

| reader | score of candidate j |
|---|---|
| **flip** | share of cases whose answer changes when j's supports are removed |
| **count** | mean size of the margin that j's supports carried |
| **matched** | j's association counted only among past cases equal in another candidate k; the smallest value over all k |

## Test 1: toy weather with known causes

Lorenz-96, 36 places on a circle, forcing 8. Event: place i is in its upper third 0.1 time units later (about 12 hours).
Candidates: 13 places around i. **Truth by intervention:** set one place to a value from another moment, run again; a
cause changes the event in at least 2 % of runs. Two decoys that change nothing when set: a noisy **copy** of the place
before i, and a **gauge** that reads a hidden common driver (the forcing, varying slowly, in the second world only).
Score: AUC of true causes against the rest, mean over 36 places; 300, 1,000 and 10,000 past cases.

| | Expectation |
|---|---|
| C1 | count beats flip by at least 0.05 AUC at 300 cases; less at 10,000 |
| C2 | flip and count both rank the copy above half of the true causes; matched ranks it below half of them |
| C3 | with the hidden driver, the gauge ranks above at least one true cause in every reader, matched included |
| C4 | interventions need under 100 runs per candidate for AUC 0.95, and score both decoys zero |

## Test 2: real lows, nothing can be set

ERA5 at 1.5 degrees, January 2009 to 2011 as past cases, January 2012 read. Event: the pressure minimum falls by the
upper third of 24 h changes, scaled for latitude. Candidates: jet at 300 hPa, trough upstream at 500 hPa, temperature
contrast at 850 hPa, moisture, inflow, swirl, central pressure, latitude. Decoys: a noisy copy of moisture, a random
column, and the moisture of the same place in another year.

| | Expectation |
|---|---|
| C5 | the copy of moisture scores at least 70 % of moisture itself for flip and count |
| C6 | random and other-year columns score lowest for count, but not for flip |
| C7 | the ranking is unstable: over blocks of days the top candidate stays top in under 80 % of resamplings |
| C8 | taking away moisture and its copy together costs more than the two alone for flip (hidden redundancy) |

**What test 2 can never show:** a cause. It shows what a reader leans on. **Dropped as a method** if in test 1 counts do
not beat flips, or if matched counts do not push the copy down.
