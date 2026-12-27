# Face tasks as known causes: which few interventions are worth most? Expectations before the run

XLOG session, 2026-12-27, answering the owner's idea and the face-model session (EXO-650, comment `30450026`), whose
three changes to the marking rule are all taken over.

**Causes and effects.** 10 facial tasks and 24 skin markers, measured on 53 adults (Guihard et al. 2022, CC BY,
`face_tasks.tsv`). Each value is a length in mm at full effort. **These are tasks with several muscles, not single
muscles.** Pairs without a value count as 0, which is my assumption. The truth is the truth of this table, not anatomy.
No class or behaviour in OGAR or myth is touched. No faces of people are used.

**Made-up worlds,** 200 of each kind. Three hidden expressions fire several tasks at once. Two tasks always fire
together in a fixed ratio, so watching alone can never separate them. Readings have an error of 2 mm.
Three kinds: **add** (movements add up), **saturate** (they level off at 12 mm), **hidden** (they add up, and the hidden
expressions also move the markers directly).

**A reader** watches 300 moments, then may switch off one task in one moment, B times, and read before and after.

| reader | how it spends B | how it estimates |
|---|---|---|
| watch | not at all | regression |
| even | the same number per task | switch-offs only |
| random | random tasks | both, weighted |
| **doubt first** (the candidate) | one per task, then always the task it knows least about | both, weighted |
| trusting | like doubt first | both, without checking the watched part against the switch-offs |

"Weighted" compares watched and switched-off values over all markers of a task. If they disagree by more than their
errors allow, the watched part loses weight.

**Score:** error of the 240 effect sizes in mm, divided by their own size (0 perfect, 1 as bad as saying zero). No limit
for "moves" is needed. **Cannot tell:** a value whose own error estimate is above half the typical effect.

| | Expectation |
|---|---|
| G1 | watch alone says "cannot tell" for the locked pair in at least 90 % of worlds, for the other tasks in under 10 % |
| G2 | hidden: watch alone is worse than 0.5, and more moments do not cure it |
| G3 | **doubt first beats random at B = 20 by at least 15 % in every kind** |
| G4 | doubt first beats even at B = 20 in add; in hidden the lead is smaller |
| G5 | trusting is the best in add and the worst of the switching readers in hidden |

**Then the frozen reader goes to the toy weather** (Lorenz-96 with the hidden driver, `toy.py`), unchanged: 15
candidates with both decoys, 300 watched cases, B = 75, 150 and 450 runs in total.

| | Expectation |
|---|---|
| G6 | it beats simple matching (AUC 0.85 at 300 cases) from B = 150 on |
| G7 | it beats even switch-offs with the same B, but by less than 0.05 |

**Dropped** if G3 fails in "hidden", or if G6 fails. Real lows are not touched in this step.
