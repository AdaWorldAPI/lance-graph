# Does "doubt first" need many readings per intervention? Expectations before the run

XLOG session, 2026-12-27. `FACE.md` guessed why the reader won on the face (24 markers per switch-off) and lost on the
toy weather (one place). The face-model session proposed the test (EXO-650, `1c7198f6`): read each run of the toy weather
at many places. The readers of `face.py` stay unchanged.

**Set-up:** Lorenz-96 with the hidden driver, 300 watched cases. Candidates: all 36 places, a noisy copy of place 0 and
the gauge. A run changes one candidate and is read at **all 36 places** or, as control, at **one**. Causes are searched
for every place among its 13 neighbours and the two decoys, as before. B runs for all candidates together; 20 repeats.

| | Expectation |
|---|---|
| H1 | read at one place, doubt first loses against even at B = 190 (as before) |
| H2 | **read at 36 places, doubt first beats even at B = 76 and at B = 190** |
| H3 | reading at 36 places helps the reader that checks the watched values more than the one that trusts them |

**The guess is wrong** if H2 fails.
