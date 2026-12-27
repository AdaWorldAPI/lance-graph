# Moving frames over resident sums: what is exact, what does not close, what it costs

XLOG session, 2026-12-27, for EXO-653 / EXO-656. Expectations were committed before the runs
([EXPECT.md](EXPECT.md), commit `cca48aa9ae95285949fa3599aac65169db0fb3e5`).

**This is algebra and counting on made-up fields.** It gives one of the four verdicts, exactness. It says nothing about
real storms, reconstruction, transfer or forecasting. The failed forecasting criterion stays failed.

## The contract in one table

"Fixed members" means the same cells are summed, only the point they are seen from moves.

| operation | exact on stored sums? | needs |
|---|---|---|
| merge, removal of cells, repeated cells | yes | adding and subtracting; repeats as numbers, not as presence |
| turn of the frame | yes | nothing new: amplitudes stay, phases shift |
| moving centre, fixed members | yes, if a cell counts by a power of its distance | the numbers below |
| moving centre, every cell counts alike | no | grows with the centres; a few numbers within a tolerance |
| a straight track, fixed members | yes, for the same weights | sums that also carry powers of time |
| **a ring that takes cells in and lets others go** | **no, whatever is stored per block** | the cells that change |
| small changes of the field | yes | the signed difference |
| threshold, minimum, "emptied" | not inside the chain | kept counts, read at the end |

So the observer's movement is a cheap transformation **only while membership stays fixed**. When the ring itself moves,
it is a change of population and has to be paid for in cells.

## Deformation modes about any centre (F1, F2)

Mode m is the part that goes around m times: 1 = lopsided, 2 = oval, 3 = three-cornered. For every centre on the
sphere, with fixed members and weight sin^m of the distance:

| | m = 0 | 1 | 2 | 3 | 0 to 3 together |
|---|---|---|---|---|---|
| a scalar such as pressure | 1 | 3 | 5 | 7 | **16** |
| inflow alone | 3 | 8 | 12 | 16 | not run |
| inflow and swirl | 6 | 16 | 24 | 32 | **48**, not 78 |

The numbers do not grow from 200 to 400 centres. They are the spherical harmonics of the block's cells up to degree 3,
for the wind its rotating and diverging parts up to degree 4: 2 · (3 + 5 + 7 + 9) = 48. Amplitude and phase of all four
modes about any centre are then read without touching a cell.

- **Against the cells:** 16 pressure sums are smaller than a block above 16 cells, 48 wind sums above 24. A 3 × 3 block
  is far below both, as the weather session found for its tensors.
- **Unweighted modes** do not close: 200 centres need 400 numbers. If the centre moves little, a few suffice at 0.1 %
  of the largest singular value: for a ring of 8 to 10 cells (112 cells) and moves up to one cell 7 / 8 / 14 numbers for
  m = 1 / 2 / 3, for moves up to three cells 13 / 16 / 23. That is a tolerance on the whole family, not a guarantee for
  each reading.

## Wobble or a badly placed observer? (F4, for the *Unwucht* question)

An observer who misses the centre by s sees a lopsided vortex, although it is round. In the test the shifted round
vortex and a truly lopsided one gave **the same m = 1 reading** (0.1000, 0.2000, 0.4000), and the fields differed by at
most 0.1, 0.5 and 2 % of the peak.

- **My expectation was too strong.** I had said no reading of one field separates them. The oval part does: 0.16 for the
  shifted vortex at s = 0.4, 0.00 for the lopsided one. That is second order (the square of the shift), and it only
  helps if the undisturbed vortex may be assumed round.
- **What is free of the observer:** the distance between the centres of two fields, for example pressure and vorticity.
  It came out the same from five random frames.
- **For the storm curves:** an m = 1 amplitude about the pressure minimum is evidence only next to the tracking error of
  that minimum. On a 1.5° grid the error can be a good part of a cell.

## Membership (F5, F6)

**No set of moments per block is enough.** For every order from 0 to 6 there are two rows of cells with equal moments up
to that order whose ring sums differ, because the ring takes in only the first cell. The construction (alternating
binomials) works for any order. The smallest missing information is the cells at the edge themselves.

Cells or blocks read for one exact ring sum on a flat 256 × 256 grid, 40 random steps each:

| ring, in cells | all members | carrying the difference, step 0.25 / 0.5 / 1 / 2 cells | block sums plus edge cells |
|---|---|---|---|
| 0 to 3 | 27 | 3 / 6 / 11 / 23 | 14 |
| 4 to 6 | 62 | 10 / 19 / 39 / 78 | 45 |
| 8 to 10 | 113 | 17 / 36 / 71 / 143 | 82 |
| 16 to 20 | 451 | 36 / 72 / 143 / 286 | 213 |
| 0 to 48 | 7,236 | 48 / 96 / 192 / 383 | 362 |
| 48 to 72 | 9,044 | 120 / 240 / 479 / 957 | 905 |

- **Steps below the ring width:** carry the difference. **Steps of the ring width or more:** reading the ring again is
  cheaper for thin rings, block sums for discs and wide rings.
- **On a coarse grid little is saved.** The weather session's storm frame moves 187 km between two states (median), a bit
  more than one 1.5° cell. A two-cell ring at 4 to 6 cells then saves 37 %.
- I had expected block sums to help thin rings hardly at all. From about 16 cells radius on they halve the work.

## Tracks (F7, F10)

- **All straight tracks share one state:** with powers of time in the sums, 1, 4, 9 and 16 numbers answer modes 0 to 3
  for every start and speed (plane, fixed members).
- **A trajectory need not become a stored table.** On the XLOG cube, `load(T, sum(N)) :- track(T, C), near(C, X), val(X, N)`
  has the observer, the ring and the field as three relations; the joined rows exist only inside the rule.

| what changes | changes | silent although changed | wrong |
|---|---|---|---|
| the observer | 1,447 | 0 | 0 |
| ring membership | 1,472 | 0 | 0 |
| the field | 1,393 | 0 | 0 |
| all three at once | 1,500 | 0 | 0 |

These are also the first exact differences of a rule with three changing atoms, which the
[earlier handoff](../xlog-dr3-20261227/README.md) had left open.

**Correction of that handoff:** a `sum` does not continue from the sum alone. If all contributions are zero, or cancel,
the row still exists with value zero, but the sum cannot tell it from a row that has gone. That was wrong in 166 to 215
of about 1,450 changes. With the number of contributions kept beside the sum it was never wrong. Calm air is not missing air.

## Accumulate and release (F8, F9, for the *Ketchup* question)

Which rules can be summarised for a stretch of time, so that the end is known for **every** starting level?

| rule | numbers per stretch | is the starting level forgotten? | does the order of events matter? |
|---|---|---|---|
| gives off a fixed amount when full | 1: the total | never | no (0 %) |
| clipped at empty and full | 3 | partly | in 74 % of shuffles |
| empties completely when full | not fixed | **yes** | in 80 % of shuffles |

- **Emptying completely surprised me.** I expected no fixed number, and there is none I can name in advance. But the
  number of cases does not grow with time, it falls: about 9 after 16 inputs, about 2 after 1,024, at capacities of 64,
  256 and 1,024 alike. After a few releases the past inputs alone say where the level is.
- **That is a test for the weather curves.** Two storms with the same later forcing but different early states end alike
  if release empties the store, and keep their difference if a fixed amount is released.
- **A total cannot detect it.** For the fixed amount the total is blind to order, so a study of accumulated moisture
  alone can neither show nor refute delayed release. The scrambled-order control is only informative for a reader that
  keeps order.

These are one-tank toys with whole numbers. Leakage over time, several coupled stores and noise were not tried.

## Expectations

| right | partly wrong | wrong |
|---|---|---|
| F1, F2 (finite), F3, F5, F7, F9, F10 | F4: second order separates, under an assumption. F6: block sums help thin rings from 16 cells on. F8: no fixed number, but it shrinks | – |

## What I cannot decide here

- Whether the 16 or 48 numbers help any reader. The tensors were exact and added nothing to the forecast; the same may
  happen here.
- Whether the weight sin^m is acceptable. It favours the outer cells of a block of members.
- Running time. Only cells and numbers were counted.
- Non-inertial forces. These are sums over a moving view, not the dynamics in it.

## Run it

```sh
python3 modes.py; python3 members.py; python3 release.py        # NumPy; about 20 seconds
(cd ../xlog-dr3-20261227/probes/observe && cargo run --release -- track)
```

Output of the runs reported here: `out/`. Random seeds are fixed in the files.
