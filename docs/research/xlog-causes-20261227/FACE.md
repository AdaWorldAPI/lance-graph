# Face tasks as known causes: which few interventions are worth most?

XLOG session, 2026-12-27, for EXO-650 and EXO-653. Research only. Expectations: [EXPECT-FACE.md](EXPECT-FACE.md), commit
`d2bcf568c5a0043e26ac02a95013e10e1afc757a`, before the run. Output: `out/face.out`. Run: `python3 face.py` (under a
minute, NumPy).

**Dropped as a method for weather.** Asking first about what one knows least wins clearly on the face, where every
switch-off is read at 24 markers. Taken unchanged to the toy weather, where it is read at one place, it loses clearly.

**What does carry over is simpler:** switch every candidate off a few times, all equally often, and measure **how much**
changes instead of whether something flips.

## On the face

10 tasks, 24 markers, measured lengths (Guihard et al. 2022). 200 made-up worlds of each kind. Error of the effect
sizes, 0 perfect, 1 as bad as saying zero. B is the number of switch-offs; 300 moments were watched before.

| | add up: B = 20 / 80 | hidden cause: B = 20 / 80 | level off: B = 20 / 80 |
|---|---|---|---|
| watch only | 0.25 | 0.46 (0.43 with 10,000 moments) | 0.74 |
| evenly, switch-offs only | 0.28 / 0.13 | 0.28 / 0.13 | 0.98 / 0.91 |
| at random | 0.19 / 0.11 | 0.27 / 0.13 | 1.18 / 0.78 |
| **doubt first** | **0.15** / 0.10 | **0.22 / 0.12** | 0.77 / 0.72 |
| trusting what was watched | 0.15 / 0.10 | 0.33 / 0.21 | 0.73 / 0.72 |

- **Doubt first beats random** at B = 20 by 20, 19 and 35 %.
- **Trusting the watched values costs most when a hidden cause is at work.** Checking them against the switch-offs is
  what makes the difference: 32 % less error at B = 20, 45 % at B = 80.
- **Two tasks that always fire together:** watching alone said "cannot tell" in every world, as it should.
- **When movements level off, nobody does well.** One number per task and marker is then the wrong picture.

## On the toy weather (hidden driver, 300 watched cases)

AUC for finding the causes among 15 candidates; 0.85 was simple matching.

| runs in total | 75 | 150 | 450 |
|---|---|---|---|
| **evenly, switch-offs only** | **0.96** | 0.96 | 0.95 |
| at random, mixed with the watched values | 0.79 | 0.83 | 0.87 |
| doubt first | 0.76 | 0.78 | 0.83 |

- **Five runs per candidate reach 0.96** when the size of the change is measured. With yes or no it took 100 (0.99) or
  30 (0.92); see `README.md`.
- **My first guess at the reason was wrong.** I had blamed the single place at which a run was read. Tested with 36
  places ([EXPECT-PLACES.md](EXPECT-PLACES.md), commit `820f1bc8`, `places.py`): doubt first still loses to even
  switching, 0.84 against 0.96 at 76 runs and 0.86 against 0.96 at 190, and it does no better than random.
- **The next guess, not tested:** a run of the toy weather has no reading error, so a place that is no cause changes by
  exactly nothing. Mixing in watched values only adds error there. On the face every reading was off by 2 mm.
- The two decoys change nothing when set, by construction. That helps every reader that switches.

## Expectations

| | |
|---|---|
| right | G3 in all three kinds; G4; G5 (from B = 20 on) |
| partly | G1: right for the locked pair, but with levelling off everything is "cannot tell". G2: more moments do not cure it, but the error is 0.46, not above 0.5 |
| **wrong** | **G6:** 0.78 at B = 150, needed 0.85. **G7:** even switch-offs win by 0.12 to 0.21 |

## Limits

- The truth is the table's, not anatomy. Tasks are not single muscles. Pairs without a value count as 0.
  The paper probably lists only movements above a quarter of the largest one, so these pairs are small, not zero. The
  face-model session re-ran `face.py` with values up to that limit (EXO-650, `1c7198f6`): with adding and with a hidden
  cause doubt first still beats random by 17 to 20 %; with levelling off the readers that switch get worse.
- Every reader was told the typical size of an effect and starts from the reading error of 2 mm. That helps all alike.
- A face has no time and no feedback here. The step to real lows was not taken, because the method failed before it.
