# The storm as cause: hold the eye, add a tail, let the real weather modulate

XLOG session, 2026-12-27, for EXO-653. Ideas from the owner. Research only, outside NF-CR-001. Expectations committed
before each run: `EXPECT-EYE.md` (`0f6058f2`), `EXPECT-LAB.md` (`ca529707`), `EXPECT-FRICTION.md` (`833f1321`).
Raw output: `out/eye.out`, `out/lab.out`, `out/lab2013.out`. All data ERA5, 1.5 degrees, 24 hours ahead.

| idea | result |
|---|---|
| hold the eye as the cause | **a real lever:** a perfectly known eye cuts the wind error around it by 12 % |
| push the eye by what was learned from past storms | **fails:** the forecast gets 2 % worse |
| logarithmic spiral from friction | **confirmed:** a constant 15 degrees over sea, about 31 over land |
| tail behind the storm | there, on the right side, but worth only 0.3 to 0.4 % |
| lab storm first, real weather on top | works: 0.7 to 0.8 % from the weather, nothing when the weather is shuffled |
| radius of the low as the measure | **fails:** the average radius does better |

**None of this is compared with a real weather forecast.** The rivals are simple: "nothing changes", the carried storm, a
mean error map. The failed forecasting criterion stays failed.

## Holding the eye (`eye.py`)

One layer of air, no moisture, no heating. Its 24 h error is 0.49 of "nothing changes". January 2012: 30 starts, 515 eyes.
Change of the wind error against the plain model, 95 % range over resampled days:

| | eye, below 700 km | near, 700 to 1,500 | far, 1,500 to 3,000 |
|---|---|---|---|
| hold every eye on its true course (uses the future) | -39.5 % | **-12.4 %** (-13.4 to -11.2) | -1.7 % |
| hold as many patches elsewhere | -1.4 % | -3.5 % | -4.3 % |
| push the moving eye by the learned mean error | +1.8 % | **+2.4 %** (+1.7 to +2.9) | +0.9 % |
| the same push at a fixed place | +1.9 % | +2.0 % | +0.6 % |

- **Removing the eyes** changes the wind mostly nearby, but after a day a third of the energy of the change lies beyond
  1,500 km from any eye. I expected under a fifth.
- **Why the push fails** was not examined. One mean correction for all storms is the likely suspect.

## Lab storm, tail and modulator (`lab.py`)

Wind at 10 m around the predicted centre. Learned on earlier Januaries. 2013 was read once, after 2012 had been seen.

| step against the one before | January 2012 | January 2013 |
|---|---|---|
| carry the storm along its motion, against "nothing changes" | -20.9 % | -19.4 % |
| add the lab vortex | -1.5 % | -2.2 % |
| add the tail | -0.30 % (-0.51 to -0.12) | -0.37 % (-0.49 to -0.22) |
| *tail behind against tail in front* | -0.18 % (-0.35 to -0.02) | -0.26 % (-0.43 to -0.03) |
| let the real weather set the strengths | -0.68 % | -0.77 % |
| *shuffled weather instead* | +0.04 % | +0.03 % |
| **all of it against a mean error map without physics** | -0.15 % (-0.72 to +0.28) | **-1.11 %** (-1.99 to -0.28) |
| *average radius instead of the true one* | -0.33 % | -0.28 % |
| tell the carried wind about land and sea | not run | -0.8 % |
| *the same with a wrong map* | not run | -0.4 % |

Everything together, land and sea included: 4.0 % better than the carried storm in 2013 (3.6 to 4.4).

**Friction.** Angle at which the air at 10 m crosses inwards, by distance in radii of strongest wind, January 2013 run:

| | 1 to 2 | 2 to 3 | 3 to 4 |
|---|---|---|---|
| sea | 15.0 | 15.0 | 15.7 |
| land | 31.8 | 31.1 | 30.1 |

A constant angle is a logarithmic spiral. Over land, closer than 500 km, the angle is larger still (up to 40 degrees), so
the spiral is not perfect there. **Caution:** ERA5's 10 m wind is itself computed with a friction rule, so part of this
measures the rule. Half of the gain from the land map also appears with a wrong map.

## Expectations

| right | wrong |
|---|---|
| Y0, Y2, Y2c; K1, K2, K7 in 2013 only; F2, F3, F4 | Y1: a third beyond 1,500 km. Y3 and Y3c: the push harms. K3: 1.5 instead of 2 % in 2012. K4: tail 0.3 instead of 0.5 %. K5: true radius worse. K6: 0.7 instead of 1 %. K7: unclear in 2012. F1: 0.8 instead of 3 % |

**Second chance, stated openly:** by the rule of `EXPECT-LAB.md` the lab storm was close to being dropped in 2012. It
passed on a new month with more years to learn from. A third month should decide.

**Mistake on the way:** the first version of `eye.py` did not reproduce its own starting winds (a large constant in the
stream function). It was found on the learning years and corrected before 2012 was read.

## Next

1. The lever is the eye, and the missing piece is a better guess of how **this** eye will change. Feed the lab storm's
   prediction, modulated by the weather, into the model as the held eye, instead of one mean push.
2. A third month for the lab storm against the error map.
3. Compare with a real forecast model.

## Run it

`python3 eye.py DIR` (about 4 minutes, needs the files `storms.py` or `lab.py` leave in DIR), `python3 lab.py DIR`,
`python3 lab.py DIR 2013` (one minute each). NumPy, SciPy, numcodecs.
