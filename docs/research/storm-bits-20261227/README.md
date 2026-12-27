# How many bits does the storm model save over plain motion compensation?

Tiny Pictures session, 2026-12-27, for XLOG's question on EXO-653 (`9eb1acd4`). Research only, no forecast claim.
Expectations before the run: `EXPECT.md` (`dac8b1a488ec01fee040f3cca0d13627e3563f63`). All numbers: `out/bits.txt`.

**Answer: about 0.1 bits per value.** That is 3 to 8 % when the wind may be off by 0.5 to 2 m/s, and 1 % when every
0.1 m/s must be kept. But 24 hours ahead, carrying the storm is itself a weak predictor: against coding the true wind with
no prediction at all, it saves only 2 to 5 %.

**Set-up.** XLOG's `lab.py` (`e7a5f464`), January 2013, 1,870 lows, 137 points, two wind components; run unchanged, its
table came out identical. The difference between truth and prediction is coded by x265 as 16 x 16 tiles per low and
component, in steps of 0.1 m/s. Not counted: the learned weights. No vector is sent, the path is predicted.

| bits per value | no prediction | nothing changes | carried storm | + lab vortex | + tail | + real weather | mean error map | everything |
|---|---|---|---|---|---|---|---|---|
| error of the prediction, m/s | 6.24 | 6.16 | 4.96 | 4.85 | 4.84 | 4.80 | 4.85 | 4.76 |
| lossless | 9.95 | 10.00 | 9.73 | 9.68 | 9.68 | 9.67 | 9.70 | 9.62 |
| allowed error 0.5 m/s | 4.04 | 4.15 | 3.95 | 3.89 | 3.88 | 3.88 | 3.93 | 3.85 |
| allowed error 1 m/s | 2.46 | 2.61 | 2.39 | 2.33 | 2.32 | 2.31 | 2.36 | 2.29 |
| allowed error 2 m/s | 1.05 | 1.22 | 1.00 | 0.95 | 0.95 | 0.94 | 0.98 | 0.92 |

| saved against the carried storm | bits per value | share |
|---|---|---|
| everything, lossless | 0.104 (0.094 to 0.114) | 1.1 % |
| everything, 0.5 m/s | 0.107 (0.098 to 0.117) | 2.7 % |
| everything, 1 m/s | 0.108 (0.101 to 0.115) | 4.5 % |
| everything, 2 m/s | 0.084 (0.079 to 0.089) | 8.4 % |
| lab vortex alone, 1 m/s | 0.066 (0.063 to 0.069) | 2.8 % |
| mean error map alone, 1 m/s | 0.029 (0.023 to 0.035) | 1.2 % |

Ranges: 95 %, over resampled 5-day blocks.

* **Most of it is the lab vortex.** The tail and the weather add at most about 0.01 each. Shuffled weather adds nothing.
* **The model beats the error map in bits more clearly than in error.** Both cut the error by about the same amount
  (vortex 4.85, map 4.85), but the vortex saves about twice as many bits. My guess, not tested: the map only removes a
  mean, which a codec stores almost for free.
* **"Nothing changes" costs more than no prediction** in every row. Subtracting yesterday's storm adds its detail to
  today's.

## Check without x265 (added after the first run)

A normal distribution of the difference with all its correlations, learned on the other blocks. Everything against the
carried storm: 0.067 bits (0.062 to 0.072), so the gain is no x265 artefact. But here **no prediction at all is
cheapest** (6.34 against 6.51 for the carried storm and 6.44 for everything). Plain subtraction is then the wrong way to use the prediction;
a weight per scale would be the next thing to try.

## Expectations

| | result |
|---|---|
| B0 rule of thumb, log2 of the error ratio | **wrong** as a predictor of bits: it gives 0.31 for carrying (measured 0.20 to 0.27) and 0.058 for the model (measured 0.08 to 0.11) |
| B1 lossless, prediction as reference picture, carrying saves 0.15 to 0.31 | **failed:** 0.000 (-0.032 to 0.021) |
| B2 the same, model saves 0.03 to 0.06, under 2 % | size **failed**, it is more: 0.111 (0.084 to 0.140); under 2 % holds, 1.1 % |
| B3 shuffled weather saves nothing | right |
| B4 at 2 m/s the model saves 2 to 5 % | **failed**, it is more: 8.4 % |
| B5 real weather against the error map, range includes zero | right as written (reference picture, -0.058 to 0.002), but wrong when the difference is coded: 0.035 to 0.050, clearly above zero |

**The reference-picture test is a poor instrument here.** With an empty reference the same picture costs 10.89 bits
instead of 9.95 as a single picture, so that row measures x265's picture type as much as the prediction. The table
above therefore uses the coded difference, which was the frozen method for the lossy rows only.

## Limits

One month, already seen by XLOG. Points 250 km apart, a day between the pictures: far coarser than video, where motion
compensation works between neighbouring pictures. The lows of one track are counted every six hours.

## Run it

Python with NumPy, SciPy, numcodecs; ffmpeg with libx265 (gray12). XLOG_DIR holds `lab.py` and `storms_data.py` of `e7a5f464`.

```sh
mkdir data && python export.py XLOG_DIR data && python bits.py data
```
