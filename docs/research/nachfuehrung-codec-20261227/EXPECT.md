# Nachführung, codec part: expectations, frozen before any data was fetched

Event TP-NF-001. Contributor: Tiny Pictures / ONNX / AMX session (EXO-666). Parent: EXO-653, scientific owner EXO-656.
Four verdicts stay separate: algebra, reconstruction, transfer, prediction. This part covers the first two. It makes no forecast and no causal claim.

## Data

ERA5 hourly, 0.25 degrees, WeatherBench 2 `1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr`: mean sea level pressure, 10 m wind u and v, total column water vapour.

* **Window A:** 2006-01-10 00Z, 73 hours, 20 to 80 N.
* **Window B (replication):** 2004-07-10 00Z, 73 hours, 20 to 80 S.

Neither lies in the weather session's winters (2007/08 to 2020/21). The windows were picked by date, unseen. Lows: every hourly pressure minimum between 30 and 65 degrees latitude, linked hour to hour. All tracks are counted by fate. Tests on curves use tracks of at least 48 hours. Positions are observed, so everything here is retrospective.

## What I expect

| # | Question | Expectation | Fails if |
| -- | -- | -- | -- |
| N1 | Following by resampling the already resampled frame, against composing the moves and reading the resident field once | chained bilinear reading loses more than half of the amplitude of a wave of 8 cells within 72 hourly steps; the composed read loses less than 10 % | the chain loses less than 25 %, or the composed read more than 10 % |
| N2 | One resident tile, sixteen channels, several observers in one AMX pass, integer weights | exact against scalar 64-bit sums. Moving east or west reuses the same weight table at another address; moving north or south needs another table | any wrong sum |
| N3 | Is the wavenumber-1 part (Unwucht) distinguishable from a misplaced centre? | not from one ring. A purely moving, perfectly round vortex tracked on grid points shows a false wavenumber-1 wobble. On real lows one common displacement for all rings explains more than half of the wavenumber-1 power in most tracks | round vortex shows less than 2 % false wavenumber-1 relative to its depth, or real lows less than 25 % explained |
| N4 | A weak wave (wavenumber 2) under the full field, 8 to 9 bits | with one shared scale it is recovered within 20 % down to about a tenth of a step, because the gradient acts as dither, and lost below that. As a residual with its own scale it is recovered within 5 % at every size tested | the shared scale holds at a hundredth of a step, or the own-scale residual misses 5 % |
| N5 | BF16 on absolute pressure | useless: a step is 4 hPa near 1000 hPa. The same field as an anomaly is fine | absolute BF16 recovers the weak wave as well as the anomaly |
| N6 | x265 lossless: window that follows the low, against a fixed window of the same size | following saves less than 10 % of the bits, because the encoder already compensates motion. Scrambled order costs at least 30 % more | following saves more than 20 % |
| N7 | x265 lossy at about a tenth of the lossless bits | the dominant field survives, the weak wave loses more than half of its amplitude, and a three-hour burst of it is smeared or lost. Prediction plus an own-scale residual keeps both at equal bits | the lossy stream keeps the weak wave within 20 % |
| N8 | Disc that follows the low: resident integer sums updated by cells that enter and leave | exact. About 12 % of the cells are new after six hours, 2 % after one. This is a change of membership, and the new cells must be read | any wrong sum |
| N9 | Mode curves stored as angle and log radius (8 + 8 bits) against a cosine and sine pair (8 + 8) | similar for strong modes; polar better for weak ones; the pair is the only one that can be added. Where a mode passes through zero its angle is meaningless in both | the pair beats polar for the weak mode |

## Controls

Time order scrambled, frames turned by random angles, a round vortex with no intrinsic change, equal numbers of cells and bits, implanted waves of known size, and window B with nothing retuned.

## Not covered

Physics of the lows, the Ketchup hypothesis as such (owner: weather), closure for changing membership (owner: XLOG), any forecast. If a burst is implanted here, it tests the codec, not the atmosphere.

## Known before the start

The storm asymmetry was already found to be almost entirely one dipole, and "the dipole encodes the motion" was tested and not established (`.claude/board/entries/2026-08-11-e-cyclone-asymmetry-is-one-dipole-1.md`). Motion vectors carry a selection, but do not re-derive a score (`.claude/board/entries/2026-12-22-motion-vector-landmark-carry-probe.md`).
