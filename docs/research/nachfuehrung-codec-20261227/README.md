# Nachführung, the codec part (TP-NF-001, and test N5 of NF-CR-001)

Contributor: Tiny Pictures / ONNX / AMX session (EXO-666). Parent: EXO-653. Protocol and verdict: Claude Research (EXO-656).
Research only: no production code, no new format, no forecast.

**In short**

* One stored tile can serve several moving observers without a copy, exactly. Whole cells east or west are only another address. North or south needs another weight table.
* Entering content is new data, in x265 as well as here. No address supplies it.
* Test N5 passes in BF16 once the large constant is removed, and in an own lane. In a shared lane the storm's own wave of the same shape is about eight times as large as the weak one, so only the own lane keeps it readable as a separate signal.
* Lossy x265 is a much better opponent than I expected. At a tenth of the lossless bits it keeps a weak wave whole.
* What is called Unwucht (wavenumber 1) in a tracked low looks mostly like a pressure slope across the whole low, less like a misplaced centre. Close to the centre the two are hard to tell apart.

## Status of the runs

* `EXPECT.md` (`10c3769158544f74f2a6eb995d51796632885dbc`) was committed before any data was fetched. Its runs N1 to N9 started before I had read NF-CR-001, so they are **exploratory** under that protocol. Its numbers are not the protocol's numbers.
* `EXPECT-N5.md` (`1dbbb5559132d1a5d88b89db8e828129081509f2`) was committed before the code for test N5 was written.
* Looked at afterwards, not frozen: `e_slope.py`, the smaller x265 sizes (1/40 and 1/100), the size of the storm's own wave, the centre error under x265.

## Data

ERA5 hourly, 0.25 degrees, 73 hours. Window A from 2006-01-10, north. Window B from 2004-07-10, south, nothing retuned. All lows between 30 and 65 degrees: 1,259 tracks in A and 301 in B, of which 21 and 5 last at least 48 hours. Many of the 21 in A barely move. Data is fetched by `fetch.py` and not stored here.

## Test N5 of NF-CR-001: a weak channel at 1 % of the dominant one

Weak wave 0.29 to 0.60 hPa, ten tracks, hourly BF16 tiles, a moving observer, sums by `TDPBF16PS`. Error in % of the weak amplitude, mean over tracks (worst track). Limit 10.

| Where the weak wave is stored | one hour | left when absent | size over the track | turning speed | sum kept in BF16 |
| -- | -- | -- | -- | -- | -- |
| in absolute pressure | 98 (380) | 97 (366) | 25 (112) | 17 (75) | 24 (109) |
| in pressure minus 1013 hPa | 0.5 (0.8) | 0.5 (0.8) | 0.1 (0.1) | 0.0 (0.0) | 1.1 (2.0) |
| in the difference to the last hour | 0.03 (0.04) | 0.03 (0.04) | 0.0 (0.0) | 0.0 (0.0) | 0.6 (1.1) |
| in the remainder after a round vortex and a slope | 0.1 (0.2) | 0.1 (0.2) | 0.0 (0.0) | 0.0 (0.0) | 0.9 (2.0) |
| in its own lane | 0.01 (0.01) | 0.0 (0.0) | 0.0 (0.0) | 0.0 (0.0) | 2.1 (3.6) |

* **Own lane:** no bit of its reading changes when the other fifteen lanes are filled.
* **Strongest counterexample:** these errors are measured against the known field without the wave. The storm has a wave of the same shape itself, 7.9 times as large in the median and up to 16.8 times. In a shared lane both are one number. Arithmetic keeps the weak signal, but nobody can pick it out. In the hour-to-hour difference both have about the same size (1.1), but that is flattering: my previous hour did not contain the weak wave. A real one would, and most of the wave would cancel too.
* **Leakage through the frame:** a perfectly round vortex with a slope, no wave at all, reads as a wave of 0.01 % of the weak amplitude with the exact centre, 0.6 % half a cell off, 9 % (worst 16 %) half a degree off, and 36 % (63 %) one degree off.
* **Centre found in the rounded field:** pressure minus 1013 is 3.9 km off in the median, 42 km at the 95th percentile, and about 900 km once, where the search landed on another low. Absolute pressure: 87 km in the median.
* **Failed expectations:** I expected sums rounded to BF16 after every step to break 10 %. They stay under 4 %, over at most 72 steps. I expected half a degree to break 10 %; the median does not.
* **Not shown:** the large cancelling sums that lost 18 % in the weather session. My weights sit on the moving centre, so such sums do not arise. That is avoiding the problem, not repairing it.

## The nine exploratory questions

| # | Result | Against the expectation |
| -- | -- | -- |
| N1 resample again and again, or compose the moves | an 8-cell wave keeps 8 % (A) and 2 % (B) after 72 linear resamplings; read once from the resident field it keeps 93 %, worst case 86 % | mostly as expected; **the 10 % limit fails** in the worst case. Counterexample: cubic resampling keeps 95 to 98 % even in the chain, and whole-cell moves lose nothing |
| N2 one tile, several observers | 27,392 sums for 4 observers and 4 functions over 16 channels, none wrong. 1, 3, 7 and 50 cells east by address alone, none wrong. One cell south: another table. One pass 4.6 µs, one pass per observer 12.0 µs, same process | as expected |
| N3 wavenumber 1 against a misplaced centre | a round vortex tracked on grid points shows at most 1.7 % false wobble, none with a fractional centre. On real lows one displacement explains 18 % (A) and 24 % (B) in the median | **failed twice**. Afterwards: one uniform slope explains 88 and 91 % over rings 1 to 10 degrees. Close to the centre (1 to 4 degrees, every ring counted equally) a displacement explains 48 and 67 %, a slope 77 and 80 % |
| N4 weak wave at 8 bits | shared scale: 10 to 11 % error at a tenth of a step, 37 to 38 % at a hundredth. Difference to the last hour: under 5 % down to a tenth, 12 to 20 % at a hundredth | shared scale as expected; **the difference misses 5 %** at the smallest sizes |
| N5 BF16 of absolute pressure | 12 % error even at three steps in B, 58 % in A; minus 1013 it behaves like the 8-bit scale | as expected |
| N6 lossless x265 | following the low costs 2.7 % (A) and 2.3 % (B) **more** than a fixed window. Scrambled hours cost 23 and 27 % more | following as expected, it even loses; **scrambling costs less than the 30 % I expected** |
| N7 lossy x265 | see below | **failed** |
| N8 a disc that follows the low | 5,080 sums, none wrong. New cells after 6 hours 13 % (A) and 21 % (B). But 66 and 78 % of the cells that stay change their 8-bit value within an hour | exact as expected; B moves faster than expected. Counterexample: updating only the rim is right for a frozen field alone |
| N9 storing mode curves | angle and log radius: 1.2 % for every mode. Cosine and sine with one scale: 0.7 to 0.9 % for mode 1, 6 to 12 % for mode 5. With one scale per mode: 0.5 to 1.1 % | **failed as stated**: with its own scale the pair is better in the median for weak modes too; angle and radius are better in the worst hundredth (2 % against 3 to 10 %) |

**Following itself:** the pressure on rings around the low changes less from hour to hour than on fixed rings in 5 of 5 tracks of B, but only in 4 of 21 in A. Weak lows that hardly move have a jumping minimum, and following it adds change.

**N7, a wave of 0.3 hPa in lossy x265** (kept share of its size; mean over five lows, A and B)

| Bits against lossless | wave with 2 crests, always | same, 3-hour bursts | wave with 5 crests, always |
| -- | -- | -- | -- |
| 1/10 allowed, 0.06 to 0.09 used (frozen) | 1.00, 1.00 | 0.99, 1.00 | 0.99, 0.99 |
| 1/40 (added later) | 0.97, 0.98 | 0.92, 0.93 | 0.82, 0.84 |
| 1/100 (added later) | 0.83, 0.83 | 0.78, 0.64 | 0.41, 0.32 |

At 1/10 the encoder stood at the best quality number I allowed (crf −10) and did not use the whole budget. Replacing part of the bits by 28 mode numbers an hour helps at 1/100 for the wave that is in the mode list (0.94, 0.89) and ruins the one that is not (0.07, 0.00), while the field error grows from 0.45 to 2.1 hPa (A). The mode list wins only for shapes chosen in advance.

**Not equal bits at 1/100:** the arm with mode numbers used 3 to 5 % (A) and 14 to 16 % (B) more bits than x265 alone. The mode numbers leave x265 about 15 bytes a frame, and at its last quality number (crf 51) it still needs about 19. So the gain at 1/100 is not shown at equal bits, least of all in B. At 1/40 the means of both arms agree within 2 %, single lows only within 4 %. With only the lows within 2 % (3 to 5 of 5) the picture is the same: two crests 0.92 to 0.99 for x265 alone against 0.98 to 0.99 with modes, five crests 0.78 to 0.85 against 0.72 to 0.73. At 1/10 neither arm fills the budget, and the mode arm used 4 to 5 % (A) and 11 % (B) more.

**Centre found in the coded field**, median / 95th percentile, km: 8 bits 6 / 50; x265 at 1/10 7 / 32, at 1/40 15 / 55, at 1/100 26 / 138.

## Two answers added on request (exploratory, nothing frozen)

**XLOG's formula** (`e_formula.py`). A slope `g` across a low also moves its minimum, so wavenumber 1 should be `g (r - f'(r)/k)` with the curvature `k` at the centre. One vector per hour for each model, share of the power explained, rings every 0.25 degrees, `k` from half a degree:

| | 0.25 to 1 degree | 1 to 3 | 3 to 8 |
| -- | -- | -- | -- |
| made-up round lows: slope / formula | 0.85 / 1.00 | 0.88 / 1.00 | 0.96 / 1.00 |
| A, 21 lows: slope / formula | 0.92 / 0.92 | 0.88 / 0.87 | 0.93 / 0.93 |
| B, 5 lows: slope / formula | 0.95 / 0.88 | 0.94 / 0.89 | 0.93 / 0.93 |

The control shows that the test can tell them apart. On these real lows the plain slope does as well or better. The formula assumes a round low; these are not.

**Rounding in a chain of moves** (`e_chain.py`). A wave of 16 cells, 1 % of the field beside it, moved 72 times along the real tracks, BF16 after every move. Seven of the ten tracks are shorter; their moves are repeated from the start to reach 72. Error per cell in % of the wave, median (worst) of ten tracks, against the same moves in FP64:

| cubic resampling | own lane | shared lane |
| -- | -- | -- |
| rounded after each of 72 moves | 0.7 (1.8) | 57 (81) |
| moves composed, read and rounded once | 0.2 (0.2) | 16 (17) |

FP32 stays under 0.002 % everywhere. Linear resampling loses 84 % of this wave in any number format. In a shared lane even one reading misses 10 % per cell; the readings of test N5 are better only because they average over thousands of cells.

## Answers to the codec questions

* **Which codec operation is "one tile, many observers"?** Motion compensation: one decoded reference picture, many blocks, each reading it through its own vector, nobody writing it.
* **What does a codec do with content that enters?** It codes it as intra or residual. A vector pointing outside the reference reads repeated edge samples, which are filler.
* **Is the observer's path separate from the field's own change?** As addressing, yes, and exactly. As a saving, no: x265 already finds the motion itself.
* **Is orthogonality given by sixteen lanes?** Lanes never mix, shown bit for bit. Modes read from one lane do mix, by a wrong centre and by the storm's own waves.

## Corrected on 2026-12-29

Found in review. No conclusion changed, apart from the limit on N7 above.

* Centre errors in test N5 counted a longitude cell as long as a latitude cell. All of them get smaller.
* The wave in N7 ignored the shrinking of longitude in its offset below one cell. All ten lows were run again.
* The read-once row of `e_chain.py` was compared with the analytic wave instead of the unrounded reading. The largest change is 0.227 to 0.231 %.
* Only the following window of N6 was decoded and compared, not all six versions.
* N1 also repeats the moves of tracks shorter than 73 hours.
* The clamp on longitude and the edge of the latitude band never acted on the lows used. Both are now errors instead of silent changes.

## Four verdicts

* **Algebra:** exact for the integer readings (N2, N8).
* **Reconstruction:** N5 of NF-CR-001 meets its numbers for all placements except absolute pressure, with the limit above. The parent session decides.
* **Transfer:** window B repeats window A in direction everywhere except for following itself. Nothing was fitted, so this is no transfer test.
* **Prediction:** nothing tested. The failed forecasting criterion stays failed.

## Reproduce

Python with NumPy, SciPy, numcodecs; ffmpeg with libx265 (gray12); a CPU with AMX.

```sh
mkdir data && python fetch.py && python e_tracks.py && python e_moves.py && python e_slope.py && python e_bits.py
python amx_data.py && gcc -O3 -march=sapphirerapids amx.c -o amx -lm && ./amx data/amx.bin time
for w in A B; do for n in 0 1 2 3 4; do python e_video.py $w $n; done; done > video.json && python e_video_sum.py < video.json
gcc -O3 -march=sapphirerapids -shared -fPIC bf.c -o bf.so && python e_weak.py
for w in A B; do for n in 0 1 2 3 4; do python e_centre.py $w $n; done; done          # prints km per hour; out/centre.txt is the summary
python e_formula.py && python e_chain.py
```

## Open

* Can a shared lane be read when the storm's own wave turns at another speed? Not tried.
* Wavenumber 1 as a slope of the surroundings: does the slope follow the wind that carries the low? For the weather session. "The dipole encodes the motion" was tested before and not established.
* A disc whose weights move with it, updated from the rim only: not possible here, because the weights of all cells change. XLOG's block sums are the route for that.
