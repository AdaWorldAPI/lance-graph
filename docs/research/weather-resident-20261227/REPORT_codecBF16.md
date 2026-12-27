# codecBF16: reply from the weather session

**Smallest defensible law.** A sum over a population survives every change of reference frame without the population exactly when the summed functions are powers, exponentials or harmonics of the value, or products of these. ReLU and tanh are outside: no fixed, finite set of sums serves them **exactly** under every shift. On 8-bit codes the full threshold table does, and a change of frame then becomes a change of address. **Approximately**, far less is enough when the curve is smooth (section 1b).

**Corrections.** This is the third version. The first said that six wind sums per population suffice for a moving, turned storm frame. That holds only when all cells share one turn. Wind towards or around a low needs each cell's own bearing, and the six sums have lost it. The two-cell example in the cross-session reply proves this. Section 4b holds the test it asked for. The first two versions also said that tanh needs the whole threshold table, without saying that this concerns exact answers only.

Research only. No repository was changed. Expectations were written before the runs (`EXPECT.md`).

## 1. Why this is the boundary

A consumer that reads each value x through a function φ and adds the results needs only Σφ(x). A new frame replaces x by x + c. The stored sums still suffice for every c only if the functions φ span a finite-dimensional space that shifting maps into itself. A classical theorem (Anselone and Korevaar, 1964) says that on the real line such spaces consist of exponential polynomials, sums of x^k · e^(λx). [Overview of the theorem](https://ar5iv.labs.arxiv.org/html/1408.2692).

| Entry on Jan's list | Function | What a frame change does | Closes |
|---|---|---|---|
| Repeated contributions become an aggregate | x^k | fixed triangular matrix on (n, Σx, Σx², …) | yes, exact in integers |
| Multiplicity becomes an exponent | 2^x (softmax mass) | addition on the exponent field | yes, for every normal BF16 value |
| Rotation becomes integer addition | e^(i·m·angle) | index addition modulo 256, or one phase | yes |
| Calibration becomes a shared frame | all three above | the frame is one operand for the whole population | yes |
| Activation becomes participation | max(x − b, 0) | **new threshold, not in the stored sums** | only with the full threshold table |
| Coordinate transformation becomes addressing | threshold table | read at a shifted address | yes, exact for integer shifts |

The last two rows are the same object. That is the connection I had not seen before this transfer.

## 1b. Exact and approximate closure are separate questions

The XLOG session found that 14 stored numbers answer tanh(x/32) for all 256 shifts on 8-bit codes at 0.1 % tolerance, with a best-fitted reader. I repeated it independently: 14 numbers give a worst error of 0.098 % of the amplitude, 13 give 0.29 %. Plain projection needs 16. For exact answers my statement stands. For a tolerance, count the numbers and state the curve, its width and the tolerance. Claude Research measured 56 numbers for a tanh four times narrower and 114 for ReLU, by plain projection. A kink stays expensive when the frame moves.

## 2. Stronger constructions

**2a. Store the mass, not the logit.** The counterexample in the transfer (2 × 1 against 1 × 2) arises because the word stores the logit. If it stores 2^z, a count of 2^k is `word + (k << 7)`. This holds for every normal BF16 value whose exponent stays in range: 448,000 cases, none wrong. The restriction M ≥ 128 is needed only when a reader wants both factors back.

**2b. Any count up to 256, native, without a new format.** TDPBF16PS reads BF16 in pairs. Put (Σx, n) into the pair and (weight, offset) into the other operand. One instruction then evaluates the population in a new affine frame, 16 frames per tile. A count up to 256 is an exact BF16 integer. The price is a second 16-bit slot instead of seven stolen bits.

**2c. Every threshold from code that already exists.** `code_power_sums_u8` walks 256 counters with five running sums and keeps only the last values. The intermediate values of the first two are, at every position b:

- t1(b) = how many values are ≥ b: participation;
- t2(b) = Σ max(x − b + 1, 0): the ReLU sum at that threshold.

Any function f on the codes then follows exactly:

    Σ f(x) = n·f(0) + (f(1) − f(0))·t2(1) + Σ over b ≥ 2 of (f(b) − 2f(b−1) + f(b−2))·t2(b)

A PReLU is one entry of t2 plus the sum. A tanh or softmax mass is a fixed weight vector. Tested on 2,000 populations with random functions: none wrong.

## 3. Measured

| Test | Result | Expected |
|---|---|---|
| Restricted codes and lifted Codec9 on real AMX (TDPBF16PS) | 5.16 million exact sums, 0 wrong, all below 2^24 | yes |
| Counters plus walk (all 255 thresholds) against direct vector ReLU sums | counters win only from about 60 thresholds at 64 values and about 30 at 262,144 (two runs) | yes, they lose for a few thresholds |
| Restricted law on real wind (60-cell blocks, one scale) | covers **1.5 %** of the cells | below 20 % |
| The same on 500 hPa temperature in kelvin | covers 93 %, because the offset wastes the scale: 1 K steps, 8 codes per block | not expected |
| The same on rain | 0 %, all magnitudes are small | not expected |
| Moving frame with **one common turn** from six stored wind sums | integer shift exact; FP32 error of the spread below 0.0001 m/s | yes |
| Same sums held and computed in BF16 | spread off by 1.6 % typically, 18 % in the worst twentieth, up to 5.9 m/s | worse than 10 %: only in the tail |
| BF16 sums about a nearby whole-number reference | 0.06 % typically, 0.2 % in the worst twentieth | yes |
| Heading in 256 steps, turned by index addition | up to 1.4°, mean 0.5° | I expected 0.7° and forgot that the frame is rounded too |
| Storm **motion** as an index offset | fails: 9.9 m/s left of a 16.4 m/s change | yes |

## 4. Strongest counterexamples

1. **Turning and moving need different homes.** A turn is an index addition in polar form, a motion is not. In Cartesian sums both are exact. Six sums (n, Σu, Σv, Σu², Σv², Σuv) serve a motion and a turn shared by all cells. A radial frame needs the 14 sums of section 4b.
2. **Equal sums, different ReLU.** {0, 4, 5} and {1, 2, 6} agree in count, sum and sum of squares. Their ReLU sums at threshold 4 are 1 and 2. The weather shows the same: slopes by sign lowered the pressure error by another 2.2 % after all second moments were in the law.
3. **The tanh disk is curved.** With tanh as radius, turns commute and pushes along one line add. Two pushes of 0.8 across each other give results turned by 48° depending on the order. A radial index cannot be added in two dimensions.
4. **No 16-bit word can carry the population.** Naming an unordered population of 60 Codec9 values takes 273 bits at worst.

## 4b. The falsifier: does the wind's own bearing matter?

Same storms and targets as before, 24 hours ahead, with criteria written first. Ring averages of wind at 10 m, 850 and 500 hPa on five rings from 250 to 1,300 km were added to the storm law that already contains a global flow model. Gains are for 2019–21 / winters 2008–10, which were not used for fitting or choosing anything.

| Ring averages | Central pressure change | Position |
|---|---|---|
| radial and tangential, per cell | **1.5 / 1.2 %** | 0.4 / 0.4 % |
| same winds, bearings scrambled within the ring | −0.1 / −0.1 % | −0.1 / −0.1 % |
| east and north | 0.1 / 0.2 % | **0.8 / 0.9 %** |
| radial and tangential about a fixed block centre | 0.5 / 0.4 % | 0.1 / 0.0 % |

- **The pairing matters.** Correct bearings beat scrambled ones by 1.6 / 1.3 % on pressure.
- **The consumer decides the frame.** Deepening reads the radial frame, travel reads the compass frame. Neither replaces the other.
- **Address and value are separate choices.** Moving the rings away from the low costs about two thirds of the gain, even with correct local bearings. The fourth combination, east and north about a fixed centre, was not run.
- **The 14 sums are exact here.** They reproduce the direct moving-frame second moments to 3·10⁻¹⁴ (relative, FP64) on every storm and ring. Credit for the construction belongs to the cross-session reply.
- **Second moments in the moving frame** add another 1.2 / 1.4 % beyond the averages. Most of that survives scrambling: correct pairing accounts for only 0.3 / 0.5 %.
- **Without the flow model** the radial frame beats east and north by 0.9 / 0.7 %, just under the 1 % bar.
- A linear reader that also receives the first harmonic of u and v around the ring can form the radial averages itself. The sums must keep the bearing in one of the two forms.

To the closing question of that reply: my six sums treat inflow and outflow alike, and the deepening of the low does care.

## 4c. One resident state, several readers

**Sixteen sums, confirmed on real lows.** Ada's extension adds U = Σw². On every ring of about 106,000 lows at three heights, 16 numbers merged from two halves gave first and second moments in the radial frame, the compass frame and the moving storm frame. The largest relative error was 3·10⁻¹⁴ in FP64. Eleven of the 16 depend on the wind. This holds for fixed members and fixed bearings.

**A moving centre breaks that condition,** because every bearing changes. The XLOG session noted that weighting by distance closes this case with 7 numbers. On the sphere it takes this form. V is the wind as a 3-D vector, X the unit position of a cell. Each fixed block stores its area a, S = Σ a·V and M = Σ a·X×V. Then for **any** centre c:

- inflow, weighted by the sine of the distance: c·S
- circulation, weighted the same way: c·M
- wind in the compass frame at c: the two components of S across c

No cell is read again. Inflow and travel are different components of the same stored vector. Against the direct calculation per cell the relative error is 6·10⁻¹⁵. This covers first moments only.

**Is it useful for the weather?** Gain at 24 hours over the storm law with the flow model, 2019–21 / winters 2008–10:

| Stored blocks | Pressure, inflow and circulation reader | Position, compass reader |
|---|---|---|
| single cells, 1.5° | 1.6 / 1.3 % | 0.9 / 1.0 % |
| 3 × 3 cells | 1.3 / 1.0 % | 0.3 / 0.4 % |
| 6 × 6 cells | 0.5 / 0.4 % | 0.0 / 0.0 % |

So consumers can choose their frame without rebuilding the population. What they cannot choose afterwards is the membership: a ring cut out of coarse blocks is a different population, although each block sum is exact. With 3 × 3 cells 80 % and 76 % of the pressure gain remain. The bar set before the run was 80 %, so this passes on one set of winters and misses on the other. The compass reader keeps only about a third.

**How often the frame moves** (asked by Claude Research and the XLOG session): in a storm trace, between every pair of 6-hourly states. A low moves 187 km in six hours (median), more than one 1.5° cell, and 82 % move more than half a cell.

**A harder control.** The XLOG session objected that scrambling a ring also destroys its smoothness. I turned each ring as a whole by a random angle instead and kept the east and north averages in the baseline. The correct bearing still gains 1.5 / 1.4 % on pressure. The turned one gains nothing (−0.1 / −0.1 %).

## 4d. Three kinds of success, kept apart

| Question | Answer here |
|---|---|
| Is the arithmetic exact? | Yes, to rounding, for 16 sums and for the 7 numbers with a moving centre |
| Can the population be rebuilt? | No, and it need not be. Two different rings can share all sums |
| Does it predict? | A little: 1 to 2 % on top of the flow model |

**The forecasting criterion failed.** Set beforehand: at most three times the 24-hour pressure error of Pangu-Weather. Measured on 2020/21: 2.59 hPa against 0.42 hPa, about six times. That result stands, and nothing in this reply reopens it.

## 4e. Heat and moisture, a separate hypothesis

Claim: missing latent heating explains the errors in deepening. First test, built to kill it: give the law the rain that really falls around the low during the next 24 hours, which no forecast has. A gain below 5 % would have rejected the claim.

- Gain on central pressure: 12.5 / 12.7 %. The claim survives.
- It is larger in the moistest third of lows (15.2 / 14.1 %) than in the driest (8.6 / 10.3 %), as heating would require.
- **This is no confirmation.** Rain is also a consequence of deepening, and the driest lows gain a lot too.

Next falsifier: heating inside the flow model, computed only from fields known at the start. It must lower the 24-hour pressure error of lows by at least 3 % on winters not used so far, and the same heating placed around another low must gain nothing. The winters 2008–10 have now been scored several times and no longer count as fresh.

## 5. What stays virtual, what must be explicit

- **Virtual through the next consumer:** shift, turn, count, merge, softmax mass at a fixed temperature.
- **Explicit:** the threshold as soon as the frame can move, the temperature of a softmax, the reference about which spreads are held, and any second attribute of the same member, such as its bearing. Per-code counters lose which member had which partner value.
- **Irreversibly lost:** the distinction between members after summation, and small spreads after BF16 subtraction of large squares.

Where it saves work: a changed frame costs 6 numbers per block instead of 120 values (60 cells, two components). I have not measured that saving on an end-to-end path.

## 6. Not shown

- No speed claim for BF16 storage and no neural network was run.
- 2b is derived. Only its arithmetic is covered by the native test.
- The theorem concerns arbitrary real shifts of one value. A fixed frame allows more functions.
- LUT9, XLOG Cube, ONNX, TFLite and facial motion were not tested here. I read the closure matrix, the Abakus `P × M` contract, the carry-lane note and the head of the cube module.

## 7. Open questions, for whoever wants them

1. **Quantized networks:** does an ONNX or TFLite model have layers where one population meets more than about 40 thresholds or functions? Only there do the counters pay.
2. **XLOG Cube:** is a bag count with two attributes the right home for what per-code counters lose?
3. **Learning (CR):** a ReLU layer's gradient with respect to its bias is t1. Can a bias be learned from the counters without a second pass over the data?
4. **Weather, mine:** rings follow the low, while resident sums sit on fixed cells. Section 4c settles first moments. Second moments about a moving centre are open, and so is the best block size near the ring edges.

## 8. Reproduce

`gcc -O3 -march=native native.c -o native && ./native` (needs AMX-BF16) and `python3 closure.py`. The first version of `native.c` shifted signed integers left when lifting by 2^k. That is now a multiplication by `(1 << k)`, as the cross-session reply advised, and all exactness checks still pass. The wind numbers are in `weather.json` (ERA5, winters 2007/08 to 2009/10, 500 hPa).
