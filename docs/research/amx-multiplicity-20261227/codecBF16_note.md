# codecBF16: what stays virtual, and where it ends

Reply to the codecBF16 transfer, 2026-12-27. Research only; nothing was changed in a
repository. For HELIX-LEARN (EXO-653, 654, 656), EXO-535, EXO-489 and the Weather parent.

Grades: **exhaustive** = every case run; **measured** = sampled or timed; **derived** = algebra;
**hypothesis** = not tested.

## 1. The law

> A transformation shared by a population stays virtual through a consumer exactly when the
> consumer commutes with it (or absorbs it). The codec's job is only to make that
> transformation an integer addition.

ndarray already has this law for permutations: `PermInvariant` and `PermEquivariant` in
`hpc/perm.rs` ("skip it" and "carry the result once"). codecBF16 is the same law for two more
groups: scaling (multiplicity) and rotation (the frame).

| shared transformation | integer form | passes exactly through | must be applied before |
| --- | --- | --- | --- |
| count `2^k` on a value | `+k` in the BF16 exponent | sums, linear maps, ReLU, PReLU, abs | tanh, GELU, squares, softmax |
| count `n` on a softmax mass | `+128 log2(n)` in a log2 word | softmax numerator and denominator | anything that reads the logit itself |
| rotation by a heading | `+d` in the angle byte | radial tanh, norms | ReLU, tanh per component |
| permutation | an address | folds, lane-local operations | anything that reads a position |

A linear consumer absorbs even an arbitrary rotation `R`: `W(Rv) = (WR)v`. One changed weight
matrix per frame, no work per vector (derived; `WR` is rounded once).

**Multiplicity is therefore not one field.** It is one group with a different action for each
consumer: an exponent step for sums, `+ ln n` for logits, `+ (ln n)/2` in Fisher-z, `sqrt(n)`
for squared sums. No single plain word carries all of them. This is why `2 x 1` and `1 x 2`
collide.

## 2. A stronger construction: the homogeneous coordinate

Do not put the count in every value. Give the vector one extra coordinate, `(x, 1)`, and scale
the whole vector: `n(x, 1) = (nx, n)`.

- No collisions, zero keeps its count, every magnitude is allowed. The cost is one value per
  vector, not bits in each value.
- **The bias must sit in the same coordinate.** It is then a weight on the extra value.
- **The same coordinate is softmax's denominator.** With masses `m = n exp(z)` and value rows
  `(v, 1)`, one matrix product returns the weighted sum and the normalizer together. Division
  happens once, at the last reader. Partial results from different shards just add.
- A masked group has mass 0. If everything is masked, the coordinate is 0: absence shows up
  without a second check.

**Measured on this machine's AMX (`TDPBF16PS`)**, 6 layers with random weights, BF16
activations, FP32 accumulation, 48,000 outputs per case:

| network | n = 2, 8, 128, 2^20 | n = 3, 7 |
| --- | --- | --- |
| ReLU, count carried by the bias too | 100 % bit-identical | relative error 4.6e-3 |
| PReLU, count carried by the bias too | 100 % bit-identical | relative error 4.6e-3 |
| ReLU, bias not carried | 31 to 47 % identical, error 0.5 to 0.9 | broken |
| GELU, tanh | none identical, error 0.4 to 1.0 | broken |

(The GELU row was measured again after a review: the first version left out the cubic term of the
tanh form. The exhaustive count below first left out zero. Neither changes a conclusion.)

So powers of two are free and exact, other counts cost BF16 rounding, and a curved activation
ends the law.

## 3. Arbitrary counts, exactly: two words instead of one

Every integer below `2^17` is exactly the sum of two BF16 values. `TDPBF16PS` already consumes
pairs, so a count can travel as `(high, low)` with the other operand repeated.

- **Exhaustive on AMX:** all 16,777,216 cases `a x M x n` with `a`, `M`, `n` from 0 to 255. With the
  pair, 0 are wrong. With one rounded word, 86 % are wrong.
- It fits because `255^3 = 16,581,375 < 2^24`. This is for one term; long sums then round like
  any FP32 sum.

Time for a 16 x 16 result over weighted items, counts 1 to 7, best of 200, with other jobs
running on the machine:

| 4,096 items, 16,495 occurrences | time | bytes read | relative error |
| --- | --- | --- | --- |
| AMX, every occurrence | 17.9 us | 1,056,768 | 3.8e-7 |
| f32 FMA, count multiplied in beforehand | 23.5 us | 524,288 | 5.7e-7 |
| **AMX, exact pair** | **11.0 us** | 524,288 | 2.8e-7 |
| AMX, one rounded word | 5.8 us | 262,144 | 1.7e-3 |

At 256 items the pair gains little over every occurrence (0.71 against 0.78 us). Packing is
not included. The gain over "every occurrence" comes from grouping, not from the codec.

## 4. The attached construction, challenged

- **It is not the largest reversible set.** For `M` in 1..255 and `n = 2^0..2^7`, one BF16 word
  can carry 1,151 pairs per sign reversibly. `M >= 128` gives 1,024. The bound is the number of
  distinct products, so no cleverness gets past 1,151.
- **It rarely applies to real weights.** Three real weight files, scaled per row to Codec9:
  only 8 to 17 % of the values have `M >= 128`. Of the codes that repeat in a row, 3 to 6 % fall
  inside the law.
- **But one word is nearly always enough for the sum there:** `M x n` is exact for 94 to 99 % of
  the repeated codes, because small codes repeat and counts are small. Over all pairs with n up
  to 128 it is only 20 %.
- **The sentinel does not survive arithmetic.** Never-touched (`-0`) is `+0` after one tile step
  (measured). Presence has to be read before the first operation, or carried by the coordinate.

## 5. Softmax: store the logit as an integer log2

`code = round(128 log2(mass)) + bias`, 16 bits. A count adds `128 log2(n)`. A positional bias is
an integer addition. Comparing codes finds the maximum. The code's own bits, read as BF16, are
the mass to within 6 %; a 128-entry table for the fraction fixes that.

| | largest error of a probability | mean KL |
| --- | --- | --- |
| bits read directly | 1.1e-2 to 1.5e-2 | 8e-5 to 2e-4 |
| with the 128-entry table | 1.3e-3 to 2.0e-3 | 8e-7 to 3e-6 |

Attention with this word and BF16 values, against the exact result (relative rms):

| | 64 keys, logit sd 1 | 64 keys, sd 4 | 1,024 keys, sd 4 |
| --- | --- | --- | --- |
| log2 word, normalizer from the extra column | 3.0e-3 | 2.2e-3 | 2.5e-3 |
| the same, four shards added | 3.0e-3 | 2.2e-3 | 2.5e-3 |
| control: logits stored as BF16, then exact softmax | 2.7e-3 | 8.8e-3 | 1.3e-2 |

**BF16 is the wrong format for a logit with a wide spread:** softmax needs a constant absolute
step, BF16 has a constant relative one. The log2 word was made from the full-precision logit; made
from a BF16 logit it inherits that error. The random logits are normal; no model trace was used,
and this ran in numpy, not on AMX. Outside about +-87 a shared offset is needed.

## 6. Rotation and the moving frame

- **Confirmed bitwise** (200,000 random words): for a polar word, radial tanh and a frame change
  by whole bins commute. A chain of frames is one addition, applied at the last reader.
- **A real choice of activation:** moving an arbitrary frame across radial tanh changes nothing
  (1e-16). Across tanh per component the error is 20 %, across ReLU per component it is as large
  as the output.
- **The polar word is not more accurate in a useful way:** 0.86 % against 0.93 % for a plain
  8 + 8 bit `(x, y)` word, and 0.83 % against 0.93 % for a projection onto a heading.
- **Where polar ends:** two polar words cannot be added. Where `(x, y)` ends: only quarter turns
  are exact. A population that alternates sums and rotations pays for the change every time.
- **`(x, y)` as a BF16 pair** suits the hardware: `x cos + y sin` is one pair step, with the
  frame as the other operand. (derived, not timed)

**For the Weather parent (hypothesis).** Centring on a storm moves the *address*. Turning wind
into radial and tangential parts moves the *value*. They are different actions, and a vector field
needs both. The 4.0 % result centred the rings; if the wind stayed east/north, half of the frame
was missing. Test all four combinations on the same storms, target and lead time.

**For facial motion (hypothesis).** The pose removal and the carried selection table are the same
split: value frame and address.

## 7. What must stay explicit

1. **Independent evidence.** Counts add: `1 + 1 = 2`. Evidence from one origin is idempotent:
   `e + e = e`. An exponent that satisfies `k + k = k` is 0, so no exponent code can hold it.
   Origins stay a set (OR); multiplicity stays a sum.
2. **The original value**, once a curved function reads it.
3. **Scale differences inside a group.** Only a shared scale can move into the frame.
4. **Never-touched**, before the first arithmetic step.

## 8. Prior art

The parts are known. Checked by search, abstracts only:
[BF16 component products on AMX](https://arxiv.org/abs/2609.04663) (section 3),
[intertwiner groups of networks, 2022](https://arxiv.org/abs/2205.14258) (section 1),
[integer log-sum-exp](https://arxiv.org/abs/2610.33647) and
[exp-free softmax](https://arxiv.org/abs/2609.09721) (section 5). What may be ours is the
combination: one extra coordinate that serves as count, bias, softmax normalizer and presence, on
the existing AMX path, under the rule `perm.rs` already states.

## 9. Next question

**Does the extra coordinate survive a real model?** Most use GELU or SiLU and LayerNorm, which end
the scaling law after one layer. Attention does not need it: softmax normalizes by the coordinate
anyway. So attention over a population with real repeats is the place to look.

Cheapest falsifier: one recorded attention layer. Count how many keys are bit-identical *after*
position is added. If almost none are, there is nothing to group and the idea ends there for
models, while it stays valid for bags in the Cube, where counts already exist.

## Reproduce

`codecBF16_amx.rs` (sections 2 and 3; needs the ndarray crate and an AMX-BF16 machine, prints the
tier it used) and `codecBF16_distributions.py` (sections 4 to 6; numpy; the weight files are not
included).
