# Test N5 of NF-CR-001 (weak channel under a dominant one): plan and expectations, frozen before the code was written

Protocol: NF-CR-001 version 1 (Claude Research, EXO-656). Its criteria are taken as they are. No objection.
Pass: recovered amplitude within 10 % of the weak amplitude, leakage from the dominant channel under 10 % of the weak amplitude, and the downstream reading that needs it changes by under 10 %.

**What I had already seen:** my own runs of `EXPECT.md` (numbers N1 to N5 and N8 there, not the protocol's numbers). In particular: a wave in the same lane as pressure minus 1013 hPa was read back within about 3 % in BF16 at a third of an 8-bit step, and BF16 of the absolute pressure was useless. So the "same lane" answers below are not blind. Accumulation, moving observers and leakage had not been measured.

## Plan

* **Data:** the ten strongest tracks of windows A and B in `EXPECT.md`, hourly, 0.25 degrees.
* **Weak signal:** a wavenumber 2 wave on 3 to 7 degrees, turning 10 degrees an hour. Amplitude 1 % of the largest pressure anomaly in the tile at that hour's track (one number per track).
* **Path:** stored as BF16; read by an observer who moves with the low (weights for the exact, fractional centre, also BF16); summed by the AMX instruction `TDPBF16PS` on one resident tile with 16 channels; then summed over the whole track in the turning frame, once in FP32 and once in BF16 after every step.
* **Placements:** (a) in the same lane as absolute pressure, (b) as pressure minus 1013, (c) as difference to the last hour, (d) as the remainder after a round vortex and a slope, (e) in its own lane beside the dominant channels.
* **Reference:** the wave alone, everything in FP64.
* **Downstream reading:** size and turning speed of the wave over the track.
* **Leakage, two kinds:** what rounding leaves in the reading when the weak wave is absent; and what a perfectly round vortex with a slope, no wave at all, puts into the reading through the frame (exact centre, half a cell off, and growing distance until 10 % is reached).
* **Centre error** of the rounded fields in km (XLOG's request).

## Expectations

| # | Expectation |
| -- | -- |
| a | absolute pressure in BF16 fails all three |
| b | pressure minus 1013 passes all three with FP32 sums |
| c, d | pass, with a smaller error than b |
| e | own lane passes, and its bits do not depend on the other lanes at all |
| sums | BF16 after every step makes b and c worse than 10 % in at least one track; the own lane stays under 10 % |
| frame | exact centre and half a cell off: under 10 %. About half a degree off: over 10 %. A misplaced centre is a larger danger than BF16 |
| centre | BF16 of pressure minus 1013 moves the found centre by about a cell, absolute pressure by several |

If b passes and e passes, the claim is only: a weak channel survives in its own lane or after the large constant is removed. It is not a claim about sixteen arbitrary channels.
