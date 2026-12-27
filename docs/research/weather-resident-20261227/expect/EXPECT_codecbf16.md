# codecBF16: expectations, written before the runs

E1 Native: all 2,048 restricted codes P x M x 2^k and all 511 lifted Codec9 values give the exact integer sum in TDPBF16PS on this CPU. Expect pass.
E2 Kinks: the running sums t1, t2 of the 256-counter walk equal, at every threshold b, the number of values >= b and sum max(x-b+1, 0);
   any function f on codes is n f(0) + (f(1)-f(0)) t2(1) + sum over b>=2 of (second difference of f at b-1) t2(b). Expect exact.
E3 Opponent: for 16 ReLU thresholds on u8 values, direct vector code (saturating subtract + byte sum) beats counters at every size. Expect:
   counters lose; they win only with many consumers or arbitrary functions. Report where.
E4 Occurrence: on real wind blocks (60 cells, u8 codes, one scale), the restricted law (M >= 128 and a run of 2^k equal codes)
   covers < 20 % of cells beyond k = 0. Expect pass (i.e. the law rarely applies).
E5 Frames: from per-block sums (n, u, v, u2, v2, uv) kept in the Earth frame, mean and spread of radial and tangential wind in a moving,
   rotated storm frame come out equal to recomputing from all cells: exact in integers, < 1e-3 m/s in FP32.
E6 Counterexample wanted: the same with BF16 sums loses the spread (error > 10 %), unless the sums are taken about a nearby reference.
E7 Polar u8 heading x u8 speed: rotation by index addition costs < 0.7 degrees; storm motion (a translation) is NOT an index operation.
