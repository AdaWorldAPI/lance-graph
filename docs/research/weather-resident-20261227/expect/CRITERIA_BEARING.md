# Does the storm care which wind blows where? Criteria, written before the run

Source: cross-session reply on codecBF16 (two cells east and west of a low; six Cartesian sums cannot tell outflow from inflow).
Same storms, targets, lead times, fit/choice/score winters as the storm law with core. Wind at 10 m, 850 and 500 hPa on the five rings,
16 bearings, outward direction taken in the local tangent plane of each ring point. Storm velocity = its past 6 h motion.
All arms are added to the storm law (without and with the core).
W1 identity: the 14 additive statistics per ring reproduce the direct per-cell radial/tangential mean and second moments, relative error < 1e-9.
W2 pairing: ring means of radial and tangential wind lower the 24 h error of the pressure change by >= 1 %, and beat the same winds with
   bearings scrambled within each ring by >= 1 % (interval above 0).
W3 frame: radial/tangential means beat east/north means on the same rings (six-sum information, first order) by >= 1 %.
W4 second moments in the storm's moving frame add >= 1 % beyond first moments and beat scrambled ones.
W5 address against value: rings about the nearest fixed block centre instead of the low, each with its own radial frame, lose >= half the gain.
Known beforehand: a linear law absorbs the frame if it is given the first harmonic of u and v; W3 therefore uses ring means only.
On a full ring of evenly spaced bearings the storm's own velocity drops out of the mean radial and tangential wind.
Expectations: W1 pass, W2 pass, W3 pass, W4 fail, W5 pass.
