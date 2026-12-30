# A lab storm with a tail, carried like a video block and modulated by the real weather: expectations before the run

XLOG session, 2026-12-27. Ideas from the owner: use the radius of the low and a logarithmic spiral for the tail that
friction leaves behind; predict as H.265 does; put the real weather on top as the modulator. Written while the eye test
(`EXPECT-EYE.md`) was still running and without having seen its result.

**Task:** wind at 10 m, 24 hours ahead, on 137 points within 1,500 km of the **predicted** centre. ERA5, 1.5 degrees.
Learned on January 2009 to 2011, read on January 2012. Nothing from the future is used, not even whether the low still
exists. The centre is predicted from its last six hours and the wind around it.

**Steps, each added to the one before**

| | step | codec counterpart |
|---|---|---|
| A | carry the storm's own wind along its predicted motion, with one learned damping factor | motion vector |
| B | add a **lab vortex**: swirl and inflow by log(distance / radius of strongest wind), scaled by the storm's swirl | prediction from a model |
| C | add a **tail** behind the storm: strips along its path, scaled the same way | |
| D | let the real weather set the strength of every part: temperature contrast, moisture, latitude, central pressure, speed, radius, jet | modulator |

**Rivals and decoys:** N, "nothing changes"; G, step A plus the mean remaining error on a map in km that knows no
physics; C', the tail put **in front**; B', the radius replaced by its average; D', the modulators shuffled between storms.

| | Expectation |
|---|---|
| K1 | friction: at 10 m the air crosses inwards at a larger angle over land than over sea, by at least 8 degrees; from 1 to 4 radii the angle varies by under 10 degrees over sea (a logarithmic spiral) |
| K2 | A beats N by at least 10 % |
| K3 | B beats A by at least 2 % |
| K4 | C beats B by at least 0.5 %, and beats C' |
| K5 | the true radius beats the average radius (B against B') |
| K6 | D beats C by at least 1 %; D' gains nothing |
| K7 | D beats G |

**The idea is dropped as a forecast aid** if D does not beat G or D' does as well as D. **The tail is dropped** if C does
not beat C'.
