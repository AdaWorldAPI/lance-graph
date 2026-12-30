# The eye of a low as an experimental cause: expectations before the run

XLOG session, 2026-12-27. Idea from the owner: fix the eye of the storm as the cause, let its effect spread, and use
that to improve the forecast. In a model the eye **can** be set, so this is a real experiment, inside that model.

**Model:** one layer of air on the sphere (vorticity equation with a finite radius of deformation), 1.5 degrees, winds
averaged over 850 and 300 hPa from ERA5, 24 hours. It has no moisture, no heating and no growth of storms from
temperature contrasts. The radius is chosen on January 2009 to 2011 only; January 2012 is read once, 31 starts.
**Eyes:** pressure minima below 1005 hPa between 30 and 70 degrees, all of a state at once, cells within 500 km, faded
out to 700 km. **Score:** error of the wind after 24 hours in three zones by distance from the nearest eye: eye (below
700 km), near (700 to 1,500 km), far (1,500 to 3,000 km). Differences are given with a range from resampling days.

| | experiment | Expectation |
|---|---|---|
| Y0 | model against "nothing changes" | the model is better by at least 10 % between 25 and 75 degrees |
| Y1 | **remove** every eye at the start | most of the effect stays within 1,500 km; under 20 % of its energy lies beyond |
| Y2 | **hold** every eye on its true course (cheating: it uses the future) | near error falls by at least 10 %; far by under 3 % |
| Y2c | hold equally many patches of the same size elsewhere | near the eyes: under a third of the gain of Y2 |
| Y3 | **honest forecast:** push each eye, wherever the model carries it, by the mean error learned from 2009 to 2011 | eye error falls by at least 5 %, near by 1 to 3 % |
| Y3c | the same push left at the starting place | at most half the gain of Y3 |

**The idea fails as a forecast aid** if Y3 does not beat the plain model in the eye zone, or does not beat Y3c.
Y2 can only show how much there would be to gain.
