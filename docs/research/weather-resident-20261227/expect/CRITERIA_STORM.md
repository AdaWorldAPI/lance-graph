# A law that travels with the storm: criteria, written before the run

Question (Jan, 27 Dec): do ReLU, comet-tail shape, logarithmic vortex, distance between centre and Infight, rotation sense, temperature,
pressure, rain/humidity and ground height already suffice together? They were only ever tested one by one, in fixed blocks.
Data: ERA5 1.5 degrees, 6-hourly, Nov-Feb. Lows: local pressure minima, 30-70 degrees N and S, ground below 500 m, at least 5 hPa deeper
than the ring at 1000 km, with a known position 6 h earlier. Fit winters 2011-2016, choices 2017-2018, scored once on 2019-2021.
Southern lows are mirrored so that all rotate the same way. Fields are read on rings at 250, 500, 750, 1000, 1300 km around the centre as
mean and first harmonic (direction); pressure also second harmonic. Ridge regression.
Targets 12 and 24 h ahead: change of central pressure, and displacement. Lows that vanish are not scored.
Base: central pressure, depth, past 6 h change and displacement, latitude, 300/500/850 hPa mean flow around the storm.
S1 shape: ring pressure (comet tail) lowers the displacement error by >= 5 % beyond base.
S2 Infight: ascent, rain, humidity on rings lower the error of the pressure change by >= 5 % beyond base + shape; from another low < 1 %.
S3 distance: rings do >= 2 % better than the same quantities averaged over the whole disc.
S4 ReLU: moisture lifted only where air rises, max(0, ascent) x humidity, adds >= 1 % beyond separate ascent and humidity.
S5 rotation: the mirrored law beats the same law without mirroring by >= 2 % (displacement or pressure change).
S6 temperature: 850/500 hPa temperature and the difference between them (the height curve) add >= 2 %.
S7 ground: ground height and land share on rings add >= 1 %.
S8 together: everything lowers the 24 h error of the pressure change by >= 20 % against base.
Expectations: S1 pass, S2 pass, S3 unsure, S4 fail, S5 pass, S6 pass, S7 unsure, S8 unsure.
