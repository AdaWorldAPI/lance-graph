#!/usr/bin/env python3
"""Fetch the bronze: ERA5 at 1.5 degrees, 6-hourly, 1959-01-01 to 2023-01-10, from WeatherBench 2.

`fetch.py <dir>` streams about 42 GB of global chunks and keeps a Europe crop
of 0.9 GB (15 W to 39 E, 34.5 to 72 N): five int16 .npy files shaped (step, longitude, latitude), -32768 for
absent, and axes.npz. Needs numpy and numcodecs.
"""
import concurrent.futures as cf
import os
import sys
import time
import urllib.request

import numcodecs
import numpy as np

URL = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
       "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr/")
STEPS, LON, LAT, CHUNK = 93_544, 240, 121, 8
# file: (archive variable, offset, factor)
LANES = {
    "t2m": ("2m_temperature", 273.15, 100),
    "u10": ("10m_u_component_of_wind", 0, 100),
    "v10": ("10m_v_component_of_wind", 0, 100),
    "msl": ("mean_sea_level_pressure", 101_325, 2),
    "cloud": ("total_cloud_cover", 0, 10_000),
}
blosc = numcodecs.Blosc()


def get(path):
    for attempt in range(7):
        try:
            with urllib.request.urlopen(URL + path, timeout=60) as r:
                return blosc.decode(r.read())
        except OSError:
            if attempt == 6:
                raise
            time.sleep(1.5 * 2**attempt)


def quantise(x, offset, factor):
    q = np.rint((x.astype("f8") - offset) * factor)
    absent = ~np.isfinite(q)
    q[absent] = -32_768
    if np.abs(q[~absent]).max(initial=0) > 32_767:
        raise ValueError("a value does not fit in 16 bits")
    return q.astype("<i2")


def main(out):
    os.makedirs(out, exist_ok=True)
    lon = (np.frombuffer(get("longitude/0"), "<f8") + 180) % 360 - 180
    lat = np.frombuffer(get("latitude/0"), "<f8")
    i = np.where((lon >= -15) & (lon <= 40))[0]
    i = i[np.argsort(lon[i])]
    j = np.where((lat > 34) & (lat < 73))[0]
    np.savez(f"{out}/axes.npz", lon=lon[i], lat=lat[j])
    for name, (var, offset, factor) in LANES.items():
        final, part = f"{out}/{name}.npy", f"{out}/{name}.part.npy"
        if os.path.exists(final):
            continue
        lane = np.lib.format.open_memmap(part, "w+", "<i2", (STEPS, len(i), len(j)))

        def one(c):
            x = np.frombuffer(get(f"{var}/{c}.0.0"), "<f4").reshape(CHUNK, LON, LAT)
            n = min(CHUNK, STEPS - CHUNK * c)
            lane[CHUNK * c : CHUNK * c + n] = quantise(x[:n, i][:, :, j], offset, factor)

        with cf.ThreadPoolExecutor(24) as pool:
            list(pool.map(one, range(-(-STEPS // CHUNK))))
        lane.flush()
        del lane
        os.replace(part, final)
        print("fetched", name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
