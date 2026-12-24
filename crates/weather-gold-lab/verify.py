#!/usr/bin/env python3
"""Check `<dir>/gold.bin` against a numpy fold over the int16 crop from fetch.py, and read one answer from it.

Exits 1 if any group differs. Needs numpy.
"""
import sys

import numpy as np


def main(d):
    f = {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in ("t2m", "u10", "v10", "msl", "cloud")}
    steps, cells = f["t2m"].shape[0], int(np.prod(f["t2m"].shape[1:]))
    gold = np.memmap(f"{d}/gold.bin", "<i8", "r").reshape(-1, 4, cells, 4, 6)
    day = np.datetime64("1959-01-01") + np.arange(steps) // 4
    month = (day.astype("datetime64[M]") - np.datetime64("1959-01")).astype(int)
    if len(gold) != month[-1] + 1:
        sys.exit(f"{len(gold)} months in gold, {month[-1] + 1} in bronze")
    groups = differ = 0
    for m in range(len(gold)):
        i = np.where(month == m)[0]
        x = {k: v[i[0] : i[-1] + 1].reshape(len(i), cells).astype("i8") for k, v in f.items()}
        ok = {k: v != -32_768 for k, v in x.items()}
        x["wind"] = np.floor(np.hypot(x["u10"], x["v10"]) + 0.5).astype("i8")
        ok["wind"] = ok["u10"] & ok["v10"]
        for h in range(4):
            s = i % 4 == h
            for p, (a, b) in enumerate([("t2m", "msl"), ("t2m", "wind"), ("t2m", "cloud"), ("u10", "v10")]):
                k = (ok[a] & ok[b])[s]
                u, v = x[a][s] * k, x[b][s] * k
                want = np.stack([q.sum(0) for q in (k, u, v, u * u, v * v, u * v)], 1)
                differ += int((want != gold[m, p, :, h]).any(1).sum())
                groups += cells
    print(f"{groups} groups, {differ} differ from numpy")
    # Wind per degree within cell, hour and month over Germany, winters by their January.
    ax = np.load(f"{d}/axes.npz")
    lon, lat = np.meshgrid(ax["lon"], ax["lat"], indexing="ij")
    # Bounds between grid rows: the archive stores 48 as 47.99999999999999 and 54 as 54.00000000000001.
    de = ((lon > 5) & (lon < 16) & (lat > 47) & (lat < 55)).ravel()
    mm = np.arange(len(gold))
    year, cal = 1959 + mm // 12, mm % 12
    slopes = []
    for w in range(1960, 2023):
        k = ((cal >= 10) & (year == w - 1)) | ((cal <= 1) & (year == w))
        n, sx, sy, xx, _, xy = np.moveaxis(gold[k][:, 1][:, de].astype("f8"), -1, 0)
        slopes.append((xy - sx * sy / n).sum() / (xx - sx * sx / n).sum())
    s = np.array(slopes)
    print(f"Germany, November to February: {s.mean():.3f} m/s per degree warmer (range {s.min():.3f} to {s.max():.3f}), above zero in {(s > 0).sum()} of {len(s)} winters")
    return differ > 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
