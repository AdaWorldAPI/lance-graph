#!/usr/bin/env python3
"""Fetch the lab's public inputs into <dir>: `ec/`, `ghcn/` and `grid/`.

Energy-Charts (Fraunhofer ISE) generation and load, NOAA GHCN-Daily station
temperatures, and the PyPSA/OSM topology from this repository's
`perturbation-sim-data-v0.1` release. Nothing fetched is ever committed.
"""
import gzip
import json
import pathlib
import sys
import time
import urllib.request

API = "https://api.energy-charts.info/"
NOAA = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/"
GRID = "https://github.com/AdaWorldAPI/lance-graph/releases/download/perturbation-sim-data-v0.1/"
QUARTERS = [("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")]
NEIGHBOURS = ["pl", "nl", "cz", "fr", "at", "ch", "be", "dk", "se", "no"]


def publish(path, body):
    """Write beside `path`, then rename: an interrupted write is never cached."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)


def fetch_json(url, path):
    """Fetch one JSON document, retrying: the API answers 503 under load."""
    for attempt in range(8):
        if path.exists():
            return
        try:
            body = urllib.request.urlopen(url, timeout=90).read()
            json.loads(body)
            publish(path, body)
        except (OSError, ValueError) as error:
            print(path.name, error, flush=True)
            time.sleep(4 + 4 * attempt)
    if not path.exists():
        sys.exit(f"gave up on {url}")


def main(root):
    """Fetch every input that is not there yet."""
    ec, ghcn, grid = (root / d for d in ("ec", "ghcn", "grid"))
    for d in (ec, ghcn, grid):
        d.mkdir(parents=True, exist_ok=True)
    fetch_json(f"{API}cbpf?country=de&start=2025-01-01&end=2025-01-07", ec / "cbpf.json")
    for year in (2024, 2025):
        for zone in ["de", *NEIGHBOURS]:
            for a, b in QUARTERS:
                # Neighbours are only read in the winter months.
                if zone == "de" or a in ("01-01", "10-01"):
                    query = f"country={zone}&start={year}-{a}&end={year}-{b}"
                    fetch_json(f"{API}public_power?{query}", ec / f"{zone}_{year}-{a}.json")
        out = ghcn / f"gm_{year}.csv"
        if not out.exists():
            with urllib.request.urlopen(f"{NOAA}{year}.csv.gz", timeout=300) as raw:
                with gzip.open(raw, "rt") as rows:
                    kept = [r for r in rows if r.startswith("GM") and r.split(",")[2] in ("TMAX", "TMIN")]
            publish(out, "".join(kept).encode())
    for name in ("buses.csv", "lines.csv"):
        if not (grid / name).exists():
            publish(grid / name, urllib.request.urlopen(GRID + name, timeout=300).read())


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
