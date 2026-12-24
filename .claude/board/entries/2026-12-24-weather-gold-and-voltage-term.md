# Built: 64 years of ERA5 as gold through a VRL recipe, and the voltage term in the grid importer

**Date:** 2026-12-24 · **Status:** TEST-PINNED (`crates/weather-gold-lab/tests/gold.rs`, `crates/perturbation-sim/src/ingest.rs`), MEASURED (`crates/weather-gold-lab/verify.py`)

## What exists

- **`crates/weather-gold-lab`** (excluded, nothing depends on it): ERA5 at 1.5°, 6-hourly, 1959-01 to 2023-01-10, over Europe (15° W to 39° E, 34.5° to 72° N, 962 cells). Bronze is the public archive, silver is one table of typed lanes per month, and gold is the recipe's six mergeable sums per cell, hour and month. No gold row is stored.
- **`from_pypsa_csv`** sets `b = (V / 400 kV)² / x` for reactances in Ω. It used `1/x` at every voltage, which gave a 220 kV line 3.3 times its share beside a 400 kV line of equal length. The voltage is the line's, else an end bus's, else 220 kV. A per-unit `x_pu` and files with no voltage column keep `1/x`.

## Results

| check | result |
|---|---|
| 11,836,448 gold groups against a numpy fold over the same int16 crop `fetch.py` writes | 0 differ |
| silver rows | 90,880,749, of which 891,421 planted flagged rows are refused |
| Vector's own VRL, event by event, synthetic month with gaps | equal sums for all four pairs |
| Germany (6° to 15° E, 48° to 54° N), Nov to Feb: wind speed per degree warmer | +0.173 m/s; above zero in 63 of 63 winters |
| λ₂ of the national core, before and after the voltage term | ES and FR fall to 0.30 and 0.32, IT and DE to 0.90, PT and GB unchanged |

**Border flows (measured outside this repository, 24 continental borders, 17,544 hours of 2024 and 2025, observed net positions as input):** RMSE 0.568 GW with `1/x`, 0.504 GW with the voltage term, 0.560 GW with all reactances equal. The voltage arm was not among the bars written beforehand. The run also added 20 Ω ties between voltage levels of one site, because the grid data has no transformers.

## Correction carried here

The basin probe asked for in `PAPER.md` §4.9.1 (does 1/λ₂ add information per basin?) was run outside this repository and is **not a pass**. 75 of 77 basins contain a bridge, so `Δλ₂/λ₂` is 1 there and has no ranking; an apparent gain came from ranking float noise.

## OPEN

- Figures in `PAPER.md`, `COUNTRY_STUDY.md` and `METHODS.md` predate the voltage term and were not recomputed.
- `from_pypsa_csv` has no transformers, so 220 and 380 kV levels of one site stay unconnected.
- The §4.9.1 probe needs basins without bridges, or a modifier that does not saturate.
