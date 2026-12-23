# Built: grouped cross moments through a VRL recipe, checked on public grid and weather data

**Date:** 2026-12-23 · **Status:** TEST-PINNED (`crates/lance-graph-vrl/tests/recipe.rs`), MEASURED (`crates/residual-load-lab/src/bin/mapping.rs`)

## What exists

- **`Recipe::prepare_moments`** (`lance-graph-vrl`) folds `n, Σx, Σy, Σx², Σy², Σxy` of two outputs per code of a third, over the kept rows, into mask-risc's existing `GroupCrossPowerSumsI32`. Regression, covariance and correlation are projections of those sums, so "gold" stays a recipe.
- **Absence:** a row where `x`, `y` or the group is absent is left out. An absent value is stored as 0; that is harmless in a sum and wrong in a moment.
- **`crates/residual-load-lab`** (excluded, nothing depends on it): load, wind+solar and station temperature for 2024 and 2025. `fetch.py` fetches the inputs; none are committed.
- **`MASKED_SUM_I32_MAX_ROWS`** was `1 << 32` in a `usize` and did not compile on wasm32. It saturates there now; 64-bit is unchanged.

## Results

Bars M1 to M9 and S1 were fixed in the module header before the first run. Two edits followed it: M3 first failed because the harness did not read VRL text values (its bar is unchanged), and M9 plus the coarser M8 prefixes were added.

| bar | result |
|---|---|
| two source vocabularies with bad rows, one answer | equal sums; swapping two fields is caught |
| recipe fold = hand-bound fold = Vector's VRL 0.39.0, event by event | equal sums |
| Vector `Value`s through `VectorRoute::receive_values`, no text | equal sums; a replay appends 0 |
| residual = load - renewables, arithmetic VRL refuses, from two folds | equal slope |
| absent temperatures read as 0 °C instead of left out | load slope 0.351 becomes 0.206 GW/°C |
| regress then propagate = propagate then regress, 441-bus German grid | gap 8.9e-14 of the peak response |
| sums per `CascadeKey` prefix at 4, 8 and 16 bits | equal to scalar |
| residual-load slope against 228 circular shifts of temperature | p = 0.0044 |

Per degree colder, 241 winter days, month × day-type cells: load +0.37, wind+solar -1.32, residual load +1.69 GW. With day type alone: +0.39, -1.00, +1.39.

## Scope

- Germany is the country series, not the DE-LU bidding zone.
- The grid bars test algebra, not a forecast: wind and solar are placed north of 52.5°N by assumption, and `perturbation-sim` estimates reactances.
- Significance is a shift test that keeps serial dependence, not a Jirak-derived bound.

## OPEN

- Quack has no `Agg` for cross moments; the lab lowers a `Count` and swaps the terminal.
- No mapping from the geographic weather key to the electrical Morton key.
- `receive_values` was run in process, not inside a Vector binary.
