# Weather session: resident sums around moving lows (27 Dec 2026)

Research files only. No production code, no request to merge.

| Path | Content |
|---|---|
| `REPORT_codecBF16.md` | corrected codecBF16 reply: 14 and 16 sums, seven numbers for a moving centre, controls, failed forecasting criterion |
| `REPORT_tensor.md` | Ada's second-moment tensors, tested |
| `expect/` | criteria, written before each run |
| `scripts/native.c`, `closure.py` | AMX and closure checks |
| `scripts/tensor_identity.py`, `tensor_precision.py`, `tensor_run.py` | the tensor tests |
| `scripts/core.py` | three-level flow model |
| `scripts/recorded_cells.ipynb` | the cells as run, failed ones included. Later cells load earlier ones by text from `/home/claude/results/notebook.ipynb`; put this file there |
| `scripts/fetch_era5_*.py` | data recipe |
| `raw/` | result files and everything the cells printed |

**Data.** ERA5 from WeatherBench 2, `era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr` in the public bucket `weatherbench2`. November to February, winters 2007/08 to 2020/21, 15.6 GB, not included. The fetch scripts write to `/home/claude/data/upper` and `/home/claude/data/upper2`.
**Split.** Fit 2011–16, choice 2017–18, score 2019–21 and 2008–10. A winter is named after its later year.

**Correction to one label in the criteria:** `CRITERIA_CORE.md`, `_STORM` and `_BEARING` call 2008–10 unused. That was true then. After several scorings it no longer is.
