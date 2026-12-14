# utide-gpu

[![Tests](https://github.com/dhava-gautama/utide-gpu/actions/workflows/tests.yml/badge.svg)](https://github.com/dhava-gautama/utide-gpu/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CUDA / CuPy](https://img.shields.io/badge/CUDA%2FCuPy-optional-green.svg)](https://cupy.dev)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)

**GPU-accelerated, production-ready supersets of [Python UTide](https://github.com/wesleybowman/UTide), [MATLAB UTide](http://www.po.gso.uri.edu/~codiga/utide/utide.htm), and [t_tide](https://www.eoas.ubc.ca/~rich/#T_Tide)** — same harmonic analysis core, plus batched solvers, optional CuPy, and public parity APIs (`infer`, `shallow`, `MC_n`, `predict_constants`, `to_text`, datums).

[Feature comparison](#feature-comparison) · [Migration](#migration-quick-reference) · [Installation](#installation) · [Quick start](#quick-start) · [Four new workflows](#four-new-workflows) · [GPU notes](#gpu-notes) · [Benchmarks](#benchmarks) · [Validation](#validation) · [Tidal datums](#tidal-datums) · [Examples](#examples) · [Citation](#citation)

```python
import numpy as np
from utide import solve, solve_many, reconstruct, reconstruct_many

t = np.arange(24 * 30) / 24.0
h = 0.5 * np.cos(2 * np.pi * t / 0.5175)
X = np.column_stack([h, 0.9 * h])

coef = solve(t, h, lat=45.0, conf_int="linear", gpu=False, verbose=False)
tide = reconstruct(t, coef, min_SNR=2)
out = solve_many(t, X, lat=45.0, gpu=False, verbose=False)
pred = reconstruct_many(t, out, min_SNR=2, gpu=False)
```

CI tests **Python 3.11–3.13** (CPU). Package requires **Python ≥ 3.10**. CuPy is optional.

---

## Feature comparison

| Capability                        |     utide-gpu      | Python UTide | MATLAB UTide |        t_tide        |
| --------------------------------- | :----------------: | :----------: | :----------: | :------------------: |
| GPU (CuPy)                        |        yes         |      —       |      —       |          —           |
| Batched `solve_many`              |        yes         |      —       |      —       |          —           |
| `infer=` / inference              |        yes         |     yes      |     yes      |         yes          |
| `shallow=` / shallow forced       |        yes         |      —       |     yes      |       limited        |
| `MC_n` / Monte Carlo CI           |        yes         |     yes      |     yes      |          —           |
| `reconstruct_many`                |        yes         |      —       |      —       |          —           |
| `predict_constants` / xtide-style |        yes         |      —       | via reconstr |      `t_xtide`       |
| Public `astron` / `vuf`           |        yes         |   internal   |   internal   | `t_astron` / `t_vuf` |
| `summary` / `to_text`             |        yes         |   limited    | RunTimeDisp  |       `output`       |
| Diagnostics plots                 | `plot_diagnostics` |      —       |     yes      |          —           |
| `tidal_characteristics`           |        yes         |      —       |      —       |          —           |

---

## Migration quick reference

Verified against `utide/__init__.py` and public docstrings (`min_SNR`, not `min_snr`; `to_text`, not `output`).

| MATLAB / t_tide               | utide-gpu                                             |
| ----------------------------- | ----------------------------------------------------- |
| `ut_solv` / `t_tide`          | `solve` · `solve_many`                                |
| `ut_reconstr` / `t_predic`    | `reconstruct` · `reconstruct_many`                    |
| `t_xtide`                     | `predict_constants`                                   |
| `t_astron` / `t_vuf`          | `astron` / `vuf`                                      |
| `Cnstit` / `Rayleigh`         | `constit=` / `Rayleigh_min=`                          |
| `Shallow`                     | `shallow=`                                            |
| `Infer`                       | `infer=` or `make_infer_config(...)`                  |
| `ConfInt` / `MC`              | `conf_int=` (`'linear'`\|`'MC'`\|`'none'`) · `MC_n=`  |
| `Method` / `OrderCnstit`      | `method=` · `order_constit=`                          |
| `Nodsat` / `Gwch`             | `nodal=` · `phase=`                                   |
| `PreFilt` / `White` / `Trend` | `prefilt=` · `white=` · `trend=`                      |
| `RunTimeDisp` / `output`      | `verbose=` · `summary(coef)` · `to_text(coef)`        |
| `MinSNR` / `MinPE`            | `min_SNR=` / `min_PE=` on reconstruct                 |
| Diagnostic figures\*          | `from utide.plot_diagnostics import plot_diagnostics` |

\*Not exported from `import utide` at top level — import the submodule.

```python
import numpy as np
from utide import solve, reconstruct, summary, to_text, predict_constants
from utide.plot_diagnostics import plot_diagnostics

t = np.arange(24 * 60) / 24.0
h = np.sin(2 * np.pi * t / 0.5175)
coef = solve(
    t,
    h,
    lat=30.0,
    epoch="2000-01-01",
    shallow=("M4", "M6"),
    conf_int="none",
    verbose=False,
    gpu=False,
)
print(summary(coef, print=False))
to_text(coef, path="coef_report.txt")
tide = reconstruct(t, coef, min_SNR=2, min_PE=0)
pred = predict_constants(t, coef)
fig = plot_diagnostics(t, h, coef=coef)
```

---

## Installation

```shell
pip install git+https://github.com/dhava-gautama/utide-gpu.git
# optional GPU:
pip install cupy-cuda12x   # match your CUDA toolkit
```

Without CuPy, `gpu=False` (default for `solve` / `reconstruct`) runs on NumPy/SciPy like upstream. With `gpu=True` and no CuPy/CUDA, batched APIs raise `RuntimeError` (no silent fallback).

Upstream CPU-only package (no GPU / `solve_many`): `pip install utide` or `conda install -c conda-forge utide`.

---

## Quick start

```python
import numpy as np
from utide import solve, reconstruct, solve_many, make_infer_config

t = np.arange(24 * 30) / 24.0
h = 0.5 * np.cos(2 * np.pi * t / 0.5175)
X = np.column_stack([h, 0.9 * h])
coef = solve(t, h, lat=45.0, conf_int="linear", gpu=False, verbose=False)
tide = reconstruct(t, coef, min_SNR=2)

infer = make_infer_config(preset="ttide_demo")  # P1←K1, K2←S2
# or t_tide-style rows: (inferred, reference, amp_ratio, phase_lag_deg)
infer = make_infer_config(
    table=[("P1", "K1", 0.33093, -7.07), ("K2", "S2", 0.27215, -22.40)],
)
batch = solve_many(
    t, X, lat=45.0, infer=infer, conf_int="none", gpu=False, verbose=False
)
```

More notebooks: upstream [UTide notebooks](https://nbviewer.jupyter.org/github/wesleybowman/UTide/tree/master/notebooks/) and this repo’s `notebooks/`.

---

## Four new workflows

Copy-pasteable cores from the scripts under [`examples/`](examples/). PNGs are written next to each script (`--out`).

| #   | Workflow                                     | Script                                                                  | Figure                                                                    |
| --- | -------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| 1   | Shallow + infer + diagnostics                | [`shallow_infer_diagnostics.py`](examples/shallow_infer_diagnostics.py) | [`shallow_infer_diagnostics.png`](examples/shallow_infer_diagnostics.png) |
| 2   | Constants-only prediction (`t_xtide` spirit) | [`predict_constants_xtide.py`](examples/predict_constants_xtide.py)     | [`predict_constants_xtide.png`](examples/predict_constants_xtide.png)     |
| 3   | MC CI cost vs GPU precision                  | [`mc_precision_tradeoff.py`](examples/mc_precision_tradeoff.py)         | [`mc_precision_tradeoff.png`](examples/mc_precision_tradeoff.png)         |
| 4   | Coastal grid: batch → reconstruct → datums   | [`coastal_grid_pipeline.py`](examples/coastal_grid_pipeline.py)         | [`coastal_grid_pipeline.png`](examples/coastal_grid_pipeline.png)         |

### 1. Shallow + infer + diagnostics

Expected runtime: a few seconds on CPU (no network).

```bash
PYTHONPATH=. python examples/shallow_infer_diagnostics.py --out examples/shallow_infer_diagnostics.png
```

```python
import numpy as np
from utide import make_infer_config, reconstruct, solve, summary, to_text
from utide.plot_diagnostics import plot_diagnostics

t = np.arange(24 * 60) / 24.0
h = 0.6 * np.cos(2 * np.pi * t / 0.5175) + 0.2 * np.cos(2 * np.pi * t)
infer = make_infer_config(preset="ttide_demo")  # P1←K1, K2←S2
coef = solve(
    t,
    h,
    lat=41.5,
    constit=["M2", "S2", "N2", "K1", "O1"],
    shallow=["M4", "MS4", "M6"],
    infer=infer,
    epoch="2000-01-01",
    conf_int="linear",
    verbose=False,
)
tide = reconstruct(t, coef, epoch="2000-01-01", min_SNR=2, verbose=False)
print(summary(coef, print=False))
to_text(coef, path="coef_report.txt")
fig = plot_diagnostics(t, h, coef=coef)
```

![Shallow + infer diagnostics](examples/shallow_infer_diagnostics.png)

### 2. Predict from published-like constants

Expected runtime: under a second on CPU.

```bash
PYTHONPATH=. python examples/predict_constants_xtide.py --out examples/predict_constants_xtide.png
```

```python
import numpy as np
from utide import astron, predict_constants, vuf

t = np.arange(24 * 14) / 24.0
CONST = {
    "name": ["M2", "S2", "N2", "K1", "O1", "P1", "K2", "Q1"],
    "A": [0.58, 0.14, 0.12, 0.37, 0.23, 0.12, 0.04, 0.04],
    "g": [145.0, 170.0, 125.0, 220.0, 205.0, 218.0, 165.0, 195.0],
    "mean": 0.0,
}
astro, ader = astron(2451544.5)  # JD ≈ 2000-01-01
nodal = vuf(t, CONST["name"], lat=37.8, tref=float(t.mean()), nodal=True)
tide = predict_constants(
    t,
    CONST,
    lat=37.8,
    epoch="2000-01-01",
    tref=float(t.mean()),
    nodal=True,
    phase="Greenwich",
    trend=False,
    verbose=False,
)
```

![Predict from harmonic constants](examples/predict_constants_xtide.png)

### 3. Monte Carlo CI vs GPU precision

Expected runtime: ~10–40 s on CPU with default `--mc-n 40` (short record). GPU legs skip gracefully without CuPy/CUDA.

```bash
PYTHONPATH=. python examples/mc_precision_tradeoff.py --out examples/mc_precision_tradeoff.png
```

```python
import numpy as np
from utide import solve

t = np.arange(24 * 30) / 24.0
h = 0.5 * np.cos(2 * np.pi * t / 0.5175)
coef = solve(
    t,
    h,
    lat=45.0,
    constit=["M2", "S2", "N2", "K1", "O1"],
    epoch="2000-01-01",
    conf_int="MC",
    MC_n=40,
    verbose=False,
    gpu=False,
)
# Optional GPU screen: gpu=True, gpu_precision="single" (prefer "double" for finals)
```

![MC timing vs precision](examples/mc_precision_tradeoff.png)

### 4. Coastal grid pipeline

Expected runtime: a few seconds on CPU for a 4×4 / ~60-day hourly field.

```bash
PYTHONPATH=. python examples/coastal_grid_pipeline.py --out examples/coastal_grid_pipeline.png
```

```python
import numpy as np
from utide import (
    reconstruct_many,
    solve_many,
    tidal_characteristics_many,
    tidal_form_factor,
)

t = np.arange(24 * 60) / 24.0
X = 0.5 * np.cos(2 * np.pi * t[:, None] / 0.5175) * np.linspace(0.8, 1.2, 4)
coef = solve_many(
    t,
    X,
    lat=42.0,
    constit=["M2", "S2", "N2", "K1", "O1"],
    epoch="2000-01-01",
    conf_int="none",
    verbose=False,
    gpu=False,
)
H = reconstruct_many(t, coef, epoch="2000-01-01", gpu=False, min_SNR=0)
datums = tidal_characteristics_many(t, H, epoch="2000-01-01")
F, regime = tidal_form_factor(coef, classify=True)
```

![Coastal grid datums and form factor](examples/coastal_grid_pipeline.png)

More real-data walkthroughs: [Examples](#examples) (`real_station.py`, `coops_network.py`, `gpu_batch_grid.py`, `sf_prediction_skill.py`).

---

## GPU notes

```python
import numpy as np
from utide import solve, solve_many, reconstruct, reconstruct_many

t = np.arange(24 * 30) / 24.0
h = 0.5 * np.cos(2 * np.pi * t / 0.5175)
X = np.column_stack([h, 0.9 * h])
coef = solve(t, h, lat=45, method="ols", conf_int="linear", gpu=True)
out = solve_many(t, X, lat=45, gpu=True, gpu_precision="single")
h_hat = reconstruct_many(t, out, gpu=True, min_SNR=2)
```

- `solve(..., gpu=True)` accelerates harmonic basis + OLS (and robust IRLS on device). Unsupported nodal/phase combos emit `warn_gpu_fallback` and use NumPy — not silent.
- `solve_many` / `reconstruct_many` default `gpu=True`; without CuPy/CUDA they **raise**.
- `gpu_precision="single"`: FP32 screening speedup on consumer GPUs; prefer `"double"` for final results.
- Gaps: `gappy="auto"` → masked normal equations (`"ne"`) when patterns differ across series.
- Large batches: `chunk_size=` streams within VRAM.

Requires a working CUDA device and matching CuPy wheel.

---

## Benchmarks

![Benchmark: solve() time vs record length, and solve_many time vs number of series](examples/benchmark_scaling.png)

_Synthetic benchmark on an RTX 4060 (WSL2). Left: single-series `solve()` — GPU advantage rises from ~1× at 1 year to **46× at 126 years** (150 s CPU vs 3.2 s GPU). Right: batched `solve_many` on 1-year hourly records — FP32 **~0.89 s for 10,000 series** (compact sign-off). Reproduce: [`examples/benchmark_scaling.py`](examples/benchmark_scaling.py)._

**Compact latency (p50 / p95 / p99)** — hardware: **NVIDIA RTX 4060 / WSL2** vs **CPU**; 1y hourly (`nt=8760`), 8 constits (M2…Q1), `conf_int=none`, `trend=True`, `nodal=True`, lat=45; 1 warmup + 5 reps with CUDA sync. Reproduce: [`examples/bench_compact_signoff.py`](examples/bench_compact_signoff.py).

| Workload                               | Backend       | p50     | p95     | p99     | Notes                          |
| -------------------------------------- | ------------- | ------- | ------- | ------- | ------------------------------ |
| `solve` 1y hourly                      | CPU FP64      | 0.023 s | 0.032 s | 0.033 s |                                |
| `solve` 1y hourly                      | RTX 4060 FP64 | 0.002 s | 0.002 s | 0.002 s | ~11× vs CPU p50                |
| `solve_many` S=256, 1y hourly          | RTX 4060 FP64 | 0.025 s | 0.028 s | 0.029 s | ~10.3k series/s; ~165× vs loop |
| `solve_many` S=10000, 1y hourly        | RTX 4060 FP32 | 0.893 s | 1.017 s | 1.025 s | ~11.2k series/s; ~179× vs loop |
| CPU loop estimate (from S=8 → S=10000) | CPU           | 160 s   | —       | —       | 16.0 ms/series                 |

Reproduce scaling figure: [`examples/benchmark_scaling.py`](examples/benchmark_scaling.py).

---

## Validation

UTide reproduces NOAA’s **official published harmonic constants**. One year (2023) of hourly data at 39 NOAA stations vs accepted constants (~19-year record): median amplitude **2.2 %**, Greenwich phase **0.6°** (349 station/constituent pairs):

![UTide vs NOAA official harmonic constants](examples/noaa_validation.png)

[`examples/noaa_validation.py`](examples/noaa_validation.py) · `tests/test_noaa_validation.py`.

---

## Tidal datums

```python
import numpy as np
from utide import (
    solve,
    tidal_characteristics,
    tidal_characteristics_many,
    tidal_form_factor,
)

t = np.arange(24 * 30) / 24.0
h = 0.5 * np.sin(2 * np.pi * t / 0.5175)
X = np.column_stack([h, 0.8 * h])
coef = solve(t, h, lat=45.0, constit=["M2", "S2", "K1", "O1"], verbose=False)

c = tidal_characteristics(t, h)  # MHW, MLW, MTL, MTR, ED, FD
maps = tidal_characteristics_many(t, X)
F = tidal_form_factor(coef)  # (K1+O1)/(M2+S2)
F, regime = tidal_form_factor(coef, classify=True)
```

Datum set follows DHI [tide_analytics](https://github.com/DHI/tide_analytics) (independent NumPy/SciPy implementation).

---

## Examples

### Real station + datums

![Prediction vs observations and tidal datums](examples/real_station.png)

[`examples/real_station.py`](examples/real_station.py) · [`notebooks/real_station_example.ipynb`](notebooks/real_station_example.ipynb)

### NOAA network batch

![M2 amplitude and tidal form factor at 39 NOAA tide gauges](examples/noaa_tides.png)

One `solve_many` on 39 public-domain NOAA stations ([CO-OPS](https://tidesandcurrents.noaa.gov)). [`examples/gpu_batch_real.py`](examples/gpu_batch_real.py) · [`notebooks/gpu_batch_real_example.ipynb`](notebooks/gpu_batch_real_example.ipynb).

Synthetic grid (M2 co-amplitude): ![M2 amplitude/phase on a synthetic grid](examples/m2_grid.png) — [`examples/gpu_batch_grid.py`](examples/gpu_batch_grid.py).

### Satellite altimetry (Sunda Strait)

![Sentinel-6a / Jason-3n along-track altimetry](examples/altimetry_utide_demo.png)

373 along-track locations, 12 constituents; M2 vs DUACS (r = 0.976, rmsd 2.9 cm). [`examples/altimetry_sunda.py`](examples/altimetry_sunda.py).

### HF-radar surface currents

![WERA HF-radar current ellipses](examples/wera_ellipses_demo.png)

6,566 cells × 9 constituents — 1.9 s GPU vs 8.7 s CPU (RTX 4060). [`examples/hfradar_ellipses.py`](examples/hfradar_ellipses.py).

### Geodetic-phase CryoSat-2

![CryoSat-2 geodetic altimetry](examples/cryosat2_geodetic_demo.png)

212 × 0.25° cells, irregular samples, `gappy="ne"`. [`examples/geodetic_cryosat2.py`](examples/geodetic_cryosat2.py).

### Century tide gauge (San Francisco)

![127-year San Francisco hourly fit](examples/sanfrancisco_century_demo.png)

1,085,397 samples — 3.8 s GPU vs ~106 s CPU; MSL trend 1.96 mm/yr vs NOAA 1.94. [`examples/sanfrancisco_century.py`](examples/sanfrancisco_century.py).

### Atmospheric tides (ERA5)

![ERA5 S1/S2 over Indonesia](examples/era5_atm_tides_demo.png)

[`examples/era5_atm_tides.py`](examples/era5_atm_tides.py).

### CO-OPS network gaps

![NOAA CO-OPS station network](examples/coops_network_demo.png)

56 stations, per-station NaN patterns, one `solve_many(..., gappy="ne")`. [`examples/coops_network.py`](examples/coops_network.py).

### Hold-out prediction skill

![San Francisco hold-out skill](examples/sf_prediction_skill_demo.png)

Train 1900–2015, predict 2016–2026: **R² = 0.971, RMSE = 9.4 cm**. [`examples/sf_prediction_skill.py`](examples/sf_prediction_skill.py).

---

## Author / Maintainer

**Dhava Gautama** — Meteorologist / PMG Ahli Pertama, Stasiun Meteorologi Kelas I Maritim Merak, BMKG, Indonesia.

- Web: [https://dhava.my.id](https://dhava.my.id)
- GitHub: [@dhava-gautama](https://github.com/dhava-gautama)

Creator and maintainer of the **utide-gpu** backend (CuPy path, batched `solve_many` / `reconstruct_many`, MATLAB/t_tide parity surfaces, and tidal-datum analytics).

---

## Attribution

This project builds on:

- **Wesley Bowman** — [wesleybowman/UTide](https://github.com/wesleybowman/UTide) (Python UTide)
- **Daniel L. Codiga** — MATLAB UTide (2011)
- **Rich Pawlowicz et al.** — t_tide (2002)
- **DHI** — [tide_analytics](https://github.com/DHI/tide_analytics) (datum definitions inspiration)

See [Citation](#citation) for BibTeX.

---

## Citation

If you use utide-gpu, please cite this package and the upstream methods as appropriate. Machine-readable metadata: [`CITATION.cff`](CITATION.cff).

```bibtex
@software{utide_gpu,
  author = {Gautama, Dhava},
  title  = {utide-gpu: GPU-accelerated tidal harmonic analysis},
  year   = {2026},
  url    = {https://github.com/dhava-gautama/utide-gpu}
}
```

```bibtex
@techreport{Codiga2011,
  author      = {Codiga, Daniel L.},
  title       = {Unified Tidal Analysis and Prediction Using the
                 {UTide} Matlab Functions},
  institution = {Graduate School of Oceanography,
                 University of Rhode Island},
  number      = {2011-01},
  year        = {2011},
  address     = {Narragansett, RI},
  pages       = {59}
}
```

```bibtex
@article{Pawlowicz2002,
  author  = {Pawlowicz, Rich and Beardsley, Bob and Lentz, Steve},
  title   = {Classical tidal harmonic analysis including error
             estimates in {MATLAB} using {T\_TIDE}},
  journal = {Computers \& Geosciences},
  volume  = {28},
  number  = {8},
  pages   = {929--937},
  year    = {2002},
  doi     = {10.1016/S0098-3004(02)00013-4}
}
```
