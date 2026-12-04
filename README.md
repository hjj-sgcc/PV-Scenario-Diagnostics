# Probability Attainability and Distribution Fidelity in Multi-Site Photovoltaic Scenario Reduction for Distribution Network Analysis

Research code accompanying the manuscript submitted for consideration in *Sustainable Energy, Grids and Networks* (SEGAN). This repository is a **code-only release candidate**. It does not contain measured PV data, prepared measurement matrices, representative-date lists, calibrated probabilities, power-flow caches, or saved experimental results. No publication or acceptance is implied.

## Scope

The original numerical routines implement fixed-support probability attainability, the four-component probability-floor decomposition, event-optimal weight ranges, near-lexicographic MMD calibration, marginal/joint-event diagnostics, representative-day selection and repair, and a Baran–Wu 33-bus AC-flow example. Scripts for bandwidth and energy-discrepancy sensitivity, critical-event tolerances, chronological analysis and Yulara completeness analysis are included. The original experiment stages retain their historical filenames (`r3`, `r4`, `segan_s1`, etc.) to preserve traceability. Two new entry points support clean execution without any distributed measurements.

## Installation and synthetic smoke test

Use Python 3.13.5 and the pinned packages in `requirements.txt`.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test constructs artificial inputs in memory. It checks the LP dual bound, event-constrained QP, IEEE 33-bus benchmark, selection/calibration pipeline and probability sums. It does not recreate any empirical paper result.

## Route A — new fit on your own prepared data

Provide a CSV with one unique synchronized date per row and 24 numeric hourly values per site, ordered site-major (all 24 hours of site 1, then all 24 hours of site 2, etc.). Only profile columns should be numeric. See [input specification](docs/REPRODUCTION.md). Example commands (replace the path with your authorized local file):

```bash
python code/refit_panel.py data/GEFCom2014.csv --k 6 --fold 0 --out results/refit_gefc_k6
python code/refit_panel.py data/Romania.csv --k 10 --fold chron --grid --out results/refit_rom_k10
```

This entry point refits PAM, CCS-multi, LexShell, M9Nested and three candidate-budget-matched random searches, computes six principal weighting strategies and 32 random-direction LP solutions per support, and evaluates conditional joint-event errors. `--grid` additionally evaluates an illustrative stress feeder (2, 3 or 5 sites). Output files contain the newly fitted supports, weights and metrics. This is a fresh analysis; it does not reproduce historical support choices by assumption. The chronological recipe is used for all new fits. The original article uses frozen interleaved supports and chronological refits; use Route B for the exact paper panel.

## Route B — paper-number replay with separately supplied inputs

The authors' frozen research archive is not included. Obtain authorized access to its `data/` and `results/` directories, including support metadata and derived records. Run:

```bash
python run_reproduction.py --archive /path/to/extracted/private_archive --work /path/to/new_empty_workdir --mode verify
```

The runner copies only local authorized inputs into a new work directory, then re-solves diagnostic LPs, re-evaluates saved weights, regenerates the repair, bandwidth and energy-discrepancy results, and writes a log. The input archive remains unchanged. Use `--mode incremental` to run only the S7/S8 bandwidth/repair/final diagnostic stages. For independent regeneration of the five principal feeder caches from the prepared matrices, use `python code/rebuild_main_flows.py` in a working copy containing `data/`. The original boundary and variable-load scripts compute their own additional power flows.

This is **not** a raw-record-to-all-tables one-click workflow: the historical 492-support archive, frozen interleaved selected dates, Yulara sample-count audit and some intermediate experimental inputs are required for exact paper-number replay. Original raw-download preprocessing and historical development support generation are not fully contained in the recovered archive. Refit and audit entry points are distinguished deliberately. See [REPRODUCTION.md](docs/REPRODUCTION.md) for dependencies, stage ordering and scope.

## Data sources and reuse

- GEFCom2014: Hong et al., *International Journal of Forecasting* (2016), https://doi.org/10.1016/j.ijforecast.2016.02.001
- Romanian two-site PV dataset: https://github.com/upb-nlp/PV-Generation-Dataset (check the exact version and applicable license).
- Yulara: Desert Knowledge Australia Solar Centre, https://www.dkasolarcentre.com.au/download?location=yulara (check provider terms; access for download does not necessarily permit redistribution).

Please contact the corresponding author for the precise input version and research records, subject to data-use restrictions. The public code-only release must not be represented as a public deposit of the underlying measurements. No third-party data license is granted here. Authors should confirm the institutional permission and code license before public release; this staging package does not assign a new license on their behalf.

## Citation and status

Please cite the accompanying manuscript by Junjun Huang, Xiaodong Yin, Junjie Liu, Jiahao Sun and Wenbo Sun, titled above. Add the journal DOI once it exists. Code was developed with AI assistance as disclosed in the manuscript; the numerical routines and archived output checks provide the computational basis for the reported results. The final author-approved release, including licensing and data access arrangements, remains the authors' responsibility.
