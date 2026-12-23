# GHOST (**G**aussian-process, **H**armonic-Oscillation, and **S**elf-correlation **T**oolkit)

GHOST is a desktop Python tool for inspecting stellar light curves and rotation periods. The current desktop version is **GHOST_V0_3.py**, based on the existing Tkinter application.

- ACF, BGLS, classical Lomb–Scargle (LS), generalized Lomb–Scargle (GLS), and FFT searches, for full or half sectors.
- Ranked peaks and phase plots at P/2, P, and 2P, with a manually editable inspection period.
- Median aggregation by default, with mean available. Batch star periods combine estimates within each sector, then combine sector values with equal sector weight.
- Rossby numbers from Noyes1984 (B−V), Wright2011 (V−Ks), or Cranmer & Saar2011 (effective temperature), using manual or queried inputs.
- CSV, JSON, and figure exports; optional GP fitting retained from v0.1.

## v0.3: period scatter

Select all light curves for the stars of interest, verify their member and sector IDs, then use **Batch → Analyze Selected LCs**. In **Final star summary**, double-click a star or choose it in **Period distribution**. Export the final star table for one row per star; use **Save distribution** for a PNG or PDF. Single-file CLI analysis cannot measure repeatability across sectors.

For each star, reduce finite positive raw method/segment estimates within each known sector by median (default) or mean. Multiple reductions and half sectors contribute within a sector only. Each sector then has equal weight. Padded numeric sector labels are normalized. Combined estimates, GP fits and secondary peaks are excluded.

- `prot`: median of sector medians or mean of sector means, in days.
- `prot_std`: sample standard deviation of those sector values about their arithmetic mean (N−1 denominator), in days. This is repeatability, not uncertainty on the median. Blank with fewer than two usable sectors. `std_prot` is the legacy alias.
- `prot_mad` and `prot_iqr`: unscaled median absolute deviation and interquartile range of sector values (days). `prot_relative_std` is the dimensionless ratio of scatter to period.
- `prot_std_all`: scatter of the individual estimates; these are correlated. `prot_std_ls`, etc. use one value per sector for the named method. `prot_std_methods` measures scatter across the resulting method centers. All standard deviations require two contributing values.
- `n_measurements` and `n_sectors_used`: contributing estimates and sectors.

The histogram counts estimates, so heavily sampled sectors may dominate it. The lower panel shows individual estimates (overlap possible) and one diamond per sector. The dashed line can fall between two peaks. No harmonic is automatically corrected.

Run `python demo_v03.py` to create four synthetic CSV light curves, a scatter summary, a measurements table and a plot under `demo_output/`. The injected 5-day signal has a stronger 2.5-day harmonic in the first two sectors. Select only the four Demo_s*.csv files when testing the GUI.

## Server / no display

Keep **GHOST_V0_3_server.py** and **GHOST_V0_3.py** together. Install the same requirements as below. The server entry point always uses Matplotlib Agg, never opens Tk, and prints help with `--help`. It works on local files; no archive download or catalog query runs in batch mode.

```sh
python -m pip install -r requirements.txt
python GHOST_V0_3_server.py --input /data/NYMG --output runs/NYMG --dry-run
python GHOST_V0_3_server.py --input /data/NYMG --output runs/NYMG --methods ACF,BGLS,GLS --segment all --aggregation median --workers 4
```

Inspect **inventory.csv** after the dry run. Verify member IDs and sectors before starting a large job. Supply one or more directories after `--input`; all are searched recursively. Use separate output folders per sample, especially if identifiers overlap. Supported extensions: .fits, .fit, .fts, .fz, .csv, .txt, .tsv, .dat. Limit discovery with e.g. `--pattern '*.fits'`. Keep unrelated tables out of input folders. Use `--limit 20` with a separate pilot output to estimate resource usage. Default: one worker, five methods, all segments, 0.1–13 d. Lower `--pmax` for short baselines. Use only as many processes as allocated. Workers discard full spectra after measurement; compact results and final tables still scale with sample size.

For custom names or Gaia IDs, use `--manifest targets.csv` instead of `--input`. Paths may be absolute or relative to the manifest. Preserve IDs as strings. Example:

```csv
path,member_id,sector,lc_source
lc/a.csv,L 34-26,6,QLP
lc/b.fits,L 34-26,33,SPOC
```

Use a dedicated output folder outside the source tree. Repeat the command with **--resume** after interruption. A local SQLite checkpoint commits every 25 files and on normal shutdown; successful results are reused by absolute path, size, modification time, version and analysis options. Failed inputs are retried. Use a fresh directory if content changed without size or timestamp changes. Never run simultaneous jobs into one folder. CSVs are rebuilt for the current inputs after processing. Use a fresh output for different samples; old optional PNGs are not removed.

- **stars.csv**: one row per normalized member including `prot`, `prot_std`, and sector counts. Check `n_sectors_used` before interpreting blanks.
- **lightcurves.csv**, **measurements.csv**: per-file status and individual segment/method measurements. As in the desktop export, `method` identifies the segment and `note` identifies the algorithm.
- **issues.csv**: failed files, unavailable periods, or missing grouping metadata. Exit 1 means some files need review; successful files are retained. Inspect measurements for partial method failures. Exit 2 indicates invalid arguments.
- **settings.json**, **inventory.csv**, **checkpoint.sqlite**: run configuration, input list and restart data. Add `--plots` for per-star distribution PNGs.
- For single-file diagnostics, optional GP or Rossby calculations use `python GHOST_V0_3_server.py single --file lc/a.csv --period-method GLS --output results/a`. See `single --help`.

## Run

Use Python 3.11 or 3.12. From this repository's root:

```sh
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead: source .venv/bin/activate
python -m pip install -r requirements.txt
python GHOST_V0_3.py
```

Tkinter must be included with your Python installation (on Ubuntu, install `python3-tk`). No server is required. The earlier `stellar-lc-platform/` web scaffold is retained for future work; it is separate from this desktop release.

Load a FITS, CSV, or text light curve, verify its member ID and sector, choose methods and bounds, and click **Calculate Selected Periods**. Open **Peaks & phase** to select a method/segment and inspect competing peaks. A fold-period edit changes the diagnostic only; it does not overwrite measured periods. Rossby controls let you select the calibration, period source, and manual inputs or query the required catalog inputs.

CSV example (time in days; optional positive flux uncertainty):

```csv
time,flux,flux_err
0.0,1.001,0.001
0.02,1.003,0.001
```

This illustrates the format; supply a real time series with enough samples and baseline for the requested period range. TESS-style FITS tables are supported through Astropy. Some additional mission formats need optional `lightkurve`.

## Command line

```sh
python GHOST_V0_3.py --file lightcurve.csv --period-method LS,GLS,FFT --segment all --pmin 0.2 --pmax 10 --aggregation median --output results/star
python GHOST_V0_3.py --file lightcurve.csv --period-method GLS --fold-period 4.2 --calculate-rossby --rossby-relation Wright2011 --v-ks 2.0 --output results/star
```

To query instead of entering a color, add `--calculate-rossby --query-photometry --member-id "HD 189733"` and select `--rossby-relation`. Cranmer2011 uses `--teff` in kelvin. Catalog failures are reported; manual inputs remain available.

Outputs include an overview PNG, measurements CSV, JSON with settings and provenance, ranked-peaks CSV, phase-comparison PNG, and folded-light-curve CSV. GP fitting is opt-in with `--run-gp`; optional backends/sampling require `celerite2`/`emcee`. See `--help` for all settings.

## Scientific notes and validation

See [SCIENCE.md](SCIENCE.md) for definitions, references, aggregation details, and limitations. A harmonic flag is a prompt for inspection, not a confirmed alias or a significance test. Rossby values depend on calibration and are not automatically corrected for extinction or young-star evolution.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

Tests cover synthetic period recovery, harmonic diagnostics, FFT sampling restrictions, phase folding, reference turnover times, catalog-response fixtures, aggregation, and CLI exports. Plotting and CLI execution were checked headlessly. Interactive desktop behavior and live SIMBAD/IRSA access still need a local smoke test; network catalog checks did not succeed in the development environment. Optional GP backends were not revalidated in this update.
