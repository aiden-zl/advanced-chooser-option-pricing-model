<img src="assets/icon.svg" width="64" height="64" alt="">

# Advanced Chooser Option Pricing Model

[![Data and model pipeline](https://github.com/aiden-zl/advanced-chooser-option-pricing-model/actions/workflows/preprocessing.yml/badge.svg)](https://github.com/aiden-zl/advanced-chooser-option-pricing-model/actions/workflows/preprocessing.yml)

An 8-week project that rebuilds the Black-Scholes-Merton chooser option model from
Huang, Wang & Wan (2021), *Exploration of JPMorgan Chooser Option Pricing*, using
real-world data, then extends it with machine-learning volatility and pricing models.
The underlying asset is JPMorgan Chase (`JPM`), studied over 2018–2024.

## Weekly deliverables

Each week ships source code (in this repo), figures and PDF reports under `deliverables/weekN/`.

| Week | Module | Deliverables |
|------|--------|--------------|
| 1 | Data source design & initial collection | [Data specification (PDF)](deliverables/week1/data_specification.pdf) · [Lab report (PDF)](deliverables/week1/lab_report.pdf) · [figures](deliverables/week1/figures) · raw dataset in [`data/raw/`](data/raw) |
| 2 | Data preprocessing & feature engineering | [Feature documentation (PDF)](deliverables/week2/feature_documentation.pdf) · [Lab report (PDF)](deliverables/week2/lab_report.pdf) · [figures](deliverables/week2/figures) · cleaned dataset in [`data/processed/`](data/processed) (1,761 days × 22 features, CSV + Parquet) · [scheduled pipeline](.github/workflows/preprocessing.yml) · addendum (added in Week 3): data-quality rules and feature stability ([`src/pipeline/quality.py`](src/pipeline/quality.py)) |
| 3 | Original BSM model replication | [Lab report (PDF)](deliverables/week3/lab_report.pdf) · [model notebook](notebooks/week3_bsm_model.ipynb) · [validation notebook](notebooks/week3_validation.ipynb) · [parameter config](config/bsm_params.toml) · [figures](deliverables/week3/figures) · results in [`data/processed/week3/`](data/processed/week3) |
| 4 | Baseline model performance evaluation | [Lab report (PDF)](deliverables/week4/lab_report.pdf) · [Benchmark documentation (PDF)](deliverables/week4/benchmark_documentation.pdf) · [Supplement: benchmark uncertainty (PDF)](deliverables/week4/supplement.pdf) · [optimized pricing code](src/models/pricing.py) · [figures](deliverables/week4/figures) · results in [`data/processed/week4/`](data/processed/week4) |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Week 2: rebuild the feature dataset from the committed raw files (offline, no keys)
python -m src.pipeline.run      # 10 validation checks, writes data/processed/
python -m pytest -q             # 26 offline tests (look-ahead, model, data quality)
python -m src.week2_figures     # Week 2 figures
python -m src.pipeline.quality  # Week 2 addendum: 13 data-quality rules, feature stability

# Week 3: BSM chooser model (offline, no keys)
python -m src.week3_run         # prices, 540-combination parameter grid, 18 validation checks
python -m src.week3_figures     # Week 3 figures
python -m src.build_notebooks   # execute both notebooks, export HTML copies

# Week 4: synthetic chooser benchmark and BSM error metrics (offline, no keys)
python -m src.week4_run         # benchmark from the committed implied-vol table, MAE/RMSE, checks
python -m src.week4_figures     # Week 4 figures
python -m src.week4_supplement --figures  # Week 4 supplement: benchmark sensitivity + sentiment test (full run needs cached option bars)

# Week 1: re-download raw data (needs API keys; overwrites the committed raw files)
cp .env.example .env            # add free FRED and Alpha Vantage API keys
python -m src.pull_all          # test APIs, pull 2018-2024 raw data, run 23 validation checks
python -m src.pull_week2        # Week 2 raw additions (only fetches files that are missing)
python -m src.pull_week4        # Week 4: 2023-26 market data + listed JPM option bars (free Massive key, ~4 h)
python -m src.pull_week4 --fill # second pass for days whose long-dated options did not trade
python -m src.pull_week4 --bars # exact reproduction: bars for the committed 1,221-contract list (~5 h)
python -m src.week4_run --build # rebuild data/processed/week4/option_iv.csv from the cached option bars

# Rebuild a PDF (LaTeX; brew install tectonic)
tectonic -X compile deliverables/week2/lab_report.tex
```

The Week 3 digitizer needs the paper's PDF and poppler: `python -m src.paper_reference paper.pdf`.

Test a single connection: `python -m src.data_sources.yahoo`, `... .fred`, `... .alpha_vantage` or `... .gdelt`.

## Layout

```
src/data_sources/   API connection modules (Yahoo Finance, FRED, Alpha Vantage, GDELT) + config.py
src/pull_all.py     Week 1 pull + 23 validation checks, writes data/raw/manifest.json
src/pull_week2.py   Week 2 raw additions (warm-up, first releases, GDELT, weekly closes) + 16 checks
src/pipeline/       Week 2 cleaning (clean.py), features (features.py), runner + checks (run.py), quality.py
src/models/         Week 3 BSM chooser model (bsm.py), parameter loading (params.py), Week 4 vectorized pricing,
                    implied volatility and American binomial tree (pricing.py)
src/week3_run.py    Week 3 experiments and 18 validation checks; src/paper_reference.py digitizes the paper
src/week4_run.py    Week 4 synthetic chooser benchmark, error metrics, limitation analysis, checks
config/             bsm_params.toml: contract terms, input sets, simulation and grid settings
notebooks/          Week 3 model and validation notebooks (executed)
data/reference/     the paper's Table 3 and Figures 2-6, digitized from its PDF
tests/              offline tests (no network, no keys)
data/raw/           raw source files, saved as received and never edited
data/processed/     cleaned point-in-time feature dataset, dictionary and cleaning log
deliverables/       weekly PDFs, their LaTeX sources and figures
```

Week 4 listed-option prices come from the Massive (formerly Polygon.io) free tier, which covers about
two years, so Week 4 is scored on Dec 2024 to Dec 2026. The raw option bars stay in the gitignored
`data/cache/`; the repo holds only derived tables (implied volatilities, benchmark, errors).

API keys live only in `.env`, which is gitignored. Never commit it. The GitHub Actions
pipeline runs on the committed raw files and needs no keys.
