"""Load the Week 3 parameter configuration and build the two input sets.

The paper's inputs are typed in ``config/bsm_params.toml``. My data-derived inputs are
read from the Week 2 point-in-time dataset on the valuation date, so they always match
the cleaned data and are never typed by hand.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data_sources.config import RAW_DIR, ROOT
from .bsm import ChooserInputs

CONFIG_PATH = ROOT / "config" / "bsm_params.toml"
FEATURES_PATH = ROOT / "data" / "processed" / "features_daily.parquet"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PATH)


@lru_cache(maxsize=1)
def load_fred_daily() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "fred_daily.csv", index_col="date", parse_dates=True)


def valuation_date(cfg: dict | None = None) -> pd.Timestamp:
    cfg = cfg or load_config()
    return pd.Timestamp(cfg["contract"]["valuation_date"])


def paper_inputs(cfg: dict | None = None) -> ChooserInputs:
    cfg = cfg or load_config()
    c, p = cfg["contract"], cfg["inputs"]["paper"]
    return ChooserInputs(spot=p["spot"], strike=c["strike"], choice_date=c["choice_date"], expiry=c["expiry"],
                         rate=p["rate"], div_yield=p["div_yield"], sigma=p["sigma"])


def data_inputs(cfg: dict | None = None, date=None) -> ChooserInputs:
    """Data-derived inputs: Week 2 features on the valuation date (or any other date)."""
    cfg = cfg or load_config()
    c, d = cfg["contract"], cfg["inputs"]["data"]
    row = load_features().loc[pd.Timestamp(date) if date is not None else valuation_date(cfg)]
    # prices are quoted in cents; the parquet stores the close as float32 (156.6999969)
    return ChooserInputs(spot=round(float(row[d["spot"]]), 2), strike=c["strike"], choice_date=c["choice_date"],
                         expiry=c["expiry"], rate=float(row[d["rate"]]), div_yield=float(row[d["div_yield"]]),
                         sigma=float(row[d["sigma"]]))


def source_value(kind: str, source: str, cfg: dict | None = None) -> float:
    """Value of one grid candidate on the valuation date.

    kind is "sigma", "rate" or "div_yield". source is "paper", a features_daily column,
    or (for rates) a FRED series name, read on the valuation date itself as in Week 1.
    """
    cfg = cfg or load_config()
    if source == "paper":
        return float(cfg["inputs"]["paper"][kind])
    t = valuation_date(cfg)
    feats = load_features()
    if source in feats.columns:
        return float(feats.loc[t, source])
    fred = load_fred_daily()
    if source in fred.columns:
        return float(fred.loc[t, source]) / 100.0
    raise KeyError(f"unknown {kind} source {source!r}")


def grid_candidates(cfg: dict | None = None) -> dict[str, dict[str, float]]:
    cfg = cfg or load_config()
    g = cfg["grid"]
    return {
        "sigma": {s: source_value("sigma", s, cfg) for s in g["sigma_sources"]},
        "rate": {s: source_value("rate", s, cfg) for s in g["rate_sources"]},
        "div_yield": {s: source_value("div_yield", s, cfg) for s in g["div_yield_sources"]},
    }


def sweep(name: str, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    s = cfg["sweeps"][name]
    n = int(round((s["stop"] - s["start"]) / s["step"])) + 1
    return np.round(s["start"] + s["step"] * np.arange(n), 10)
