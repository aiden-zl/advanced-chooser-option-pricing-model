"""Week 2 addendum tests: data-quality rules and feature-stability outputs."""

import numpy as np
import pandas as pd

from src.pipeline.quality import longest_flat_run, psi, run


def test_all_quality_rules_pass():
    rep = run(write=False)["report"]
    assert rep["rules_passed"] == rep["rules_total"], [r for r in rep["rules"] if not r["passed"]]


def test_psi_basics():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02                     # same distribution: stable
    assert psi(a, b + 1.0) > 0.25               # shifted by one standard deviation: large shift


def test_flat_run():
    assert longest_flat_run(pd.Series([1, 1, 2, 2, 2, 3])) == 3


def test_split_is_time_ordered_70_15_15():
    sp = run(write=False)["report"]["split"]
    assert sp["train"][1] < sp["validation"][0] and sp["validation"][1] < sp["test"][0]
    assert (sp["train"][2], sp["validation"][2], sp["test"][2]) == (1233, 264, 264)
