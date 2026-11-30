"""Reference results from Huang, Wang & Wan (2021), saved as CSV for Week 3 validation.

The paper reports no chooser price. What it does report is:

* Table 3: ten simulated paths (S at T1, the choice, S at T2, the payoff), typed below.
* Figure 2: 2,500 simulated T2 prices with their call and put payoffs.
* Figures 3-6: European call and put values as sigma, K, r and q change (80 points each).

The figures are vector graphics, so every marker's exact position is stored in the PDF.
This script converts the relevant pages to SVG with poppler's ``pdftocairo``, reads the
marker centres and the chart gridlines, and maps pixels to data values. The paper PDF is
not in the repository (copyright), so the outputs are committed instead.

Usage:  python -m src.paper_reference /path/to/EMSD2021-93-102.pdf
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data_sources.config import ROOT

REF_DIR = ROOT / "data" / "reference"

# Table 3 of the paper, typed from the PDF: (S_T1, choice, S_T2, payoff)
TABLE3 = [
    (118.33, "PUT", 116.77, 33.23), (222.63, "CALL", 192.89, 42.89), (186.53, "CALL", 192.94, 42.94),
    (164.08, "CALL", 148.77, 0.00), (159.09, "CALL", 116.78, 0.00), (186.73, "CALL", 128.12, 0.00),
    (106.61, "PUT", 90.52, 59.48), (163.06, "CALL", 179.61, 29.61), (129.26, "PUT", 144.82, 5.18),
    (115.41, "PUT", 136.50, 13.50),
]

ORANGE, YELLOW = "92.93", "100%, 75.28"   # "call" and "put" series colours in the PDF
GRID_COLOURS = ("85.0891", "74.899")       # light grey gridlines and the darker axis line

# figure: (pdf page, svg y-window of the plot, x-axis [px, value] pairs, y-axis [px, value] pairs,
#          x grid step for snapping, x variable name)
# Pixel anchors are the gridline positions printed by --inspect; values are the tick labels.
FIGS = {
    "fig2": (5, (230, 315), [(229.50, 0.0), (376.31, 500.0)], [(309.21, 0.0), (235.50, 300.0)], None, "s_T2"),
    "fig3": (6, (250, 350), [(213.86, 0.0), (377.98, 1.0)], [(340.19, 0.0), (261.87, 60.0)], 0.01, "sigma"),
    "fig4": (6, (630, 750), [(214.22, 0.0), (388.11, 500.0)], [(730.52, 0.0), (644.47, 350.0)], 5.0, "strike"),
    "fig5": (7, (560, 655), [(219.19, 0.0), (387.45, 0.10)], [(648.06, 0.0), (566.27, 30.0)], 0.001, "rate"),
    "fig6": (8, (370, 485), [(211.10, 0.0), (381.04, 0.10)], [(478.90, 0.0), (379.32, 25.0)], 0.001, "div_yield"),
}

_PATH = re.compile(r'<path[^>]*stroke-width="([\d.]+)"[^>]*stroke="(rgb\([^)]*\))"[^>]*d="([^"]*)"'
                   r'[^>]*transform="matrix\(([^)]*)\)"')
_NUM = re.compile(r"-?[\d.]+(?:e-?\d+)?")


def _svg(pdf: Path, page: int, tmp: Path) -> str:
    out = tmp / f"p{page}.svg"
    subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(out)], check=True)
    return out.read_text()


def _markers(svg: str, y_window) -> dict[str, np.ndarray]:
    """Centres of the circular markers (closed paths) of each series colour."""
    out = defaultdict(list)
    for _, col, d, m in _PATH.findall(svg):
        if "Z" not in d or any(g in col for g in GRID_COLOURS):
            continue
        a, _, _, dd, tx, ty = map(float, m.split(","))
        nums = list(map(float, _NUM.findall(d)))
        xs, ys = nums[0::2], nums[1::2]
        cx, cy = a * (min(xs) + max(xs)) / 2 + tx, dd * (min(ys) + max(ys)) / 2 + ty
        if not y_window[0] < cy < y_window[1]:
            continue  # legend markers sit outside the plot area
        series = "call" if ORANGE in col else "put" if YELLOW in col else None
        if series:
            out[series].append((cx, cy))
    return {k: np.array(v) for k, v in out.items()}


def _linmap(pairs):
    (p0, v0), (p1, v1) = pairs
    return lambda p: v0 + (np.asarray(p) - p0) * (v1 - v0) / (p1 - p0)


def digitize(pdf: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, fig2 = [], None
    with tempfile.TemporaryDirectory() as tmp:
        svgs = {}
        for name, (page, ywin, xax, yax, step, var) in FIGS.items():
            svg = svgs.setdefault(page, _svg(pdf, page, Path(tmp)))
            m = _markers(svg, ywin)
            fx, fy = _linmap(xax), _linmap(yax)
            if name == "fig2":
                c, p = m["call"], m["put"]
                fig2 = pd.DataFrame({"s_T2": fx(c[:, 0]), "call_payoff": fy(c[:, 1]), "put_payoff": fy(p[:, 1]),
                                     "s_T2_from_put_series": fx(p[:, 0])})
                continue
            for series in ("call", "put"):
                pts = m[series]
                x_raw = fx(pts[:, 0])
                x = np.round(np.round(x_raw / step) * step, 6)
                for xr, xs, y in zip(x_raw, x, fy(pts[:, 1])):
                    rows.append({"figure": name, "variable": var, "series": series, "x": xs,
                                 "x_raw": round(float(xr), 6), "value": round(float(y), 4)})
    figs = pd.DataFrame(rows).sort_values(["figure", "series", "x"]).reset_index(drop=True)
    return figs, fig2.round(4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf", type=Path, help="path to the paper PDF")
    args = ap.parse_args()
    REF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TABLE3, columns=["s_T1", "choice", "s_T2", "payoff"]).to_csv(REF_DIR / "paper_table3.csv", index=False)
    figs, fig2 = digitize(args.pdf)
    figs.to_csv(REF_DIR / "paper_figs3to6_digitized.csv", index=False)
    fig2.to_csv(REF_DIR / "paper_fig2_simulated.csv", index=False)
    snap = (figs.x - figs.x_raw).abs().groupby(figs.figure).max()
    print(f"Table 3: {len(TABLE3)} rows; Figure 2: {len(fig2)} points; Figures 3-6: {len(figs)} points")
    print("Largest snap distance per figure (x units):", snap.round(5).to_dict())


if __name__ == "__main__":
    main()
