#!/usr/bin/env python3
"""Plot daily India-total actual vs one or more forecast.py --grain overall backtests.

Usage:
  python plot_total.py --run "label=path/backtest.tsv" [--run ...] --out chart.png --title "..."
The first run's actuals are plotted; each run's WAPE and bias go in the legend.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACTUAL = "#257de0"
FORECASTS = ["#f47230", "#00b894", "#6a4ce2"]   # categorical slots 2, 3, 7
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="India total: daily actual vs forecast")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    runs = []
    for r in args.run:
        label, path = r.split("=", 1)
        b = pd.read_csv(path, sep="\t", parse_dates=["ship_day"])
        runs.append((label, b.groupby("ship_day")[["actual_units", "forecast_units"]].sum()))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(13, 5.2))
    act = runs[0][1]["actual_units"]
    ax.plot(act.index, act, color=ACTUAL, lw=2,
            label=f"Actual ({act.sum():,.0f} units)", zorder=3)
    for (label, d), color in zip(runs, FORECASTS):
        w = (d.actual_units - d.forecast_units).abs().sum() / d.actual_units.sum()
        bias = d.forecast_units.sum() / d.actual_units.sum() - 1
        ax.plot(d.index, d.forecast_units, color=color, lw=2,
                label=f"{label}: WAPE {w:.3f}, bias {bias:+.0%}")
    ax.set_title(args.title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylabel("units / day", color=TEXT2)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper left", frameon=False)
    if args.note:
        ax.text(0.0, -0.14, args.note, transform=ax.transAxes, color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
