#!/usr/bin/env python3
"""Plot daily India-total actual vs one or more forecast.py --grain overall backtests.

Usage:
  python plot_total.py --run "label=path/backtest.tsv" [--run ...] --out chart.png --title "..."
The first run's actuals are plotted; each run's WAPE and bias go in the legend.

--inventory adds two panels below, from build_inventory.py's stock_total_daily.tsv:
  stock on hand, all sites: two estimates (the client data has one stock snapshot,
    so daily stock is rebuilt): received - shipped counted forward from zero, and
    counted back from the 26 Nov 2026 snapshot. Unrecorded outflows (transfers,
    returns to vendor, expiry) make the forward line read high.
  share of recent demand at out-of-stock items: items (site x SKU) that sold in the
    prior 28 days but have no stock by the records; their share of those units.
"""
import os
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import patheffects  # noqa: E402
import pandas as pd  # noqa: E402

ACTUAL = "#257de0"
FORECASTS = ["#f47230", "#00b894", "#6a4ce2"]   # categorical slots 2, 3, 7
STOCK_FWD, STOCK_BACK = "#008a17", "#f2a600"     # categorical slots 6, 4
OOS = "#ec4647"                                  # categorical slot 8
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
HERE = os.path.dirname(os.path.abspath(__file__))


def load_stock(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="	", parse_dates=["ship_day"]).set_index("ship_day")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="India total: daily actual vs forecast")
    ap.add_argument("--note", default="")
    ap.add_argument("--inventory", nargs="?",
                    const=os.path.join(HERE, "data", "client", "stock_total_daily.tsv"),
                    default=None, help="Add stock panels (optional path to build_inventory.py's "
                                       "stock_total_daily.tsv)")
    ap.add_argument("--single", action="store_true",
                    help="With --inventory: one chart. Stock (back from the snapshot) is a shaded "
                         "area behind the sales lines, labelled in units; it has no axis of its own")
    args = ap.parse_args()

    runs = []
    for r in args.run:
        label, path = r.split("=", 1)
        b = pd.read_csv(path, sep="\t", parse_dates=["ship_day"])
        runs.append((label, b.groupby("ship_day")[["actual_units", "forecast_units"]].sum()))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2})
    if args.inventory and args.single:
        fig, ax = plt.subplots(figsize=(13, 6))
    elif args.inventory:
        fig, (ax, ax_inv, ax_oos) = plt.subplots(3, 1, figsize=(13, 9.6), sharex=True,
                                                 gridspec_kw={"height_ratios": [2.2, 1, 1]})
    else:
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
    bottom = ax
    if args.inventory and args.single:
        st = load_stock(args.inventory).reindex(act.index)["stock_lower"]
        top = max(act.max(), runs[0][1]["forecast_units"].max()) * 1.08
        ax.set_ylim(0, top)
        scale = 0.75 * top / st.max()         # stock fills up to 75% of the plot height
        ax.fill_between(st.index, 0, st * scale, color=STOCK_BACK, alpha=0.18, lw=0, zorder=1,
                        step="mid")
        # Label stock at the start, after each delivery (jump > 5% of stock), and at the end.
        jumps = list(st.index[st.diff() > 0.05 * st.max()]) + [st.dropna().index[-1]]
        pts = [st.index[0]]
        for day in jumps:                     # deliveries on nearby days share one label
            if (day - pts[-1]).days <= 4:
                pts[-1] = day
            else:
                pts.append(day)
        for i, day in enumerate(pts):
            v = st.loc[day]
            ax.annotate(f"{v / 1000:.1f}k", (day, v * scale), xytext=(0, 3),
                        textcoords="offset points", ha="right" if i == len(pts) - 1 else "left",
                        fontsize=8, color="#8a6400", zorder=5,
                        path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
        from matplotlib.patches import Patch
        h, l = ax.get_legend_handles_labels()
        h.append(Patch(color=STOCK_BACK, alpha=0.3))
        l.append("Stock on hand, all sites (labels in units; counted back from 26 Nov snapshot)")
        ax.legend(h, l, loc="upper left", frameon=False)
    elif args.inventory:
        st = load_stock(args.inventory).reindex(act.index)
        for col, color, label in [("stock_upper", STOCK_FWD, "received - shipped"),
                                  ("stock_lower", STOCK_BACK, "back from 26 Nov snapshot")]:
            ax_inv.plot(st.index, st[col], color=color, lw=2)
            last = st[col].dropna()
            ax_inv.annotate(f"{label}: {last.iloc[-1]:,.0f}", (last.index[-1], last.iloc[-1]),
                            xytext=(-4, 8), textcoords="offset points", ha="right",
                            color=TEXT, fontsize=9)
        ax_inv.set_title("Stock on hand, all sites (two estimates: no daily stock data, "
                         "one snapshot on 26 Nov)", loc="left", fontsize=10, color=TEXT)
        ax_inv.set_ylabel("units", color=TEXT2)
        ax_inv.set_ylim(bottom=0)
        ax_inv.grid(axis="y", color=GRID, lw=0.8)
        ax_inv.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

        ax_oos.plot(st.index, 100 * st["oos_demand_share"], color=OOS, lw=2)
        ax_oos.set_title("Share of recent demand at out-of-stock items (sold in prior 28 days, "
                         "no stock by the records)", loc="left", fontsize=10, color=TEXT)
        ax_oos.set_ylabel("% of units", color=TEXT2)
        ax_oos.set_ylim(0, max(40, 100 * st["oos_demand_share"].max() * 1.1))
        ax_oos.grid(axis="y", color=GRID, lw=0.8)
        ax_oos.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        bottom = ax_oos
    if args.note:
        bottom.text(0.0, -0.2 if args.inventory and not args.single else -0.14, args.note,
                    transform=bottom.transAxes, color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
