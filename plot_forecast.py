#!/usr/bin/env python3
"""Plot actual vs forecast for the recommended DocPharma setup (test window only).

Figure 1: WAPE by grain (how accurate a daily number is at each level).
Figure 2: daily actual vs forecast for India, each region, one PIN area, one PIN.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ACTUAL, FORECAST = "#257de0", "#f47230"          # categorical slots 1 and 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})


def wape(x):
    return (x.actual_units - x.forecast_units).abs().sum() / x.actual_units.sum()


def daily(b, mask=None):
    s = b if mask is None else b[mask]
    return s.groupby("ship_day")[["actual_units", "forecast_units"]].sum()


def panel(ax, d, title):
    ax.plot(d.index, d.actual_units, color=ACTUAL, lw=2, label="Actual")
    ax.plot(d.index, d.forecast_units, color=FORECAST, lw=2, label="Forecast")
    bias = d.forecast_units.sum() / d.actual_units.sum() - 1
    ax.set_title(f"{title}   WAPE {wape(d):.2f} · bias {bias:+.0%}", loc="left")
    ax.set_ylabel("units / day")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", default=os.path.join(
        HERE, "forecast_runs", "final", "topdown_D_rw56.tsv"))
    ap.add_argument("--region-map", default=os.path.join(HERE, "data", "client", "region_map.tsv"))
    ap.add_argument("--area", default="110")
    ap.add_argument("--pin", default=None, help="Default: the PIN with most test units")
    ap.add_argument("--outdir", default=os.path.join(HERE, "forecast_runs", "final", "plots"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    b = pd.read_csv(args.backtest, sep="\t", dtype={"postal_code": str},
                    usecols=["postal_code", "ship_day", "actual_units", "forecast_units"])
    b["ship_day"] = pd.to_datetime(b["ship_day"])
    rm = pd.read_csv(args.region_map, sep="\t", dtype=str).set_index("postal_code")["region"]
    b["region"] = b["postal_code"].map(rm)
    pin = args.pin or b.groupby("postal_code").actual_units.sum().idxmax()

    # --- Figure 1: WAPE by grain --------------------------------------------
    grains = [
        ("India total × day", ["ship_day"]),
        ("Region × day", ["region", "ship_day"]),
        ("3-digit PIN area × day", [b.postal_code.str[:3], "ship_day"]),
        ("PIN × week", ["postal_code", b.ship_day.dt.to_period("W")]),
        ("PIN × day", ["postal_code", "ship_day"]),
    ]
    vals = [wape(b.groupby(k)[["actual_units", "forecast_units"]].sum()) for _, k in grains]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = range(len(grains))[::-1]
    ax.barh(list(y), vals, color=ACTUAL, height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v + 0.02, yi, f"{v:.2f}", va="center", color=TEXT)
    ax.set_yticks(list(y), [g for g, _ in grains])
    ax.axvline(1.0, color=TEXT2, lw=1, ls="--")
    ax.text(1.01, -0.45, "forecast 0 every day = 1.0", color=TEXT2, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("WAPE (lower is better)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title("How accurate is a daily forecast at each level? "
                 "(test 1 Sep – 26 Nov 2026)", loc="left")
    fig.tight_layout()
    f1 = os.path.join(args.outdir, "wape_by_grain.png")
    fig.savefig(f1, dpi=150)

    # --- Figure 2: actual vs forecast ----------------------------------------
    panels = [(daily(b), "India total")]
    panels += [(daily(b, b.region == r), n) for r, n in
               [("BLR", "Bangalore (560)"), ("NCR", "Delhi NCR"), ("REST", "Rest of India")]]
    panels += [(daily(b, b.postal_code.str[:3] == args.area), f"PIN area {args.area}xxx"),
               (daily(b, b.postal_code == pin), f"PIN {pin}")]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for ax, (d, t) in zip(axes.ravel(), panels):
        panel(ax, d, t)
    axes[0, 0].legend(loc="upper left", frameon=False)
    fig.suptitle("Daily actual vs forecast — national model + holidays/festivals, "
                 "56-day region split (train ≤ 31 Aug)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    f2 = os.path.join(args.outdir, "actual_vs_forecast.png")
    fig.savefig(f2, dpi=150)

    # --- Figure 3: India total only, one chart --------------------------------
    d = daily(b)
    fig, ax = plt.subplots(figsize=(13, 5))
    panel(ax, d, "India total, all SKUs and PINs")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.0, -0.14, f"Actual {d.actual_units.sum():,.0f} units · forecast "
            f"{d.forecast_units.sum():,.0f} units · test 1 Sep – 26 Nov 2026 · "
            "train ≤ 31 Aug · forecast refreshed every 28 days",
            transform=ax.transAxes, color=TEXT2, fontsize=9)
    fig.tight_layout()
    f3 = os.path.join(args.outdir, "india_total.png")
    fig.savefig(f3, dpi=150)
    print(f"wrote {f1}\nwrote {f2}\nwrote {f3}")


if __name__ == "__main__":
    main()
