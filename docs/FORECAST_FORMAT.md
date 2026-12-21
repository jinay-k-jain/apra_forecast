# Forecast files for the website

Each run writes four files to `s3://<bucket>/forecasts/<as_of>/` and overwrites the same four in
`s3://<bucket>/forecasts/latest/`. `summary.json` is uploaded last: when its `as_of` changes, the
CSV files are already up to date.

| File | One row per | Use it for |
|---|---|---|
| `summary.json` | period, for the company and for each site | Charts and headline numbers |
| `daily.csv` | day x SKU x site | SKU table, day view |
| `weekly.csv` | week x SKU x site | SKU table, week view |
| `monthly.csv` | month x SKU x site | SKU table, month view |

## Fields

| Field | Meaning |
|---|---|
| `period_start` | The day, the Monday of the week, or the first of the month (YYYY-MM-DD) |
| `SKU`, `site` | Product and warehouse code (not in the company totals) |
| `days_covered` | Forecast days inside the period |
| `constrained_units` | Units likely to ship, given stock and planned deliveries |
| `demand_units` | Units customers are likely to want, ignoring stock |
| `lost_sales_est` | `demand_units - constrained_units`, never below 0 |
| **`display_units`** | **The number to show in this view**: constrained for day and week, demand for month |

`summary.json`:

```json
{
  "schema_version": 1,
  "as_of": "2026-11-26",
  "forecast_start": "2026-11-27",
  "forecast_end": "2026-12-24",
  "views": {"day": "constrained_units", "week": "constrained_units", "month": "demand_units"},
  "company": {"day": [{"period_start": "2026-11-27", "days_covered": 1, "constrained_units": 100.0,
                       "demand_units": 120.0, "lost_sales_est": 20.0, "display_units": 100.0}],
              "week": [], "month": []},
  "sites": {"day": [], "week": [], "month": []}
}
```

The numbers are made up. `sites` rows also have `site`.

## Things to get right on the page

- **Mark partial periods.** 28 days rarely line up with weeks or months. If `days_covered` is below
  7 for a week, or below the length of the month, label it, e.g. "27-30 Nov".
- **The month view will not equal the sum of the day view.** They come from different models. Say so
  on the page: "Day and week: expected shipments. Month: expected demand."
- **Do not add up `lost_sales_est` across SKUs.** Read it at the level you show. It is a model
  estimate, not a measured loss.
- Units are decimals. Round for display only, after adding up.
- Show `as_of` on the page so a stale forecast is obvious.
