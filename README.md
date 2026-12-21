# Demand forecast

Daily demand forecast for an Indian pharma fulfilment client: units per SKU, warehouse site and
day for the next 28 days. LightGBM, Python 3.13.

> This repository is public. Client data, forecasts and SKU lists must never be committed
> (`data/client/`, `forecast_runs/` and `outputs/` are ignored by git).

## Two forecasts

| | Constrained (`client`) | Demand (`demand`) |
|---|---|---|
| Question it answers | What is likely to ship? | What do customers want? |
| Stock and delivery features | Yes, including planned deliveries | No |
| Shown on the website for | Day and week views | Month view |

Both are the same SKU x site model. Neither uses prices: prices exist only on days with a sale, so
they leak the answer. The constrained forecast is not capped at the stock on hand.

## Results

Backtest: trained up to 25 Aug 2026, tested 26 Aug - 26 Nov 2026, refreshed every 28 days.
WAPE (total absolute error / total units, lower is better) on the company total, against units shipped:

| | Day | Week | Month | Bias |
|---|---|---|---|---|
| Constrained | 41.6% | 32.8% | 16.6% | +2.5% |
| Demand | 55.5% | 47.5% | 29.3% | +24.5% |
| **As shown on the website** | **41.6%** | **32.8%** | **29.3%** | |

- The demand forecast is meant to sit above shipments. Against shipments plus estimated stockout
  losses, its month WAPE is 15.6% (constrained: 24.6%). That demand figure is our own estimate.
- With an earlier cutoff (25 Jul 2026) the constrained model scores 49.0 / 41.2 / 32.1% with -32%
  bias. The demand model has only been tested at the 25 Aug cutoff.
- Single SKUs are far less accurate: 171.5% per day and 104.4% per month (constrained). Most SKUs
  sell on very few days.
- These backtests assume the delivery dates in the test period were known in advance.

## What we tried

| Change | Outcome |
|---|---|
| SKU x site model with receipt and stock features | **Adopted** |
| Leave stockout days out of training | **Adopted** for constrained. Rejected for demand, where the forecast ran away (+260%) |
| Price and discount features | Rejected: they leak the target |
| Lags 29-34 and rolling means ending 28-42 days back (`--far-lags`) | Rejected: day WAPE 41.6 -> 42.8% (Aug cutoff), 49.0 -> 82.4% (Jul cutoff) |
| Daily stock level as a feature (`--inventory`) | Rejected: no gain on the company total |
| Product clusters (`--clusters`) | Rejected: heavy under-forecasting |
| Weather and air quality | Rejected on the older daily-total model |
| Payday, long-weekend and growth features | Rejected on the older daily-total model |
| Festival calendar (`holiday_festivals.tsv`) | Small gain on the older model (46.7 -> 45.6%); not yet tested on this one |

Rejected features stay in `forecast.py` as flags that are off by default.

## Run it

Put `with_price.tsv`, `receipts.tsv` and `inventory.tsv` in `data/client/`
(columns: [docs/DEPLOY_AWS_LAMBDA.md](docs/DEPLOY_AWS_LAMBDA.md#input-files)).

```powershell
uv sync
.venv\Scripts\python.exe -m unittest test_forecast_holidays test_deploy

# Both forecasts, joined into the website files (forecast_runs/website/<date>/)
.venv\Scripts\python.exe combine_forecast.py --as-of 2026-11-26

# Backtest one model
.venv\Scripts\python.exe baseline.py backtest --pipeline client --train-end 2026-08-25
```

## Files

| File | Purpose |
|---|---|
| `forecast.py` | Features, training, backtest and recursive forecast |
| `baseline.py` | Named pipelines (`client`, `demand`, ...) on top of `forecast.py` |
| `combine_forecast.py` | Joins the two forecasts into the website files |
| `lambda_handler.py`, `deploy/` | AWS Lambda entry point, Docker image, Step Functions definition |
| `score_matrix.py` | WAPE by level (total, site, SKU) and period (day, week, month) |
| [docs/DEPLOY_AWS_LAMBDA.md](docs/DEPLOY_AWS_LAMBDA.md) | AWS setup, step by step |
| [docs/FORECAST_FORMAT.md](docs/FORECAST_FORMAT.md) | Output fields, for the website developers |

## Known limits

- **Not ready to show to the client: the live demand forecast is too low.** In the live run from
  26 Nov 2026, demand came out 36% *below* the constrained forecast, although it should be above it.
  Against units shipped in the previous 28 days, constrained is 51% lower and demand 68% lower. That
  run had no planned deliveries, which may explain part of the constrained gap but not the demand one.
- **Planned deliveries are needed.** Without future rows in `receipts.tsv`, the constrained model
  assumes nothing arrives in the next 28 days.
- **Live forecasts are scaled up by 1.239.** `MONTHLY_BIAS_CURVE` in `forecast.py` was measured on a
  different, multi-year dataset and applies to live forecasts only, so the backtest scores above do
  not include it.
- A SKU x site pair that has never sold gets no forecast.
- There is one year of history, so yearly seasonality cannot be learned yet.
