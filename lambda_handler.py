"""AWS Lambda entry point. Setup steps: docs/DEPLOY_AWS_LAMBDA.md.

Each model runs in its own invocation, because one invocation is limited to 15 minutes:
  {"step": "forecast", "pipeline": "client"}     -> forecasts/<as_of>/raw/client.tsv
  {"step": "forecast", "pipeline": "demand"}     -> forecasts/<as_of>/raw/demand.tsv
  {"step": "combine", "as_of": "2026-11-26"}     -> forecasts/<as_of>/ and forecasts/latest/
Optional for "forecast": as_of (default: last ship_day in the sales file) and horizon (28).

Environment: FORECAST_BUCKET (required), INPUT_PREFIX ("input"), OUTPUT_PREFIX ("forecasts").
Only /tmp is writable on Lambda, so every file is read and written there.
"""
import os
import subprocess
import sys
import tempfile
from datetime import date

import pandas as pd

import combine_forecast

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = {"client": ["with_price.tsv", "receipts.tsv", "inventory.tsv"],
          "demand": ["with_price.tsv"]}


def s3_client():
    import boto3   # part of the Lambda base image; not needed to run the models locally
    return boto3.client("s3")


def out_key(*parts):
    return "/".join([os.environ.get("OUTPUT_PREFIX", "forecasts"), *parts])


def run_forecast(s3, bucket, tmp, pipeline, as_of, horizon):
    if pipeline not in INPUTS:
        raise ValueError(f"pipeline must be one of {sorted(INPUTS)}, got {pipeline!r}")
    prefix = os.environ.get("INPUT_PREFIX", "input")
    for name in INPUTS[pipeline]:
        s3.download_file(bucket, f"{prefix}/{name}", os.path.join(tmp, name))
    sales = os.path.join(tmp, "with_price.tsv")
    if as_of is None:
        as_of = pd.read_csv(sales, sep="\t", usecols=["ship_day"])["ship_day"].max()
    as_of = date.fromisoformat(as_of).isoformat()

    outdir = os.path.join(tmp, "out")
    code = subprocess.call(
        [sys.executable, os.path.join(HERE, "baseline.py"), "forecast", "--pipeline", pipeline,
         "--as-of", as_of, "--horizon", str(int(horizon)), "--sales", sales,
         "--receipts-file", os.path.join(tmp, "receipts.tsv"),
         "--inventory-file", os.path.join(tmp, "inventory.tsv"),
         "--sku-site-file", os.path.join(tmp, "sku_site_day.tsv"),
         "--outdir", outdir, "--extra=--no-feature-cache"])
    log = os.path.join(outdir, f"forecast_{as_of}.log")
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as fh:
            print(fh.read())                       # to CloudWatch
    if code:
        raise RuntimeError(f"{pipeline} forecast failed (exit {code}); see the log above")
    key = out_key(as_of, "raw", f"{pipeline}.tsv")
    s3.upload_file(os.path.join(outdir, f"forecast_{as_of}", "forecast_output.tsv"), bucket, key)
    return {"as_of": as_of, "pipeline": pipeline, "key": key}


def run_combine(s3, bucket, tmp, as_of):
    as_of = date.fromisoformat(as_of).isoformat()
    parts = []
    for pipeline, column in (("client", "constrained_units"), ("demand", "demand_units")):
        path = os.path.join(tmp, f"{pipeline}.tsv")
        s3.download_file(bucket, out_key(as_of, "raw", f"{pipeline}.tsv"), path)
        parts.append(combine_forecast.read_forecast(path, column))
    outdir = os.path.join(tmp, "website")
    files = combine_forecast.write_outputs(combine_forecast.join(*parts), outdir, as_of)
    # summary.json is last in the list, so the website sees a new as_of only after the CSVs.
    for folder in (as_of, "latest"):
        for name in files:
            kind = "application/json" if name.endswith(".json") else "text/csv"
            s3.upload_file(os.path.join(outdir, name), bucket, out_key(folder, name),
                           ExtraArgs={"ContentType": kind})
    return {"as_of": as_of, "files": [out_key("latest", n) for n in files]}


def handler(event, context=None):
    bucket = os.environ["FORECAST_BUCKET"]
    step = event.get("step")
    with tempfile.TemporaryDirectory() as tmp:
        if step == "forecast":
            return run_forecast(s3_client(), bucket, tmp, event.get("pipeline"),
                                event.get("as_of"), event.get("horizon", 28))
        if step == "combine":
            return run_combine(s3_client(), bucket, tmp, event["as_of"])
    raise ValueError(f'step must be "forecast" or "combine", got {step!r}')
