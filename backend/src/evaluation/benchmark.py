"""Grid benchmark, walk-forward CV, and covariate-aware evaluation."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from ..data import load_dataset, list_datasets
from ..models import get_model
from .metrics import metrics


def run_benchmark(cfg: dict, dataset_keys=None, model_keys=None) -> pd.DataFrame:
    dataset_keys = dataset_keys or list_datasets(cfg)
    model_keys = model_keys or list(cfg["models"].keys())

    rows = []
    for dk in dataset_keys:
        ds = load_dataset(dk, cfg)
        series = ds["series"]
        h, c = ds["horizon"], ds["context"]
        c = min(c, len(series) - h)
        ctx = series[-(h + c):-h]
        truth = series[-h:]
        print(f"\n[{ds['name']}] ctx={len(ctx)} truth={len(truth)} mean={truth.mean():.2f}")

        for mk in model_keys:
            try:
                m = get_model(mk, cfg)
                t0 = time.perf_counter()
                pred = m.predict(ctx, horizon=h, freq=ds["freq"])
                dt = time.perf_counter() - t0
                r = metrics(truth, pred)
                rows.append({"dataset": ds["name"], "model": mk, "time_ms": dt * 1000, **r})
                print(f"  {mk:24s}  MAE={r['MAE']:8.3f}  SMAPE={r['SMAPE']:6.2f}%  ({dt*1000:6.1f}ms)")
            except Exception as e:
                rows.append({"dataset": ds["name"], "model": mk, "error": str(e)[:120]})
                print(f"  {mk:24s}  ERROR: {type(e).__name__}: {e}")
    return pd.DataFrame(rows)


def walk_forward_cv(cfg: dict, dataset_key: str, model_keys=None) -> pd.DataFrame:
    model_keys = model_keys or list(cfg["models"].keys())
    ds = load_dataset(dataset_key, cfg)
    series = ds["series"]
    h, c = ds["horizon"], ds["context"]
    wf = cfg["evaluation"]["walk_forward"]
    n_folds = wf["n_folds"]
    step = wf["step"]

    end = len(series)
    folds = []
    for k in range(n_folds):
        test_end = end - k * step
        test_start = test_end - h
        ctx_start = test_start - c
        if ctx_start < 0:
            break
        folds.append({"ctx": series[ctx_start:test_start], "truth": series[test_start:test_end]})
    folds = folds[::-1]
    print(f"[{ds['name']}] {len(folds)} folds, horizon={h}, context={c}, step={step}")

    rows = []
    for mk in model_keys:
        m = get_model(mk, cfg)
        for i, fold in enumerate(folds):
            pred = m.predict(fold["ctx"], horizon=h, freq=ds["freq"])
            rows.append({"model": mk, "fold": i, **metrics(fold["truth"], pred)})
    return pd.DataFrame(rows)


def run_covariate_eval(cfg: dict, dataset_key: str, model_key: str = "chronos_2") -> pd.DataFrame:
    """Compare univariate vs covariate-aware prediction on a dataset with known covariates."""
    ds = load_dataset(dataset_key, cfg)
    if not ds["covariate_cols"]:
        raise ValueError(f"Dataset {dataset_key} has no covariate_cols in config.")
    if not ds["timestamp_col"]:
        raise ValueError(f"Dataset {dataset_key} has no timestamp_col in config.")

    m = get_model(model_key, cfg)
    if not getattr(m, "supports_covariates", False):
        raise ValueError(f"Model {model_key} does not support covariates.")

    df = ds["df"]
    h = ds["horizon"]
    ts = ds["timestamp_col"]
    val = ds["value_col"]
    cov_cols = ds["covariate_cols"]

    ctx_df_raw = df.iloc[:-h]
    test_df_raw = df.iloc[-h:]
    truth = test_df_raw[val].to_numpy().astype(float)

    # A) Univariate via Chronos-2 predict_df
    ctx_uni = ctx_df_raw[[ts, val]].rename(columns={ts: "timestamp", val: "target"}).copy()
    fut_uni = test_df_raw[[ts]].rename(columns={ts: "timestamp"}).copy()
    t0 = time.perf_counter()
    res_uni = m.predict_with_covariates(ctx_uni, fut_uni, horizon=h, target="target")
    dt_uni = time.perf_counter() - t0
    pred_uni = res_uni["target"]
    m_uni = metrics(truth, pred_uni)

    # B) With known-future covariates
    ctx_cov = ctx_df_raw[[ts, val] + cov_cols].rename(columns={ts: "timestamp", val: "target"}).copy()
    fut_cov = test_df_raw[[ts] + cov_cols].rename(columns={ts: "timestamp"}).copy()
    t0 = time.perf_counter()
    res_cov = m.predict_with_covariates(ctx_cov, fut_cov, horizon=h, target="target")
    dt_cov = time.perf_counter() - t0
    pred_cov = res_cov["target"]
    m_cov = metrics(truth, pred_cov)

    rows = [
        {"dataset": ds["name"], "model": model_key, "variant": "univariate",
         "time_ms": dt_uni * 1000, **m_uni},
        {"dataset": ds["name"], "model": model_key, "variant": "with_covariates",
         "time_ms": dt_cov * 1000, **m_cov},
    ]
    return pd.DataFrame(rows)
