"""Unified dataset loaders for forecasting benchmarks.

Each loader returns a dict:
  {
    "name": str,
    "series": np.ndarray  (1-D),
    "df": pd.DataFrame    (raw, with timestamp + covariates if available),
    "horizon": int,
    "context": int,
    "freq": int,          # TimesFM freq code
    "timestamp_col": str | None,
    "covariate_cols": list | None,
    "multi_target": list | None,
  }
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def _read(ds_cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(ds_cfg["path"])
    if "filter" in ds_cfg:
        for col, val in ds_cfg["filter"].items():
            df = df[df[col] == val]
    return df.reset_index(drop=True)


def load_dataset(key: str, cfg: dict) -> dict:
    if key not in cfg["datasets"]:
        raise KeyError(f"Unknown dataset: {key}. Available: {list(cfg['datasets'])}")
    ds = cfg["datasets"][key]
    df = _read(ds)

    series = df[ds["value_col"]].values.astype(np.float32)

    # For datasets with timestamps and possible gaps (e.g., bike), take the last contiguous run
    ts_col = ds.get("timestamp_col")
    if ts_col:
        df[ts_col] = pd.to_datetime(df[ts_col])
        df = df.sort_values(ts_col).reset_index(drop=True)
        gaps = df[ts_col].diff().dt.total_seconds() / 3600
        if (gaps > 1).any():
            last_break = gaps[gaps > 1].index.max()
            df = df.loc[last_break:].reset_index(drop=True)
            series = df[ds["value_col"]].values.astype(np.float32)

    return {
        "name": ds["name"],
        "series": series,
        "df": df,
        "horizon": ds["horizon"],
        "context": ds["context"],
        "freq": ds.get("freq", 0),
        "timestamp_col": ts_col,
        "value_col": ds["value_col"],
        "covariate_cols": ds.get("covariate_cols"),
        "multi_target": ds.get("multi_target"),
    }


def list_datasets(cfg: dict) -> list[str]:
    return list(cfg["datasets"].keys())
