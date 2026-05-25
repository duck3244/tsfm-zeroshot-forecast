"""Unified zero-shot model interface.

Each adapter exposes:
  - load(model_cfg): instantiate on GPU (cached)
  - predict(series_1d, horizon, freq) -> np.ndarray of length `horizon`
"""
from __future__ import annotations
import time
import numpy as np
import torch


_CACHE: dict = {}


class ChronosAdapter:
    name: str = "chronos"

    def __init__(self, model_cfg: dict):
        from chronos import BaseChronosPipeline
        self.cfg = model_cfg
        dtype = getattr(torch, model_cfg.get("dtype", "bfloat16"))
        self.pipe = BaseChronosPipeline.from_pretrained(
            model_cfg["repo"], device_map="cuda", dtype=dtype
        )
        # Detect whether the variant requires 3-D inputs (Chronos-2)
        self._is_v2 = "chronos-2" in model_cfg["repo"]

    @property
    def supports_covariates(self) -> bool:
        return self._is_v2

    @property
    def supports_multi_target(self) -> bool:
        return self._is_v2

    def predict(self, series: np.ndarray, horizon: int, freq: int = 0) -> np.ndarray:
        if self._is_v2:
            t = torch.tensor(series, dtype=torch.float32).reshape(1, 1, -1)
        else:
            t = torch.tensor(series, dtype=torch.float32)
        _, mean = self.pipe.predict_quantiles(
            t, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9]
        )
        m0 = mean[0] if isinstance(mean, (list, tuple)) else mean
        out = np.asarray(m0.squeeze().cpu().float().numpy()).reshape(-1)[:horizon]
        return out

    def predict_with_covariates(
        self,
        context_df,  # pd.DataFrame with timestamp, target, *covariate_cols
        future_df,   # pd.DataFrame with timestamp, *covariate_cols
        horizon: int,
        target: str | list = "target",
        id_value: str = "item_1",
        timestamp_col: str = "timestamp",
    ):
        """Run Chronos-2 with future-known covariates. Returns dict per target -> np.ndarray."""
        if not self._is_v2:
            raise NotImplementedError("Covariates require Chronos-2 (this adapter is Bolt/T5).")

        ctx = context_df.copy()
        fut = future_df.copy()
        if "item_id" not in ctx.columns:
            ctx["item_id"] = id_value
        if "item_id" not in fut.columns:
            fut["item_id"] = id_value

        pred_df = self.pipe.predict_df(
            ctx,
            future_df=fut,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="item_id",
            timestamp_column=timestamp_col,
            target=target,
        )

        results: dict = {}
        targets = target if isinstance(target, (list, tuple)) else [target]
        if "target_name" in pred_df.columns:
            for t in targets:
                sub = pred_df[pred_df["target_name"] == t].sort_values(timestamp_col)
                results[t] = sub["predictions"].to_numpy()
        else:
            # Single target without target_name column
            t = targets[0]
            col = "mean" if "mean" in pred_df.columns else "predictions" if "predictions" in pred_df.columns else "0.5"
            results[t] = pred_df[col].to_numpy()
        return results


class TimesFMAdapter:
    name: str = "timesfm"

    def __init__(self, model_cfg: dict):
        import timesfm
        self.cfg = model_cfg
        self.tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu",
                per_core_batch_size=32,
                horizon_len=max(model_cfg.get("max_horizon", 128), 32),
                context_len=model_cfg.get("context_len", 2048),
                num_layers=model_cfg.get("num_layers", 50),
                use_positional_embedding=False,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=model_cfg["repo"]),
        )

    supports_covariates = False
    supports_multi_target = False

    def predict(self, series: np.ndarray, horizon: int, freq: int = 0) -> np.ndarray:
        pf, _ = self.tfm.forecast([series.astype(np.float32)], freq=[freq])
        return pf[0][:horizon]


def get_model(model_key: str, cfg: dict):
    if model_key in _CACHE:
        return _CACHE[model_key]
    if model_key not in cfg["models"]:
        raise KeyError(f"Unknown model: {model_key}. Available: {list(cfg['models'])}")
    m = cfg["models"][model_key]
    t = m["type"]
    if t == "chronos":
        adapter = ChronosAdapter(m)
    elif t == "timesfm":
        adapter = TimesFMAdapter(m)
    else:
        raise ValueError(f"Unknown model type: {t}")
    _CACHE[model_key] = adapter
    return adapter


class ModelRegistry:
    """Convenience to load all configured models and time their loading."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.models: dict = {}

    def load_all(self):
        for key in self.cfg["models"]:
            t0 = time.perf_counter()
            self.models[key] = get_model(key, self.cfg)
            print(f"  loaded {key} ({time.perf_counter()-t0:.1f}s)")
        return self.models
