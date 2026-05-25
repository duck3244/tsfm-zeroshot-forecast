"""FastAPI server for zero-shot forecasting + SSE progress streaming.

Endpoints:
  GET  /              - health check + model list
  POST /predict       - body: {model, dataset, horizon?} -> JSON with mean+quantiles
  GET  /predict/stream - same args via query params, streams SSE progress + result
  GET  /benchmark     - run full grid; returns CSV
"""
from __future__ import annotations
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel

# When running with uvicorn from project root: `uvicorn src.api.main:app`
from ..data import load_dataset, list_datasets
from ..models import get_model
from ..evaluation import metrics, run_benchmark


CFG_PATH = Path(__file__).parents[2] / "configs" / "config.yaml"
with open(CFG_PATH) as f:
    CFG = yaml.safe_load(f)

app = FastAPI(title="TSFM Zero-Shot Forecast", version="0.1.0")


class PredictRequest(BaseModel):
    model: str
    dataset: str
    horizon: int | None = None
    context: int | None = None


@app.get("/")
def root():
    return {
        "service": "tsfm-zeroshot-forecast",
        "version": "0.1.0",
        "datasets": list_datasets(CFG),
        "models": list(CFG["models"].keys()),
        "cuda": torch.cuda.is_available(),
        "vram_total_gb": (torch.cuda.get_device_properties(0).total_memory / 1e9
                          if torch.cuda.is_available() else None),
    }


def _do_predict(req: PredictRequest):
    ds = load_dataset(req.dataset, CFG)
    h = req.horizon or ds["horizon"]
    c = req.context or ds["context"]
    series = ds["series"]
    c = min(c, len(series) - h)
    ctx = series[-(h + c):-h]
    truth = series[-h:]
    m = get_model(req.model, CFG)
    t0 = time.perf_counter()
    pred = m.predict(ctx, horizon=h, freq=ds["freq"])
    dt = time.perf_counter() - t0
    return {
        "model": req.model,
        "dataset": ds["name"],
        "horizon": int(h),
        "context_length": int(len(ctx)),
        "predict_ms": dt * 1000,
        "prediction": [float(x) for x in pred],
        "truth": [float(x) for x in truth],
        "metrics": metrics(truth, pred),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        return _do_predict(req)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/predict/stream")
async def predict_stream(model: str, dataset: str,
                          horizon: int | None = None, context: int | None = None):
    req = PredictRequest(model=model, dataset=dataset, horizon=horizon, context=context)

    async def gen():
        def evt(name, data):
            return f"event: {name}\ndata: {json.dumps(data)}\n\n"

        yield evt("start", {"model": req.model, "dataset": req.dataset})
        await asyncio.sleep(0)
        try:
            yield evt("progress", {"stage": "load_data"})
            await asyncio.sleep(0)
            yield evt("progress", {"stage": "load_model"})
            await asyncio.sleep(0)
            result = _do_predict(req)
            yield evt("progress", {"stage": "predict_done", "ms": result["predict_ms"]})
            yield evt("result", result)
            yield evt("end", {})
        except Exception as e:
            yield evt("error", {"type": type(e).__name__, "message": str(e)})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/benchmark")
def benchmark():
    df = run_benchmark(CFG)
    out = Path(__file__).parents[2] / "results" / f"benchmark_{int(time.time())}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    return Response(content=df.to_csv(index=False), media_type="text/csv",
                    headers={"X-Saved-To": str(out)})
