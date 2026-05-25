"""CLI entry point for tsfm-zeroshot-forecast.

Examples:
    python main.py benchmark
    python main.py cv --dataset co2
    python main.py predict --model timesfm_2_0_500m --dataset co2
    python main.py serve
"""
from __future__ import annotations
import argparse
import time
import yaml
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
CFG_PATH = ROOT / "configs" / "config.yaml"


def _load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def cmd_benchmark(args):
    from src.evaluation import run_benchmark
    cfg = _load_cfg()
    df = run_benchmark(cfg, dataset_keys=args.datasets, model_keys=args.models)
    out = ROOT / "results" / f"benchmark_{int(time.time())}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    if "MAE" in df.columns:
        print("\n" + df.pivot(index="model", columns="dataset", values="MAE").round(3).to_string())


def cmd_cv(args):
    from src.evaluation import walk_forward_cv
    cfg = _load_cfg()
    df = walk_forward_cv(cfg, args.dataset, model_keys=args.models)
    out = ROOT / "results" / f"cv_{args.dataset}_{int(time.time())}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    agg = df.groupby("model")[["MAE", "RMSE", "SMAPE"]].agg(["mean", "std"]).round(3)
    print("\n" + agg.to_string())


def cmd_predict(args):
    from src.data import load_dataset
    from src.models import get_model
    from src.evaluation import metrics
    cfg = _load_cfg()
    ds = load_dataset(args.dataset, cfg)
    h = args.horizon or ds["horizon"]
    series = ds["series"]
    c = min(ds["context"], len(series) - h)
    ctx = series[-(h + c):-h]
    truth = series[-h:]
    m = get_model(args.model, cfg)
    t0 = time.perf_counter()
    pred = m.predict(ctx, horizon=h, freq=ds["freq"])
    dt = time.perf_counter() - t0
    mt = metrics(truth, pred)
    print(f"\n[{ds['name']}] {args.model}")
    print(f"  horizon={h}, context={len(ctx)}, predict={dt*1000:.1f}ms")
    print(f"  MAE={mt['MAE']:.3f}  RMSE={mt['RMSE']:.3f}  SMAPE={mt['SMAPE']:.2f}%")


def cmd_covariates(args):
    from src.evaluation import run_covariate_eval
    cfg = _load_cfg()
    df = run_covariate_eval(cfg, args.dataset, model_key=args.model)
    out = ROOT / "results" / f"covariates_{args.dataset}_{int(time.time())}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"\nSaved: {out}")


def cmd_cv_all(args):
    """Walk-forward CV across all (or selected) datasets — shares model cache for efficiency."""
    from src.evaluation import walk_forward_cv
    from src.data import list_datasets
    cfg = _load_cfg()
    datasets = args.datasets or list_datasets(cfg)
    all_rows = []
    summary_rows = []
    for ds_key in datasets:
        try:
            df = walk_forward_cv(cfg, ds_key, model_keys=args.models)
            if df.empty or "model" not in df.columns:
                print(f"[{ds_key}] CV produced no folds (likely series too short). Skipping.")
                continue
            df["dataset"] = ds_key
            all_rows.append(df)
            agg = df.groupby("model")[["MAE", "RMSE", "SMAPE"]].agg(["mean", "std"])
            print(f"\n=== {ds_key} ===")
            print(agg.round(3).to_string())
            for model, row in agg.iterrows():
                summary_rows.append({
                    "dataset": ds_key, "model": model,
                    "MAE_mean": row[("MAE", "mean")], "MAE_std": row[("MAE", "std")],
                    "SMAPE_mean": row[("SMAPE", "mean")], "SMAPE_std": row[("SMAPE", "std")],
                })
        except Exception as e:
            print(f"[{ds_key}] CV skipped: {type(e).__name__}: {e}")
    if all_rows:
        out_full = ROOT / "results" / f"cv_all_{int(time.time())}.csv"
        out_full.parent.mkdir(exist_ok=True)
        pd.concat(all_rows, ignore_index=True).to_csv(out_full, index=False)
        pd.DataFrame(summary_rows).to_csv(out_full.with_name(f"cv_all_summary_{int(time.time())}.csv"), index=False)
        print(f"\nSaved: {out_full}")


def cmd_serve(args):
    import uvicorn
    cfg = _load_cfg()
    api = cfg.get("api", {})
    uvicorn.run("src.api.main:app",
                host=api.get("host", "127.0.0.1"),
                port=api.get("port", 8088),
                reload=args.reload)


def main():
    p = argparse.ArgumentParser(prog="tsfm-zeroshot-forecast")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("benchmark", help="Run dataset x model grid")
    pb.add_argument("--datasets", nargs="*")
    pb.add_argument("--models", nargs="*")
    pb.set_defaults(fn=cmd_benchmark)

    pc = sub.add_parser("cv", help="Walk-forward CV")
    pc.add_argument("--dataset", required=True)
    pc.add_argument("--models", nargs="*")
    pc.set_defaults(fn=cmd_cv)

    pp = sub.add_parser("predict", help="Single zero-shot prediction")
    pp.add_argument("--model", required=True)
    pp.add_argument("--dataset", required=True)
    pp.add_argument("--horizon", type=int)
    pp.set_defaults(fn=cmd_predict)

    pcov = sub.add_parser("covariates", help="Compare univariate vs covariate-aware (Chronos-2)")
    pcov.add_argument("--dataset", required=True)
    pcov.add_argument("--model", default="chronos_2")
    pcov.set_defaults(fn=cmd_covariates)

    pcv_all = sub.add_parser("cv-all", help="Walk-forward CV across multiple datasets")
    pcv_all.add_argument("--datasets", nargs="*")
    pcv_all.add_argument("--models", nargs="*")
    pcv_all.set_defaults(fn=cmd_cv_all)

    ps = sub.add_parser("serve", help="Run FastAPI server")
    ps.add_argument("--reload", action="store_true")
    ps.set_defaults(fn=cmd_serve)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
