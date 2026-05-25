import type { PredictResult } from "../api/client";

export default function MetricsCard({ result }: { result: PredictResult }) {
  const m = result.metrics;
  const items = [
    { label: "MAE", value: m.MAE.toFixed(3) },
    { label: "RMSE", value: m.RMSE.toFixed(3) },
    { label: "MAPE", value: `${m.MAPE.toFixed(2)}%` },
    { label: "SMAPE", value: `${m.SMAPE.toFixed(2)}%` },
    { label: "latency", value: `${result.predict_ms.toFixed(1)} ms` },
    { label: "horizon", value: String(result.horizon) },
  ];
  return (
    <div className="grid grid-cols-3 sm:grid-cols-6 gap-3">
      {items.map((it) => (
        <div key={it.label} className="bg-white border border-slate-200 rounded-lg p-3">
          <div className="text-xs uppercase text-slate-500">{it.label}</div>
          <div className="text-lg font-semibold text-slate-800">{it.value}</div>
        </div>
      ))}
    </div>
  );
}
