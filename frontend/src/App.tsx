import { useEffect, useState } from "react";
import { fetchInfo, predictStream, type PredictResult, type ServiceInfo } from "./api/client";
import ForecastChart from "./components/ForecastChart";
import MetricsCard from "./components/MetricsCard";

type StageEntry = { ts: number; stage: string; detail?: string };

export default function App() {
  const [info, setInfo] = useState<ServiceInfo | null>(null);
  const [model, setModel] = useState("chronos_2");
  const [dataset, setDataset] = useState("co2");
  const [horizon, setHorizon] = useState<number | "">("");
  const [running, setRunning] = useState(false);
  const [stages, setStages] = useState<StageEntry[]>([]);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchInfo()
      .then((d) => {
        setInfo(d);
        if (d.models.length) setModel(d.models[0]);
        if (d.datasets.length) setDataset(d.datasets[0]);
      })
      .catch((e) => setError(`info: ${e.message}`));
  }, []);

  const onRun = () => {
    setRunning(true);
    setResult(null);
    setError(null);
    setStages([]);
    const t0 = performance.now();
    predictStream(model, dataset, (ev) => {
      const ts = performance.now() - t0;
      switch (ev.type) {
        case "start":
          setStages((s) => [...s, { ts, stage: "start" }]);
          break;
        case "progress":
          setStages((s) => [
            ...s,
            { ts, stage: ev.data.stage, detail: ev.data.ms ? `${ev.data.ms.toFixed(1)} ms` : undefined },
          ]);
          break;
        case "result":
          setResult(ev.data);
          break;
        case "error":
          setError(`${ev.data.type}: ${ev.data.message}`);
          setRunning(false);
          break;
        case "end":
          setRunning(false);
          break;
      }
    }, horizon === "" ? undefined : Number(horizon));
  };

  return (
    <div className="min-h-screen p-6 max-w-6xl mx-auto">
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-slate-800">TSFM Zero-Shot Forecast</h1>
        <p className="text-sm text-slate-600">
          Foundation-model time series forecasting on RTX 4060 8GB &middot; live SSE streaming
        </p>
        {info && (
          <p className="text-xs text-slate-500 mt-1">
            CUDA: {info.cuda ? "✓" : "✗"} &middot; VRAM: {info.vram_total_gb?.toFixed(2)} GB
          </p>
        )}
      </header>

      <section className="bg-white border border-slate-200 rounded-lg p-4 mb-4">
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end">
          <div>
            <label className="text-xs uppercase text-slate-500">Model</label>
            <select
              className="w-full mt-1 border rounded p-2"
              value={model}
              onChange={(e) => setModel(e.target.value)}
            >
              {info?.models.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </div>
          <div>
            <label className="text-xs uppercase text-slate-500">Dataset</label>
            <select
              className="w-full mt-1 border rounded p-2"
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
            >
              {info?.datasets.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
          <div>
            <label className="text-xs uppercase text-slate-500">Horizon (optional)</label>
            <input
              type="number"
              min={1}
              className="w-full mt-1 border rounded p-2"
              value={horizon}
              onChange={(e) => setHorizon(e.target.value === "" ? "" : Number(e.target.value))}
            />
          </div>
          <button
            onClick={onRun}
            disabled={running || !info}
            className="bg-sky-600 hover:bg-sky-700 disabled:bg-slate-300 text-white font-medium rounded p-2"
          >
            {running ? "Forecasting…" : "Run forecast"}
          </button>
        </div>
      </section>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-800 rounded-lg p-3 mb-4 text-sm">
          {error}
        </div>
      )}

      {stages.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-lg p-4 mb-4">
          <h2 className="text-sm font-semibold text-slate-700 mb-2">Stream</h2>
          <ul className="text-xs font-mono space-y-1">
            {stages.map((s, i) => (
              <li key={i} className="text-slate-600">
                <span className="text-slate-400">[{s.ts.toFixed(0)}ms]</span>{" "}
                <span className="font-semibold">{s.stage}</span>
                {s.detail && <span className="text-slate-500"> &middot; {s.detail}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {result && (
        <>
          <section className="mb-4">
            <MetricsCard result={result} />
          </section>
          <section className="bg-white border border-slate-200 rounded-lg p-4">
            <h2 className="text-sm font-semibold text-slate-700 mb-2">
              {result.dataset} &middot; {result.model}
            </h2>
            <ForecastChart result={result} />
          </section>
        </>
      )}

      {!result && !running && (
        <div className="text-center text-slate-400 mt-12 text-sm">
          Pick a model + dataset and run a forecast.
        </div>
      )}
    </div>
  );
}
