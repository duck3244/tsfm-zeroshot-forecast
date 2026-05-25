export interface ServiceInfo {
  service: string;
  version: string;
  datasets: string[];
  models: string[];
  cuda: boolean;
  vram_total_gb: number | null;
}

export interface PredictResult {
  model: string;
  dataset: string;
  horizon: number;
  context_length: number;
  predict_ms: number;
  prediction: number[];
  truth: number[];
  metrics: { MAE: number; RMSE: number; MAPE: number; SMAPE: number };
}

const BASE = "/api";

export async function fetchInfo(): Promise<ServiceInfo> {
  const r = await fetch(`${BASE}/`);
  if (!r.ok) throw new Error(`info failed: ${r.status}`);
  return r.json();
}

export async function predict(model: string, dataset: string, horizon?: number): Promise<PredictResult> {
  const r = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, dataset, horizon }),
  });
  if (!r.ok) throw new Error(`predict failed: ${r.status}`);
  return r.json();
}

export type StreamEvent =
  | { type: "start"; data: { model: string; dataset: string } }
  | { type: "progress"; data: { stage: string; ms?: number } }
  | { type: "result"; data: PredictResult }
  | { type: "error"; data: { type: string; message: string } }
  | { type: "end"; data: Record<string, never> };

export function predictStream(
  model: string,
  dataset: string,
  onEvent: (e: StreamEvent) => void,
  horizon?: number
): () => void {
  const url = new URL(`${BASE}/predict/stream`, window.location.href);
  url.searchParams.set("model", model);
  url.searchParams.set("dataset", dataset);
  if (horizon != null) url.searchParams.set("horizon", String(horizon));

  const es = new EventSource(url.toString());
  const handle = (type: StreamEvent["type"]) => (ev: MessageEvent) => {
    try {
      onEvent({ type, data: JSON.parse(ev.data) } as StreamEvent);
    } catch (err) {
      console.error("parse failure", err);
    }
    if (type === "end" || type === "error") es.close();
  };
  es.addEventListener("start", handle("start") as EventListener);
  es.addEventListener("progress", handle("progress") as EventListener);
  es.addEventListener("result", handle("result") as EventListener);
  es.addEventListener("error", handle("error") as EventListener);
  es.addEventListener("end", handle("end") as EventListener);
  return () => es.close();
}
