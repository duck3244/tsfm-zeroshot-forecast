import {
  LineChart, Line, XAxis, YAxis, Tooltip, Legend,
  CartesianGrid, ResponsiveContainer,
} from "recharts";
import type { PredictResult } from "../api/client";

interface Props {
  result: PredictResult;
}

export default function ForecastChart({ result }: Props) {
  const len = Math.max(result.prediction.length, result.truth.length);
  const data = Array.from({ length: len }).map((_, i) => ({
    step: i + 1,
    prediction: result.prediction[i],
    truth: result.truth[i],
  }));
  return (
    <div className="w-full h-80">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="step" label={{ value: "horizon step", position: "insideBottom", offset: -5 }} />
          <YAxis />
          <Tooltip />
          <Legend />
          <Line type="monotone" dataKey="truth" stroke="#475569" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="prediction" stroke="#0ea5e9" strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
