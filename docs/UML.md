# UML 다이어그램

`tsfm-zeroshot-forecast` 시스템을 4가지 관점(Component / Class / Sequence /
State) 의 UML 로 정리. 모든 다이어그램은 Mermaid 로 작성되어 있어 GitHub /
대부분의 마크다운 뷰어에서 바로 렌더링된다.

---

## 1. Component Diagram — 전체 토폴로지

프런트엔드 SPA, FastAPI 서버, 도메인 모듈, GPU 추론 백엔드의 연결 관계.

```mermaid
flowchart LR
  subgraph Browser["🖥️ Browser"]
    UI["App.tsx<br/>(폼 + 상태)"]
    FC["ForecastChart<br/>(Recharts)"]
    MC["MetricsCard"]
    CLIENT["api/client.ts<br/>fetch + EventSource"]
    UI --> FC
    UI --> MC
    UI --> CLIENT
  end

  subgraph Vite["⚡ Vite Dev Server :5173"]
    PROXY["/api → :8088<br/>(rewrite prefix)"]
  end

  subgraph FastAPI["🐍 FastAPI :8088"]
    API["src/api/main.py<br/>GET / · POST /predict<br/>GET /predict/stream (SSE)<br/>GET /benchmark"]
  end

  subgraph Domain["📦 Domain Layer"]
    LOAD["data.loaders<br/>load_dataset"]
    REG["models.registry<br/>get_model + _CACHE"]
    EVAL["evaluation<br/>metrics · benchmark · cv"]
  end

  subgraph CLIBox["🖱️ CLI"]
    MAIN["backend/main.py<br/>argparse subcommands"]
  end

  subgraph GPU["🎮 CUDA (RTX 4060 8GB)"]
    CHRON["Chronos pipeline<br/>(bfloat16)"]
    TFM["TimesFM pipeline"]
  end

  CLIENT -- HTTP/SSE --> PROXY
  PROXY -- HTTP/SSE --> API
  API --> LOAD
  API --> REG
  API --> EVAL
  MAIN --> LOAD
  MAIN --> REG
  MAIN --> EVAL
  EVAL --> LOAD
  EVAL --> REG
  REG --> CHRON
  REG --> TFM
  LOAD -. reads .-> CFG[(configs/config.yaml)]
  REG -. reads .-> CFG
  MAIN -. loads .-> CFG
  API -. loads .-> CFG
```

> 💡 CLI 와 FastAPI 는 형제 진입점이고, 둘 다 동일한 도메인 모듈을 호출한다.
> `configs/config.yaml` 이 공통 사실(source of truth).

---

## 2. Class Diagram — 모델 어댑터와 도메인 타입

```mermaid
classDiagram
  class ModelAdapter {
    <<interface>>
    +str name
    +bool supports_covariates
    +bool supports_multi_target
    +predict(series, horizon, freq) ndarray
  }

  class ChronosAdapter {
    -dict cfg
    -BaseChronosPipeline pipe
    -bool _is_v2
    +predict(series, horizon, freq) ndarray
    +predict_with_covariates(ctx_df, fut_df, horizon, target) dict
  }

  class TimesFMAdapter {
    -dict cfg
    -TimesFm tfm
    +predict(series, horizon, freq) ndarray
  }

  class ModelRegistry {
    -dict cfg
    -dict models
    +load_all() dict
  }

  class _CACHE {
    <<module-level singleton>>
    dict[str, ModelAdapter]
  }

  class get_model {
    <<function>>
    +get_model(key, cfg) ModelAdapter
  }

  ModelAdapter <|.. ChronosAdapter
  ModelAdapter <|.. TimesFMAdapter
  get_model ..> _CACHE : reads / writes
  get_model ..> ChronosAdapter : creates
  get_model ..> TimesFMAdapter : creates
  ModelRegistry ..> get_model : delegates
```

### 2.1 API 입출력 스키마

```mermaid
classDiagram
  class PredictRequest {
    <<pydantic>>
    +str model
    +str dataset
    +int? horizon
    +int? context
  }

  class PredictResult {
    <<dict / ts interface>>
    +str model
    +str dataset
    +int horizon
    +int context_length
    +float predict_ms
    +float[] prediction
    +float[] truth
    +Metrics metrics
  }

  class Metrics {
    +float MAE
    +float RMSE
    +float MAPE
    +float SMAPE
  }

  class ServiceInfo {
    +str service
    +str version
    +str[] datasets
    +str[] models
    +bool cuda
    +float? vram_total_gb
  }

  class StreamEvent {
    <<discriminated union>>
    type: start | progress | result | error | end
    data: any
  }

  PredictResult --> Metrics
  StreamEvent ..> PredictResult : "type=result"
```

### 2.2 데이터셋 디스크립터

`loaders.load_dataset(key, cfg)` 의 반환 dict 를 타입으로 본 형태.

```mermaid
classDiagram
  class DatasetDescriptor {
    +str name
    +ndarray series
    +DataFrame df
    +int horizon
    +int context
    +int freq
    +str? timestamp_col
    +str value_col
    +str[]? covariate_cols
    +str[]? multi_target
  }
```

---

## 3. Sequence Diagram — 라이브 예측 (UI → SSE)

브라우저에서 `Run forecast` 버튼을 누른 순간부터 차트가 그려질 때까지의 전체
호출 경로.

```mermaid
sequenceDiagram
  autonumber
  actor User as 👤 User
  participant App as App.tsx
  participant Client as api/client.ts
  participant Vite as Vite Proxy (:5173)
  participant API as FastAPI (:8088)
  participant Loader as data.loaders
  participant Reg as models.registry
  participant Adapter as Chronos/TimesFM Adapter
  participant GPU as CUDA

  User->>App: click "Run forecast"
  App->>Client: predictStream(model, dataset)
  Client->>Vite: EventSource GET /api/predict/stream?...
  Vite->>API: GET /predict/stream?... (prefix stripped)
  API-->>Client: event: start

  API->>API: predict_stream(generator)
  API-->>Client: event: progress {stage:"load_data"}
  API->>Loader: load_dataset(key, cfg)
  Loader-->>API: DatasetDescriptor

  API-->>Client: event: progress {stage:"load_model"}
  API->>Reg: get_model(model, cfg)
  alt 캐시 히트
    Reg-->>API: cached adapter (~0 ms)
  else 캐시 미스 (최초)
    Reg->>Adapter: __init__(cfg)
    Adapter->>GPU: load weights (bf16)
    GPU-->>Adapter: ready
    Reg->>Reg: _CACHE[key] = adapter
    Reg-->>API: new adapter (~수십 초)
  end

  API->>Adapter: predict(series, horizon, freq)
  Adapter->>GPU: forward pass
  GPU-->>Adapter: forecast tensor
  Adapter-->>API: ndarray[horizon]

  API->>API: metrics(truth, pred)
  API-->>Client: event: progress {stage:"predict_done", ms}
  API-->>Client: event: result {PredictResult}
  API-->>Client: event: end

  Client->>App: onEvent(type, data) × N
  App->>App: setStages / setResult
  App-->>User: Stream 패널 + MetricsCard + ForecastChart 렌더
```

### 3.1 에러 경로 (잘못된 데이터셋)

```mermaid
sequenceDiagram
  autonumber
  participant Client
  participant API
  participant Loader
  Client->>API: GET /predict/stream?dataset=nope
  API-->>Client: event: start
  API-->>Client: event: progress {stage:"load_data"}
  API->>Loader: load_dataset("nope", cfg)
  Loader-->>API: raise KeyError("Unknown dataset: nope. Available: [...]")
  API-->>Client: event: error {type:"KeyError", message:"..."}
  Note over Client: EventSource 가 close, App 이 setError 로 빨간 배너 표시
```

> POST `/predict` 경로에서는 동일한 KeyError 가 `HTTPException(404)` 로 매핑됨.

---

## 4. Sequence Diagram — CLI 벤치마크

```mermaid
sequenceDiagram
  autonumber
  actor Operator as 🧑‍💻 Operator
  participant CLI as main.py
  participant Bench as evaluation.benchmark
  participant Loader as data.loaders
  participant Reg as models.registry
  participant Metrics as evaluation.metrics
  participant FS as results/*.csv

  Operator->>CLI: python main.py benchmark
  CLI->>CLI: _load_cfg()
  CLI->>Bench: run_benchmark(cfg)
  loop dataset in cfg.datasets
    Bench->>Loader: load_dataset(dk, cfg)
    Loader-->>Bench: DatasetDescriptor
    loop model in cfg.models
      Bench->>Reg: get_model(mk, cfg)
      Reg-->>Bench: adapter (cached after 1st)
      Bench->>Bench: adapter.predict(ctx, h, freq)
      Bench->>Metrics: metrics(truth, pred)
      Metrics-->>Bench: {MAE, RMSE, MAPE, SMAPE}
    end
  end
  Bench-->>CLI: pd.DataFrame(rows)
  CLI->>FS: df.to_csv("benchmark_<ts>.csv")
  CLI-->>Operator: 표 + 저장 경로 출력
```

---

## 5. State Diagram — 프런트 `App.tsx` 의 forecast 라이프사이클

```mermaid
stateDiagram-v2
  [*] --> Idle: 마운트 + fetchInfo()
  Idle --> Idle: setModel / setDataset 변경
  Idle --> Streaming: click "Run forecast"
  Streaming --> Streaming: progress 이벤트 누적 (setStages)
  Streaming --> Done: result + end 이벤트
  Streaming --> ErrorState: error 이벤트
  Done --> Streaming: 다시 "Run forecast"
  ErrorState --> Streaming: 다시 "Run forecast"
  Done --> Idle: (재진입 없음, 새로 입력)
```

| 상태 | UI 결과 |
|---|---|
| `Idle` | 폼만 노출, "Pick a model + dataset…" 안내 |
| `Streaming` | 버튼 라벨 `Forecasting…` 으로 변경, Stream 패널이 단계 누적 표시 |
| `Done` | 메트릭 카드 + ForecastChart 렌더, 버튼 라벨 원복 |
| `ErrorState` | 빨간 배너에 `{type}: {message}` 출력 |

---

## 6. Sequence — Walk-Forward CV (모델 캐시 효과)

```mermaid
sequenceDiagram
  autonumber
  participant CLI as main.py cv-all
  participant Bench as walk_forward_cv
  participant Reg as get_model + _CACHE
  participant Adapter
  Note over CLI: 데이터셋 × 모델 × fold 의 3중 루프
  CLI->>Bench: walk_forward_cv(cfg, "co2")
  Bench->>Reg: get_model("chronos_2")
  Reg->>Adapter: __init__ (HF 가중치 + GPU 로드)
  Reg-->>Bench: adapter
  loop n_folds folds
    Bench->>Adapter: predict(ctx, h)
  end
  CLI->>Bench: walk_forward_cv(cfg, "aus_temp")
  Bench->>Reg: get_model("chronos_2")
  Reg-->>Bench: cached adapter (재초기화 없음 ✅)
  loop n_folds folds
    Bench->>Adapter: predict(ctx, h)
  end
```

---

## 7. 다이어그램 갱신 가이드

- **새 모델 추가**: §2 Class Diagram 에 어댑터 클래스를 추가하고
  `ModelAdapter` 인터페이스에 새 capability 가 생겼다면 함께 갱신.
- **새 엔드포인트**: §1 Component Diagram 의 FastAPI 박스, 그리고 필요하면
  §3 같은 Sequence 다이어그램을 추가.
- **상태 머신 변경**: §5 State Diagram 에 새 상태/전이를 추가하고 표도 함께
  업데이트.
