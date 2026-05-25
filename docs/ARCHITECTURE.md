# 아키텍처 (Architecture)

`tsfm-zeroshot-forecast`는 세 가지 시계열 파운데이션 모델
(**TimesFM 2.0**, **Chronos-Bolt**, **Chronos-2**) 을 RTX 4060 8GB 단일 GPU
위에서 zero-shot 으로 비교·시각화하는 풀스택 벤치마크 시스템이다.

---

## 1. 시스템 개요

```
┌────────────────────────────────────────────────────────────────────┐
│  Browser (React SPA)                                               │
│    - 모델/데이터셋 선택  ─►  EventSource(/api/predict/stream)      │
│    - Recharts 로 truth vs prediction 라인 차트                     │
└─────────────────────┬──────────────────────────────────────────────┘
                      │  HTTP + SSE  (Vite dev proxy: /api → :8088)
┌─────────────────────▼──────────────────────────────────────────────┐
│  FastAPI (uvicorn, :8088)                                          │
│    GET  /                health + 메타데이터                       │
│    POST /predict         단발 예측                                  │
│    GET  /predict/stream  SSE 진행 이벤트 + 결과                    │
│    GET  /benchmark       4×3 그리드 벤치 CSV                       │
└─────────────────────┬──────────────────────────────────────────────┘
                      │  파이썬 함수 호출
┌─────────────────────▼──────────────────────────────────────────────┐
│  Domain layer                                                      │
│    data.loaders       CSV → 정규화된 dict (series, df, horizon …)  │
│    models.registry    ChronosAdapter / TimesFMAdapter (싱글톤 캐시)│
│    evaluation         metrics + run_benchmark / walk_forward / cov │
└─────────────────────┬──────────────────────────────────────────────┘
                      │  torch + transformers / timesfm SDK
┌─────────────────────▼──────────────────────────────────────────────┐
│  GPU (CUDA, bfloat16)                                              │
│    HuggingFace 가중치  ─►  in-process 추론                         │
└────────────────────────────────────────────────────────────────────┘
```

진입점은 두 가지:

- **CLI** (`backend/main.py`) — 벤치마크/CV/단발 예측을 터미널에서 실행, 결과는
  `backend/results/*.csv` 로 저장.
- **HTTP API** (`backend/src/api/main.py`) — 동일한 도메인 함수를 FastAPI
  로 노출해 SPA가 사용. SSE 로 진행 단계를 라이브 스트리밍.

---

## 2. 레이어 구성

| 레이어 | 위치 | 책임 | 외부 의존 |
|---|---|---|---|
| **Presentation** | `frontend/src/` | 입력 폼, 라이브 스트림 표시, Recharts 차트 | React, Recharts, Tailwind |
| **API** | `backend/src/api/main.py` | HTTP/SSE 어댑팅, 요청 검증, 예외→HTTP 매핑 | FastAPI, Pydantic |
| **Orchestration (CLI)** | `backend/main.py` | argparse 서브커맨드, 결과 CSV 저장 | argparse, pandas |
| **Domain — Data** | `backend/src/data/` | YAML config 기반 CSV 로딩, gap-aware 정제 | pandas, numpy |
| **Domain — Model** | `backend/src/models/` | Chronos/TimesFM 어댑터 통합, 싱글톤 캐시 | torch, chronos, timesfm |
| **Domain — Eval** | `backend/src/evaluation/` | 그리드 벤치, walk-forward CV, 공변량 비교, 메트릭 | pandas, numpy |
| **Config** | `backend/configs/config.yaml` | 데이터셋·모델·평가 설정 단일 출처 | PyYAML |

각 레이어는 위에서 아래로만 의존하며, 도메인 계층은 FastAPI / argparse 어느
쪽에도 묶이지 않음 (둘 다 동일한 `load_dataset`, `get_model`, `metrics` 를 호출).

---

## 3. 데이터·실행 흐름

### 3.1 단발 예측 (UI → SSE)

1. 사용자가 브라우저에서 `Run forecast` 클릭.
2. `App.tsx` 가 `predictStream(model, dataset)` → `EventSource('/api/predict/stream?...')` 생성.
3. Vite dev 서버가 `/api` 프리픽스를 벗기고 `127.0.0.1:8088` 로 프록시.
4. `predict_stream` 핸들러가 `start → load_data → load_model → predict_done → result → end`
   SSE 이벤트를 차례로 yield.
5. 내부적으로 `_do_predict` 가
   `load_dataset` → `get_model` (캐시) → `adapter.predict` → `metrics` 를 호출.
6. 프론트는 이벤트별로 React state 를 갱신해 stream 패널, 메트릭 카드, 차트를
   순차 렌더.

### 3.2 그리드 벤치마크 (CLI)

```
main.py benchmark
  └─► run_benchmark(cfg)
        ├─ list_datasets / list_models
        ├─ for each (dataset, model):
        │    load_dataset → get_model → predict → metrics
        └─ DataFrame → results/benchmark_<ts>.csv
```

### 3.3 Walk-forward CV (단일 또는 전체 데이터셋)

`walk_forward_cv` 는 시계열 끝에서부터 `step` 만큼 거꾸로 미끄러뜨리며 `n_folds`
개의 (context, truth) 쌍을 만들고 모델마다 fold 별 메트릭을 계산.
`cmd_cv_all` 은 데이터셋을 순회하면서 모델 캐시를 공유해 로딩 비용을 절감.

### 3.4 공변량(covariate-aware) 평가

`run_covariate_eval(cfg, dataset, model_key="chronos_2")`:
- Univariate 결과(`predict_df`) 와 known-future covariate 결과를 한 번에 실행해
  동일 truth 에 대해 두 변형을 비교.
- 어댑터가 `supports_covariates` 가 아니면 즉시 거부 → Chronos-2 전용 경로.

---

## 4. 핵심 설계 결정

### 4.1 어댑터 패턴으로 SDK 차이 흡수

Chronos / TimesFM 은 입력 텐서 모양·SDK 호출 규약이 모두 다르다.
도메인 계층은 두 어댑터가 동일한 `predict(series, horizon, freq)` 시그니처를
구현하도록 강제해, `benchmark.py` / API 가 모델 차이를 알 필요가 없게 함.
공변량처럼 일부 모델만 지원하는 기능은 `supports_covariates` 같은 capability
플래그로 노출.

### 4.2 모듈 레벨 싱글톤 캐시

`models.registry._CACHE` 가 `get_model` 의 결과를 키별로 보관. 첫 호출에서
HuggingFace 가중치를 받아 GPU 로 올리고, 이후 호출은 같은 인스턴스를 재사용.
- API 프로세스 수명 동안 VRAM 점유가 누적되므로 8GB 한계 안에서 *동시* 로드할
  모델 수를 제한해 두는 게 안전 (config 에서 명시적으로 모델을 선택).
- CV / benchmark 가 같은 모델로 여러 dataset 을 도는 시나리오에서 로딩 비용을
  사실상 0 으로 만듦.

### 4.3 단일 설정 파일 (`configs/config.yaml`)

데이터셋 경로·컬럼·horizon·context, 모델 repo·dtype, eval 파라미터, API
호스트/포트가 한 YAML 에 모여 있어 CLI 와 API 가 동일한 사실(source of truth)
을 본다. 새 데이터셋·모델을 더하려면 YAML 한 곳만 수정.

### 4.4 SSE 로 “라이브 ML 진행” UX

장시간 추론을 단순 POST 로 노출하면 사용자에게 정적인 스피너밖에 못 준다.
서버는 `start / load_data / load_model / predict_done / result / end` 이벤트를
분리해 흘려보내고, 프런트는 ms 타임스탬프와 함께 누적 표시. 모델 첫 로딩(수십
초) 과 두 번째 호출(수백 ms) 의 차이가 UX 에 즉시 드러남.

### 4.5 Vite 프록시로 CORS 회피

`/api` 만 백엔드로 프록시하므로 같은 오리진(127.0.0.1:5173) 안에서 SSE 가 동작
하고 CORS 설정이 필요 없음. 운영 배포 시에는 별도의 reverse proxy(nginx 등)
로 동일 규칙을 재현.

---

## 5. 배포 토폴로지 (로컬 개발)

| 프로세스 | 명령 | 포트 | 비고 |
|---|---|---|---|
| FastAPI | `python main.py serve` | 8088 (0.0.0.0) | uvicorn, GPU 사용 |
| Vite dev | `npm run dev` | 5173 (127.0.0.1) | `/api` → :8088 프록시 |
| Browser | http://127.0.0.1:5173 | — | SSE 로 :5173 만 알면 됨 |

운영 빌드는 `npm run build` 로 `frontend/dist/` 정적 번들을 만들고, FastAPI
혹은 nginx 가 함께 서빙하면 단일 오리진으로 묶을 수 있음 (현재 코드엔
운영용 정적 마운트는 포함되지 않음).

---

## 6. 디렉터리 구조

```
tsfm-zeroshot-forecast/
├── backend/
│   ├── main.py                       CLI 진입점 (benchmark/cv/predict/serve/…)
│   ├── configs/config.yaml           datasets + models + eval + api
│   ├── requirements.txt
│   ├── src/
│   │   ├── api/main.py               FastAPI + SSE
│   │   ├── data/loaders.py           load_dataset / list_datasets
│   │   ├── models/registry.py        ChronosAdapter / TimesFMAdapter / get_model
│   │   └── evaluation/
│   │       ├── metrics.py            MAE/RMSE/MAPE/SMAPE
│   │       └── benchmark.py          run_benchmark / walk_forward_cv / run_covariate_eval
│   ├── notebooks/                    탐색용
│   ├── tests/                        (placeholder)
│   └── results/                      벤치 CSV 출력물
├── frontend/
│   ├── vite.config.ts                /api → :8088 proxy
│   ├── src/
│   │   ├── main.tsx                  React 진입점
│   │   ├── App.tsx                   메인 UI + SSE 핸들러
│   │   ├── components/
│   │   │   ├── ForecastChart.tsx     Recharts LineChart
│   │   │   └── MetricsCard.tsx       메트릭 타일
│   │   └── api/client.ts             fetchInfo / predict / predictStream
└── docs/
    ├── ARCHITECTURE.md               (이 문서)
    └── UML.md                        Mermaid UML 다이어그램
```

---

## 7. 확장 시 가이드

- **새 모델 추가**: `models/registry.py` 에 어댑터 클래스 추가 →
  `get_model` 의 type 분기 추가 → `configs/config.yaml > models` 에 항목 추가.
  Covariate / multi-target 지원 여부는 capability 플래그로 노출.
- **새 데이터셋 추가**: `configs/config.yaml > datasets` 에 path·컬럼·horizon
  지정. `loaders._read` 가 `filter` 절을 지원하므로 단순 부분추출은 코드
  변경 없이 가능. timestamp gap 처리도 자동.
- **새 메트릭 추가**: `evaluation/metrics.py` 에 키 추가. 자동으로
  `run_benchmark` / CV / SSE 결과 dict 에 흘러 들어가지만, 프런트
  `MetricsCard` 는 명시된 항목만 렌더하므로 UI 도 같이 갱신 필요.
- **새 API 엔드포인트**: `api/main.py` 에 핸들러 추가, 도메인 계층 함수를
  직접 호출. SSE 가 필요한 작업이면 `predict_stream` 의 generator 패턴을
  복제.
