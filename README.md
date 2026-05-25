# tsfm-zeroshot-forecast

세 가지 시계열 파운데이션 모델(**TimesFM 2.0**, **Chronos-Bolt**, **Chronos-2**)을
RTX 4060 8GB 한 장 위에서 zero-shot 으로 비교하는 벤치마크.
FastAPI + React 풀스택으로 묶여 있어, SSE 로 추론 진행 단계를 라이브 스트리밍하며
브라우저에서 바로 결과를 확인할 수 있다.

![라이브 데모 — TimesFM 2.0 × Bike Demand, 24시간 horizon, 343ms 추론](demo.png)
<sub>↑ TimesFM 2.0 zero-shot 예측 (Bike Demand, 24시간 horizon, RTX 4060에서 343 ms).
회색이 실측, 파란색이 예측. 상단 Stream 패널은 SSE 진행 이벤트를 실시간으로 누적 표시.</sub>

---

## 왜 만들었나

시계열 파운데이션 모델은 "사전학습된 단일 체크포인트가 미지의 도메인을 fine-tuning
없이 예측한다"고 주장한다. 이 저장소는 그 주장을 동일한 파이프라인으로 검증한다.

- **동일한 로더·동일한 메트릭·동일한 horizon 규약** 을 4개 데이터셋 × 3개 모델에
  걸쳐 적용 → 숫자가 그대로 비교 가능.
- **단일 hold-out 이 아닌 walk-forward CV** 로 평균 ± 표준편차까지 산출.
- **라이브 UI** — 브라우저에서 모델과 데이터셋을 고르고 SSE 단계가 도착하는 걸 보면서
  예측 vs 실측 차트를 즉시 확인.
- **CO2 데이터에서 task-specific 학습 모델과의 직접 비교** — zero-shot 이 실제로
  맞춤 학습 모델과 견줄 수 있는지 확인.

---

## 핵심 결과

### Walk-forward CV — MAE 평균 ± 표준편차 (낮을수록 좋음, 10 folds)

| 데이터셋 (horizon) | Chronos-Bolt (48M) | Chronos-2 (120M) | TimesFM 2.0 (500M) |
|---|---|---|---|
| CO2 (12개월) | 0.666 ± 0.207 | 0.735 ± 0.275 | **0.479 ± 0.276** |
| 호주 기온 (30일) | 3.472 ± 1.314 | **2.224 ± 0.352** | 2.876 ± 0.873 |
| 자전거 수요 (24시간) | 24.230 ± 6.624 | **23.370 ± 5.679** | 26.752 ± 8.725 |
| 월마트 매출 (8주) | — | — | — |

### CO2 hold-out — zero-shot vs 맞춤 학습 모델

| 순위 | 모델 | MAE (ppm) | 유형 |
|---|---|---|---|
| 🥇 | TimesFM 2.0 | **0.630** | Zero-shot |
| 🥈 | LSTM | 0.631 | Trained |
| 🥉 | Chronos-Bolt-small | 0.766 | Zero-shot |
| 4 | Chronos-2 | 0.795 | Zero-shot |
| 5 | Hybrid | 0.836 | Trained |
| 6 | Transformer | 1.311 | Trained |

→ TimesFM 2.0 zero-shot 이 이 도메인에서 **맞춤 학습된 LSTM 과 동등** —
"파운데이션 모델 + 학습 없음" 패러다임의 실효성을 보여주는 결과.
전체 CSV 는 [`backend/results/`](backend/results/) 참고.

---

## 빠른 시작

### 1. 백엔드 (FastAPI, :8088)

```bash
conda activate py311_pt
cd backend
pip install -r requirements.txt
python main.py serve            # http://127.0.0.1:8088
```

동작 확인:

```bash
curl localhost:8088/
curl -N "localhost:8088/predict/stream?model=chronos_bolt_small&dataset=co2"
```

### 2. 프론트엔드 (Vite, :5173 — `/api` 를 :8088 로 프록시)

```bash
cd frontend
npm install
npm run dev                     # http://127.0.0.1:5173
```

백엔드가 함께 떠 있는 상태에서 위 URL 을 열면 화면 상단 스크린샷의 페이지가 보인다.
모델·데이터셋을 고르고 `Run forecast` 를 누르면 SSE 스트림이 패널을 라이브로 채운다.

### 3. CLI (`backend/` 에서 실행)

```bash
# 전체 그리드 (데이터셋 4 × 모델 3)
python main.py benchmark

# Walk-forward CV (단일 데이터셋, 또는 모델 캐시를 공유하는 전체 데이터셋)
python main.py cv --dataset co2
python main.py cv-all

# 단발 zero-shot 예측
python main.py predict --model timesfm_2_0_500m --dataset co2

# 단변량 vs 미래-기지 공변량 (Chronos-2 전용)
python main.py covariates --dataset bike
```

결과물은 `backend/results/<command>_<timestamp>.csv` 에 저장된다.

---

## HTTP API

| 메서드 | 경로 | 용도 |
|---|---|---|
| GET | `/` | 헬스 체크 + 사용 가능한 데이터셋 / 모델 / CUDA 정보 |
| POST | `/predict` | 단발 예측 (JSON body) |
| GET | `/predict/stream` | 위와 동일하지만 SSE — `start → load_data → load_model → predict_done → result → end` 순으로 이벤트 발행 |
| GET | `/benchmark` | 전체 그리드 실행 후 CSV 반환 |

SSE 채널이 위 스크린샷의 라이브 "Stream" 패널을 구동한다. 에러는
`event: error` 와 구조화된 `{type, message}` payload 로 도착한다 (예: 알 수 없는
데이터셋 → `KeyError` 와 함께 사용 가능한 키 목록 안내).

---

## 디렉터리 구조

```
tsfm-zeroshot-forecast/
├── backend/                          # Python / FastAPI / 모델 추론
│   ├── main.py                       - CLI (benchmark/cv/cv-all/predict/covariates/serve)
│   ├── requirements.txt
│   ├── configs/config.yaml           - 데이터셋 + 모델 + 평가 설정
│   ├── src/
│   │   ├── api/main.py               - FastAPI + SSE 스트리밍
│   │   ├── data/loaders.py           - 통합 데이터셋 로더 (bike 데이터 gap 처리 포함)
│   │   ├── models/registry.py        - Chronos / TimesFM 어댑터 (공변량 지원, 캐싱)
│   │   └── evaluation/
│   │       ├── metrics.py            - MAE/RMSE/MAPE/SMAPE
│   │       └── benchmark.py          - 그리드 + walk-forward + 공변량 평가
│   └── results/                      - 벤치마크 CSV 출력
├── frontend/                         # React + Vite + Tailwind + Recharts
│   ├── vite.config.ts                - /api → :8088 프록시
│   └── src/
│       ├── App.tsx                   - 라이브 SSE 스트리밍 UI
│       ├── components/               - ForecastChart (Recharts), MetricsCard
│       └── api/client.ts             - 타입드 API 클라이언트 (EventSource SSE 포함)
├── docs/
│   ├── ARCHITECTURE.md               - 레이어 구성, 데이터 흐름, 핵심 설계 결정
│   └── UML.md                        - 컴포넌트 / 클래스 / 시퀀스 / 상태 다이어그램 (Mermaid)
└── demo.png                          - README 상단에 사용된 스크린샷
```

---

## 더 읽어보기

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 계층형 아키텍처, 진입점별
  데이터 흐름, 핵심 설계 결정 (어댑터 패턴, 모델 싱글톤 캐시, 단일 YAML source
  of truth, SSE UX, Vite 프록시).
- [`docs/UML.md`](docs/UML.md) — 라이브 예측 경로, CLI 벤치마크, 모델 캐시 재사용,
  React 상태 머신을 다루는 Mermaid 컴포넌트 / 클래스 / 시퀀스 / 상태 다이어그램.
