# DBSignal Agent Guide

DB 트랜잭션을 변환 공간(Wavelet/FFT/Entropy/Graph Spectral)으로 옮겨 baseline signal을 구축하고, 차이 기반 이상 탐지를 검증하는 프로젝트.

## Documents

- `docs/01_dbsignal_idea_reinforced.md` — 아이디어 및 이론적 배경
- `docs/02_verification_plan.md` — V1-V9 실험 상세 계획
- `progress.md` — 진행상황 추적 (실험 완료 시 반드시 업데이트)

## Environment

```bash
source /workspace/dbsignal/.venv/bin/activate
```

Packages: numpy, scipy, pandas, matplotlib, seaborn, pywavelets, scikit-learn, statsmodels, stumpy

## Data

| Path | Description |
|---|---|
| `data/normal_only/events.parquet` | 순수 정상 516K events (baseline용, 231MB) |
| `data/labeled/{train,val,test}/events.parquet` | 라벨링된 로그 (train 10GB — 컬럼 선택 로드 필수) |
| `data/features_v3/*.npy` | Pre-extracted 46-dim features (mmap 가능) |

## Experiment Flow

```
V1 (Periodicity, gate) → V2, V8, V9 (parallel) → V3, V5, V6 (parallel) → V4, V7 (parallel)
```

## Output

- 결과물: `results/V{N}/` 디렉토리에 저장
- 공유 유틸: `results/shared/common.py`
- 각 실험은 `v{N}_report.json` (파라미터, 메트릭, verdict) + `.png` plots 필수

## Notes

- oh-my-claudecode의 플러그인/스킬 중 작업에 적합한 것을 골라 적극 활용할 것
- 작업 완료 후 반드시 `progress.md`에 진행상황을 업데이트할 것
