# DBSignal 프로젝트 핸드오프 가이드

**작성일**: 2026-03-18
**목적**: 다음 에이전트에게 프로젝트 전체 맥락과 남은 작업을 전달

---

## 1. 프로젝트 개요

### DBSignal이란?
DB 트랜잭션 로그를 **신호 공간(Wavelet/FFT/Entropy 등)으로 변환**하여 정상 baseline signal을 구축하고, 차이 기반 이상 탐지를 수행하는 프로젝트.

### 핵심 발견
1. **Per-event 탐지 천장**: 46-dim 특성으로 PCA+SPE 적용 시 AUC=0.926이 한계. 공격 이벤트의 66.7%가 정상과 구분 불가 (T1110 brute force SPE ratio 1.7x)
2. **모달리티 갭**: 시간 패턴, 세션 구조, 쿼리 내용이 per-event 특성에 없음
3. **다중 모달 돌파**: 3채널 앙상블(Extended PCA + Temporal/Session + Query)으로 AUC=0.976 (순수 비지도 0.949)
4. **PCA > Autoencoder**: 46-dim tabular에서 선형 PCA가 비선형 AE보다 우수
5. **SCSSAD negative result**: 세션 스펙트럼 시그니처는 효과 없음 (97% 세션이 L=1)

### 타겟 학회
**RAID 2026** (29th International Symposium on Research in Attacks, Intrusions and Defenses)
- 마감: **2026-04-16** (AoE)
- 포맷: LNCS, 20p (references 제외), appendix 무제한
- Double-blind

---

## 2. 디렉토리 구조

```
/workspace/dbsignal/
├── data/                          데이터
│   ├── normal_only/                 정상 516K events (17h)
│   ├── labeled/{train,val,test}/    라벨 14.5M/2.25M/1.92M events
│   ├── features_v3/                 46-dim 사전 추출 특성
│   ├── smd/                         SMD 벤치마크 (28서버 × 38dim)
│   ├── augmented/tabddpm_v3/       합성 데이터 2,328건
│   ├── loso_v3/fold_{1..8}/        LOSO 교차검증
│   └── prepared/                    LSTM-AE용 전처리 윈도우
│
├── src/                           소스 코드 (37 .py files)
│   ├── shared/
│   │   ├── common.py                데이터 로딩, 비닝 유틸리티
│   │   └── transforms.py            DWT, FFT, SampEn, 슬라이딩 윈도우
│   ├── experiments/
│   │   ├── core/                    V1-V9 + AE + Breakthrough + SCSSAD + 기준선
│   │   ├── tuning/                  HP 튜닝 (913+ 조합)
│   │   ├── enhanced/                다중해상도 + OR결합
│   │   ├── validation/              LOSO + Val/Test
│   │   └── augmented/               합성 데이터 통합
│   └── smd/                         SMD 실험 코드
│
├── results/                       실험 결과 (JSON + PNG)
│   ├── V1~V9_*/                     기본 실험 9개
│   ├── breakthrough/                AUC 돌파 (0.970)
│   ├── separation/                  비지도 vs 지식증강 (0.949 vs 0.976)
│   ├── scssad/                      SCSSAD (0.951, negative result)
│   ├── smd/                         SMD 교차 도메인 (PA-F1=0.916)
│   ├── autoencoder/                 FAE(0.838) + LSTM-AE(0.865)
│   ├── paper_baselines/             IF(0.818), OCSVM(0.665), DeepLog(0.500)
│   ├── paper_stats/                 Bootstrap CI + DeLong + Ablation
│   ├── validation/                  LOSO + Val/Test 검증
│   ├── tuning/                      v1~v9 튜닝 결과
│   └── summary/                     종합 보고서
│
├── docs/                          프로젝트 문서 (10개)
│   ├── 01_dbsignal_idea_reinforced.md   아이디어 + 이론
│   ├── 02_verification_plan.md          V1-V9 실험 계획
│   ├── 03_final_report.md               실험 결과 + 튜닝
│   ├── 04_enhanced_pipeline_report.md   다중해상도 + OR결합
│   ├── 05_validation_report.md          일반화 검증
│   ├── 06_autoencoder_plan.md           AE 계획
│   ├── 07_augmented_integration_report.md  합성 데이터
│   ├── 08_autoencoder_report.md         AE 결과
│   ├── 09_auc_bottleneck_analysis.md    AUC 병목 분석
│   └── 10_auc_breakthrough_report.md    돌파 보고서
│
├── paper/                         논문 준비 문서 (12개)
│   ├── 01_publication_feasibility.md    타당성 분석
│   ├── 02_paper_experiments.md          기준선 + 통계
│   ├── 03_additional_datasets.md        추가 데이터셋 조사
│   ├── 04~09_*.md                       SMD/분리/SCSSAD 계획+결과
│   ├── 10_target_venues.md              학회 조사
│   └── 12_revision_changelog.md         수정 이력
│
├── paper_writing/                 RAID 제출용 LaTeX (LNCS)
│   ├── main.tex                     메인 (20p + refs + appendix)
│   ├── main_named.pdf               22p, 저자 포함
│   ├── main_anonymous.pdf           22p, 익명 (제출용)
│   ├── sections/*.tex               8 섹션 + appendix
│   ├── figures/*.pdf                6 figures
│   └── references/references.bib   53 BibTeX entries
│
├── arxiv_writing/                 arXiv 프리프린트 (article class)
│   ├── main.pdf                     41p, 전체 상세
│   ├── dbsignal_arxiv.tar.gz       제출 패키지
│   ├── sections/*.tex               8 섹션 + appendix
│   └── figures/*.pdf                6 figures
│
├── paper_rebuttal/                논문 보강 작업 (현재 진행 중)
│   ├── docs/
│   │   ├── 00_rebuttal_plan.md      실행 계획
│   │   ├── 01_논문_약점_분석.md      9가지 약점
│   │   ├── 02_보강_전략.md           대응 전략
│   │   └── 03_agent_handoff_guide.md 이 문서
│   ├── experiments/                 보강 실험 코드 (작성 예정)
│   └── results/                     보강 실험 결과 (생성 예정)
│
├── progress.md                    전체 진행 추적
└── CLAUDE.md                      프로젝트 가이드
```

---

## 3. 핵심 실험 결과 요약

### 주요 AUC 수치 (모두 검증 완료)

| 방법 | AUC | 출처 JSON |
|---|---|---|
| DeepLog LSTM | 0.500 | results/paper_baselines/baselines_report.json |
| OCSVM | 0.665 | 동일 |
| Isolation Forest | 0.818 | 동일 |
| FAE (Feedforward AE) | 0.838 | results/autoencoder/dpae/autoencoder_summary.json |
| LSTM-AE + CUSUM | 0.865 | 동일 |
| **PCA+SPE (46-dim, k=30)** | **0.926** | results/validation/validation_report.json |
| **Pure Unsupervised (16-dim)** | **0.949** | results/separation/separation_report.json |
| SCSSAD (session spectral) | 0.951 | results/scssad/scssad_report.json |
| **Breakthrough ensemble (A+B)** | **0.970** | results/breakthrough/breakthrough_report.json |
| **Full Breakthrough (23-dim)** | **0.976** | results/separation/separation_report.json |

### 0.970 vs 0.976 차이 (중요!)
- **0.970**: 14-dim Extended PCA × 0.9 + Temporal Channel × 0.1 (weighted ensemble)
- **0.976**: 23-dim 전체 특성 (Tier 1+2+3) PCA+SPE 단독 (separation 실험)
- 앙상블(0.970) < 단일채널(0.976) = "앙상블 패러독스" → 논문에서 설명됨

### SMD 교차 도메인
- PCA+SPE: AUC=0.832, PA-F1=0.916 (OmniAnomaly 0.85 초과)
- DWT+SampEn: AUC=0.900

### 통계 검정
- Bootstrap 95% CI: 모든 주요 비교 non-overlapping
- DeLong test: 모든 쌍 p < 0.001
- LOSO 8-fold: mean AUC 0.937 ± 0.039

---

## 4. 환경 설정

```bash
# 가상환경 활성화
source /workspace/dbsignal/.venv/bin/activate

# 사용 가능한 패키지
# numpy, scipy, pandas, matplotlib, seaborn, pywavelets, scikit-learn,
# statsmodels, stumpy, torch (2.10.0+cpu)

# PyTorch 주의사항
import torch
torch.set_num_threads(1)  # 반드시! 기본 28 threads → 255x 속도 저하

# 공유 유틸리티
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common, transforms

# LaTeX
pdflatex + bibtex 설치됨
LNCS: paper_writing/llncs.cls, splncs04.bst
```

---

## 5. 논문 현재 상태

### RAID (paper_writing/)
- **18p 본문 + 4p refs + 3p appendix = 22p**
- 제한: 20p (refs 제외) → 본문 16p로 여유 있음
- Overfull: 1건 (1.26pt, 무시 가능)
- 제목: "Breaking the Per-Event Detection Ceiling in Database Monitoring via Multi-Modal Signal Analysis"
- 저자: Hyeonseop Shin (SNU, ORCID), Seyeon Kim (Independent)

### arXiv (arxiv_writing/)
- **41p 전체 상세**
- 동일 제목, 동일 저자

---

## 6. 남은 작업: 논문 보강 (paper_rebuttal/)

### 🔴 필수 (reject 방지) — Week 1

#### 보강 1: Dataset Bias 실험 (2-3일)
- **목표**: T1110 dominance(87.2%)가 결과를 왜곡하지 않음을 증명
- **실험**:
  - 1A: Balanced (T1110=T1190=T1213 각 ~62K)
  - 1B: T1110 제거 (나머지만)
  - 1C: T1110=20% (현실적 비율)
- **코드**: `paper_rebuttal/experiments/run_dataset_bias.py`
- **데이터**: `data/features_v3/test_*.npy` (서브샘플링, PCA 재학습 불필요)
- **평가**: AUC, per-attack TPR, ceiling 유지 여부
- **성공 기준**: Balanced에서도 AUC > 0.90, 66.7% 분포 중첩 유지

#### 보강 2: Threat Model + Evasion (2-3일)
- **목표**: RAID 필수 체크리스트 충족
- **추가할 내용**:
  - Threat model 정의 (black-box attacker, DB 기능 정상 사용 제약)
  - Low-rate T1110 시뮬레이션 (초당 1건 vs 현재 4,300건/10초)
  - Mimicry SQL injection (sleep/union 제거)
  - 기존 evasion 증거 분석 (T1070=0%, T1041=0%)
- **코드**: `paper_rebuttal/experiments/run_evasion.py`
- **논문 반영**: Problem Analysis에 Threat Model 서브섹션, Discussion에 Evasion 분석

#### 보강 3: Novelty Reframing (2일)
- **목표**: "incremental" 비판 차단
- **변경**: "multi-modal framework" → "detection ceiling theory + proof"
- **핵심 주장**: 5개 알고리즘(PCA, IF, OCSVM, FAE, LSTM-AE)이 동일 천장에 수렴 = algorithm-agnostic proof
- **SCSSAD 강화**: "When Spectral Methods Fail" — 일반 원칙 도출
- **작업**: 순수 글쓰기 (코드 없음)

### 🟡 권장 (accept 확률 상승) — Week 2

#### 보강 4: DBPA 추가 데이터셋 (5-7일)
- SIGMOD 2023, PostgreSQL 성능 이상, MIT license
- `paper/03_additional_datasets.md` 참고
- PCA+SPE 직접 적용 가능

#### 보강 5: Explainability (2-3일)
- PCA loadings 기반 feature attribution (SHAP 불필요)
- residual_j² / SPE(x) = 각 특성의 기여도
- Per-attack feature heatmap

#### 보강 6: Latency/Online 실측 (2-3일)
- IncrementalPCA로 online detection
- 실제 latency/throughput 측정

### ⬜ Skip
- Channel C 강화 (LLM): 28일 내 불가
- LogBERT: CPU pretraining 불가

---

## 7. 코드 작성 가이드

### 공통 패턴 (기존 실험 참고)
```python
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')
import numpy as np
import json
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import common

# 데이터 로딩
base = Path('/workspace/dbsignal/data/features_v3')
train_feats = np.load(base / 'train_features.npy', mmap_mode='r')
train_anom = np.load(base / 'train_anomaly_labels.npy')
test_feats = np.load(base / 'test_features.npy', mmap_mode='r')
test_anom = np.load(base / 'test_anomaly_labels.npy')
test_labels = np.load(base / 'test_labels.npy')  # 14-class

# PCA+SPE 패턴
rng = np.random.RandomState(42)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, 100000, replace=False)
scaler = StandardScaler().fit(np.array(train_feats[fit_idx]))
pca = PCA(n_components=30).fit(scaler.transform(np.array(train_feats[fit_idx])))

# 배치 스코어링 (대량 데이터)
def score_spe(feats, scaler, pca, batch=500000):
    spe = np.zeros(len(feats))
    for i in range(0, len(feats), batch):
        b = scaler.transform(np.array(feats[i:i+batch]))
        r = pca.inverse_transform(pca.transform(b))
        spe[i:i+len(b)] = np.mean((b - r)**2, axis=1)
    return spe

# 결과 저장
common.save_report(results_dict, Path('paper_rebuttal/results/xxx/report.json'))
```

### Label 매핑
```python
meta = json.load(open(base / 'metadata.json'))
label_names = list(meta['train']['label_distribution'].keys())
# 0=Normal, 1=T1190, 2=T1110, 3=T1078, 4=T1059.004, 5=T1136,
# 6=T1098, 7=T1546, 8=T1213, 9=T1005, 10=T1029, 11=T1041, 12=T1486, 13=T1485, 14=T1070 (14개)
```

### 결과 → 논문 반영 프로세스
1. `paper_rebuttal/experiments/` 에 실험 코드 작성
2. `paper_rebuttal/results/` 에 JSON + PNG 저장
3. 결과 확인 후 `paper_writing/sections/` 에 LaTeX 반영
4. `cd paper_writing && pdflatex + bibtex + pdflatex + pdflatex` 로 재컴파일
5. `arxiv_writing/`에도 동일 반영 (확장 버전)

---

## 8. 핵심 참고 파일

| 용도 | 파일 |
|---|---|
| 프로젝트 전체 진행 | `progress.md` |
| 아이디어 + 이론 | `docs/01_dbsignal_idea_reinforced.md` |
| AUC 병목 원인 | `docs/09_auc_bottleneck_analysis.md` |
| 돌파 상세 | `docs/10_auc_breakthrough_report.md` |
| 논문 약점 분석 | `paper_rebuttal/docs/01_논문_약점_분석.md` |
| 보강 전략 | `paper_rebuttal/docs/02_보강_전략.md` |
| 보강 실행 계획 | `paper_rebuttal/docs/00_rebuttal_plan.md` |
| RAID 논문 현재 | `paper_writing/main.tex` + `sections/` |
| Breakthrough 코드 | `src/experiments/core/run_breakthrough.py` |
| 기존 기준선 코드 | `src/experiments/core/run_paper_baselines.py` |

---

## 9. 주의사항

### 수치 정확성
- 모든 AUC 값은 JSON ground truth와 검증 완료
- 0.970 (A+B weighted) vs 0.976 (23-dim full) 반드시 구분
- SMD PA-F1은 **0.916** (0.917이 아님)
- MITRE 기법은 **14개** (15개가 아님)

### 컴파일
- RAID: `cd paper_writing && pdflatex + bibtex + pdflatex + pdflatex`
- arXiv: `cd arxiv_writing && pdflatex + bibtex + pdflatex + pdflatex`
- RAID는 `\cite{}` (splncs04), arXiv는 `\citep{}` (natbib)

### PyTorch
- `torch.set_num_threads(1)` 필수 (기본 28 threads → CPU thrashing)
- 시스템 Python 3.10 torch 잔여물 이미 제거됨

### 데이터 로딩
- features_v3: `mmap_mode='r'` 사용 (6.3M × 46 float)
- labeled/train parquet: 10GB → 필요한 컬럼만 로드
- `common.load_labeled_train(include_augmented=True)` 로 합성 데이터 포함 가능
