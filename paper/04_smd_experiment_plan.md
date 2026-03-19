# SMD (Server Machine Dataset) 실험 계획

## 요구사항 요약

DBSignal의 PCA+SPE 기반 이상 탐지 파이프라인을 SMD 벤치마크에 적용하여:
1. 방법론의 도메인 일반화 능력 검증
2. SOTA(OmniAnomaly, Anomaly Transformer 등) 결과와 직접 비교
3. 논문의 추가 평가 데이터셋으로 활용

## 코드 분리 원칙

SMD 실험 코드는 기존 DB-Forensic-Hybrid 코드와 **완전 분리**:
```
src/
  smd/                          ← 신규 디렉토리 (SMD 전용)
    common_smd.py                 데이터 로딩, 전처리 유틸리티
    run_smd_pca_spe.py            Exp 1: PCA+SPE 기본 파이프라인
    run_smd_signal_domain.py      Exp 2: DWT/FFT/SampEn 시계열 분석
    run_smd_transfer_entropy.py   Exp 3: Transfer Entropy 인과 분석
    run_smd_ensemble.py           Exp 4: 다중 채널 앙상블
    run_smd_baselines.py          Exp 5: IF/OCSVM 기준선
    run_smd_stats.py              Exp 6: 통계 검정 + 비교표
results/
  smd/                          ← SMD 결과 전용
    pca_spe/
    signal_domain/
    transfer_entropy/
    ensemble/
    baselines/
    stats/
data/
  smd/                          ← SMD 데이터
    train/
    test/
    test_label/
    interpretation_label/
```

---

## 데이터셋 상세

| 항목 | 값 |
|---|---|
| 출처 | OmniAnomaly (KDD 2019), Su et al. |
| 서버 | 28대 (machine-1-1 ~ machine-3-11) |
| 차원 | 38 (CPU, RAM, disk, network 등 서버 메트릭) |
| Train | 서버별 ~28K timesteps (정상 데이터) |
| Test | 서버별 ~28K timesteps (정상 + 이상 포함) |
| 라벨 | point-level binary (0=normal, 1=anomaly) |
| 추가 라벨 | interpretation_label (이상에 기여하는 차원) |
| 다운로드 | https://github.com/NetManAIOps/OmniAnomaly |
| 형식 | TXT (space-separated), 서버별 파일 |

---

## SOTA 비교 대상

| Method | Venue | SMD F1 (reported) | 비고 |
|---|---|---|---|
| OmniAnomaly | KDD 2019 | ~0.85 | SMD 원저자 |
| USAD | KDD 2020 | ~0.88 | 빠른 학습 |
| Anomaly Transformer | ICLR 2022 | ~0.92 | Association discrepancy |
| TranAD | VLDB 2022 | ~0.90 | Adversarial transformer |
| TimesNet | ICLR 2023 | ~0.90 | 2D CNN |

**목표**: DBSignal PCA+SPE가 AUC/F1 기준으로 SOTA와 경쟁 가능함을 보이거나, 시계열 방법론의 보완적 가치를 입증

---

## 실험 계획 (6단계)

### Step 0: 데이터 다운로드 + 전처리

**파일**: `src/smd/common_smd.py`
**소요**: 30분

```python
# 1. GitHub에서 SMD 다운로드
# git clone https://github.com/NetManAIOps/OmniAnomaly.git (sparse checkout for data only)
# 또는 직접 파일 다운로드

# 2. 데이터 로드 함수
def load_smd_server(server_id: str) -> dict:
    """Load train/test/labels for one server.
    Returns: {'train': np.ndarray (T, 38), 'test': np.ndarray (T, 38),
              'labels': np.ndarray (T,), 'interp_labels': np.ndarray (T, 38)}
    """

# 3. 전처리
# - StandardScaler: fit on train, transform test
# - NaN/Inf 처리
# - 서버 목록 파싱 (machine-1-1 ~ machine-3-11)

# 4. 슬라이딩 윈도우 함수
def make_windows(data, window_size=100, step=1):
    """Create sliding windows for time-series methods."""
```

**검증**: 28개 서버 × (train + test + label) = 84개 파일 로드 확인

---

### Step 1: PCA+SPE 기본 파이프라인

**파일**: `src/smd/run_smd_pca_spe.py`
**소요**: 2-3시간
**핵심**: DB-Forensic-Hybrid에서 AUC=0.926을 달성한 핵심 방법론의 SMD 적용

```
알고리즘:
1. 각 서버별:
   a. Train 데이터(38-dim)에 StandardScaler fit
   b. PCA(k) fit on scaled train data (k = [2,3,5,8,10,15,20,30])
   c. Test 데이터를 transform → reconstruct → SPE 계산
   d. SPE = anomaly score
   e. ROC-AUC, F1 (point-adjust), precision, recall 계산

2. Point-adjust F1 계산 (SMD 표준 프로토콜):
   - 연속 anomaly segment에서 1개라도 탐지하면 전체 segment 탐지로 간주
   - 이것이 SMD/MSL/SMAP 논문들의 표준 평가 방식

3. 서버별 + 전체 평균 보고
```

**파라미터 sweep**:
| 파라미터 | 값 | 근거 |
|---|---|---|
| PCA k | [2, 3, 5, 8, 10, 15, 20, 30] | DB-Forensic에서 k=30 최적 |
| Window (선택) | [1, 10, 50, 100] | point-level vs window-level |
| Scoring | SPE, T², Combined | 3가지 scoring 비교 |

**출력**:
- `results/smd/pca_spe/per_server_results.json`: 서버별 AUC, F1
- `results/smd/pca_spe/k_sweep.json`: k별 평균 성능
- `results/smd/pca_spe/roc_curves.png`: 대표 서버 3-4개 ROC 곡선
- `results/smd/pca_spe/summary.json`: 전체 평균 ± std

**성공 기준**:
- 평균 AUC > 0.80 (합리적 성능)
- 일부 서버에서 SOTA 경쟁 가능 (F1 > 0.85)
- k 민감도가 DB-Forensic과 유사한 패턴 (robust)

---

### Step 2: 시계열 신호 도메인 분석 (DWT/FFT/SampEn)

**파일**: `src/smd/run_smd_signal_domain.py`
**소요**: 2-3시간
**핵심**: DBSignal의 V2 실험(변환 도메인 비교)을 SMD에서 재현

```
알고리즘:
1. 각 서버 train 데이터에서 38차원 각각에 대해:
   a. DWT (db4, level=4) → 에너지 프로파일 추출
   b. FFT → 파워 스펙트럼 분석
   c. SampEn → 규칙성 측정

2. 슬라이딩 윈도우(size=100, step=10)로 특성 추출:
   - DWT 에너지 per level × 38 dims = 190-dim
   - SampEn per dim = 38-dim
   - FFT 밴드 에너지 per dim = 760-dim (20 bands × 38)

3. PCA+SPE on extracted features
4. 비교: raw PCA vs DWT-PCA vs SampEn-PCA vs FFT-PCA
```

**출력**:
- `results/smd/signal_domain/transform_comparison.json`: 방법별 AUC/F1
- `results/smd/signal_domain/spectral_analysis.png`: 정상 vs 이상 스펙트럼

**성공 기준**:
- DWT/SampEn이 raw PCA 대비 개선 여부 확인
- DB-Forensic의 V2 발견(SampEn > DWT > FFT)이 재현되는지

---

### Step 3: Transfer Entropy 인과 분석

**파일**: `src/smd/run_smd_transfer_entropy.py`
**소요**: 1-2시간
**핵심**: V9 실험의 SMD 적용 — 메트릭 간 인과 관계가 이상 시 파괴되는지

```
알고리즘:
1. 38차원 메트릭 중 상위 10개 (분산 기준) 선택 (TE 계산 비용 절감)
2. Train에서 baseline TE matrix 계산 (10×10)
3. Test에서 rolling window (size=200, step=50) TE matrix
4. TE divergence = |TE_window - TE_baseline|의 Frobenius norm
5. TE divergence를 anomaly score로 사용
```

**출력**:
- `results/smd/transfer_entropy/te_report.json`
- `results/smd/transfer_entropy/te_timeline.png`: TE 변화 + 이상 구간 음영

**성공 기준**:
- TE가 이상 구간에서 유의미하게 변화 (Mann-Whitney p < 0.05)

---

### Step 4: 다중 채널 앙상블

**파일**: `src/smd/run_smd_ensemble.py`
**소요**: 1-2시간
**핵심**: DB-Forensic에서 0.926→0.970을 달성한 다중 채널 전략의 SMD 적용

```
앙상블 구성:
Channel A: PCA+SPE on raw 38-dim (Step 1 최적 k)
Channel B: PCA+SPE on DWT features (Step 2)
Channel C: TE divergence score (Step 3)

결합:
- Max fusion: max(z_A, z_B, z_C)
- Weighted: alpha*z_A + beta*z_B + gamma*z_C (val에서 최적화)
- CUSUM on combined score
```

**출력**:
- `results/smd/ensemble/ensemble_report.json`
- `results/smd/ensemble/ensemble_vs_single.png`

**성공 기준**:
- 앙상블이 단일 채널보다 개선
- DB-Forensic에서의 앙상블 효과가 SMD에서도 재현

---

### Step 5: 기준선 비교 (IF/OCSVM)

**파일**: `src/smd/run_smd_baselines.py`
**소요**: 1-2시간

```
기준선:
1. Isolation Forest (n_estimators=100, contamination='auto')
2. One-Class SVM (kernel='rbf', nu=0.01)
3. LSTM-AE (hidden=64, latent=16, seq_len=100) — if time permits

각 서버별 학습 + 평가
```

**출력**:
- `results/smd/baselines/baselines_report.json`
- `results/smd/baselines/comparison.png`

---

### Step 6: 통계 검정 + SOTA 비교표

**파일**: `src/smd/run_smd_stats.py`
**소요**: 1시간

```
1. Bootstrap 95% CI (1000 iterations)
2. 28-server 평균 ± std
3. SOTA 논문 보고 수치와 비교표 작성
4. Point-adjust F1 기준 비교 (SMD 표준)
```

**출력**:
- `results/smd/stats/comparison_with_sota.json`
- `results/smd/stats/final_comparison_table.png`
- `paper/04_smd_results.md`: 논문용 결과 보고서

---

## 평가 프로토콜 (SMD 표준)

### Point-Adjust Protocol (PA)
```python
def point_adjust_f1(y_true, y_pred):
    """SMD 표준 평가: 연속 anomaly segment에서 1개라도 탐지하면 전체 탐지."""
    # 1. y_true에서 연속 anomaly segment 추출
    # 2. 각 segment에서 y_pred가 1인 timestep이 1개 이상이면 → 해당 segment 전체를 TP
    # 3. Precision = TP / (TP + FP), Recall = TP_segments / total_segments
    # 4. F1 = 2 * P * R / (P + R)
```

**주의**: 이 프로토콜은 최근 논문(Affiliation metrics, ICLR 2024)에서 비판받고 있음. 논문에서는 PA F1과 raw AUC/F1 모두 보고.

### 보고할 메트릭
| 메트릭 | 설명 | SOTA 비교용 |
|---|---|---|
| AUC-ROC | 비임계값 성능 | DBSignal 주 지표 |
| F1 (PA) | Point-adjust F1 | SMD 표준, SOTA 논문 비교용 |
| F1 (raw) | 비조정 F1 | 공정 비교 |
| Precision (PA) | 정밀도 | 보조 |
| Recall (PA) | 재현율 | 보조 |

---

## 리스크 및 대응

| 리스크 | 확률 | 대응 |
|---|---|---|
| PCA+SPE가 SMD에서 낮은 성능 | 중간 | 시계열 신호 방법(DWT/SampEn) + 앙상블로 보완 |
| TE 계산 너무 느림 (38²×200 windows) | 중간 | 상위 10개 차원만 선택, n_bins=4 |
| Point-adjust F1이 부풀려진 수치 | 높음 | raw F1도 반드시 함께 보고 |
| SOTA보다 현저히 낮음 | 중간 | "비지도 + 경량" 프레이밍 — DL 없이 이 성능 달성이 가치 |
| 일부 서버에서 PCA 실패 | 낮음 | 서버별 k 최적화, 결과에서 제외 사유 명시 |

---

## 일정 요약

| Step | 내용 | 예상 시간 |
|---|---|---|
| 0 | 데이터 다운로드 + 전처리 | 30분 |
| 1 | PCA+SPE 기본 | 2-3시간 |
| 2 | DWT/FFT/SampEn | 2-3시간 |
| 3 | Transfer Entropy | 1-2시간 |
| 4 | 다중 채널 앙상블 | 1-2시간 |
| 5 | IF/OCSVM 기준선 | 1-2시간 |
| 6 | 통계 + SOTA 비교 | 1시간 |

**총 예상: 8-14시간** (CPU, 병렬화 시 단축 가능)

---

## 성공 기준 종합

| 기준 | 임계값 | 의미 |
|---|---|---|
| 평균 AUC > 0.80 | PCA+SPE | 합리적 일반화 |
| PA F1 > 0.80 | 앙상블 | SOTA 근접 |
| DWT/SampEn이 raw PCA 개선 | delta > 0 | 신호 도메인 가치 입증 |
| TE 이상 구간 유의성 | p < 0.05 | 인과 분석 일반화 |
| 앙상블 > 단일 채널 | 개선 | 다중 모달리티 가치 |
| 28-server std < 0.15 | 안정성 | 서버 간 일관성 |
