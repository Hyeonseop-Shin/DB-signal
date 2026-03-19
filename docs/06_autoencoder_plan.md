# DBSignal Autoencoder Architecture Plan (v2 — Critic Revised)

## Changelog
- v2: Critic CRITICAL 3건 수정 (T1110 프레이밍, bottleneck 차원, PyTorch 확인)
- v2: MAJOR 4건 수정 (시계열 전처리, 학습시간 보정, 학습 데이터 통일, TAE 선택적)

---

## 1. 현황 및 목표

### 현재 성능 (PCA+SPE 기준선)
- Per-event PCA+SPE (k=30): Test AUC=0.926, F1=0.917 (Max F1 threshold=0.0015)
- 시계열 DWT+SampEn+CUSUM: AUC=0.849
- T1110 탐지: **Max F1 threshold에서 92.3%**, FPR<=1% threshold에서 0.0%

### T1110 탐지 상세 (운영점별)
| Operating Point | Threshold | Overall TPR | T1110 TPR | FPR |
|---|---|---|---|---|
| Max F1 (F1=0.917) | 0.0015 | 90.6% | **92.3%** | 9.6% |
| FPR<=5% | 0.0059 | 33.3% | ~5% | 5.0% |
| FPR<=1% | 0.0259 | 2.3% | **0.0%** | 1.0% |

**핵심 문제**: FPR<=1% 같은 보수적 운영점에서 T1110 탐지가 극히 낮음. Max F1에서는 괜찮지만, FPR 9.6%는 프로덕션에서 과도한 오탐 가능.

### 목표
1. PCA+SPE(선형)를 Autoencoder(비선형)로 대체하여 **동일 FPR에서 더 높은 TPR** 달성
2. 특히 **FPR<=5% 운영점에서 T1110 탐지율 개선** (현재 ~5% → 목표 30%+)
3. 정상 신호의 비선형 구조를 더 정밀하게 학습하여 전반적 AUC 향상

### 환경
- PyTorch 2.10.0+cpu (설치 확인 완료)
- CPU only (GPU 없음) — 학습 시간에 제약
- 학습 데이터: 4.58M 정상 이벤트 (features_v3 46-dim)
- 시계열: labeled/train parquet에서 구성 (60s bins, 6채널)

---

## 2. 제안 아키텍처

### Architecture A: Feedforward Autoencoder (FAE) — PCA 비선형 대체

**목적**: PCA+SPE의 직접 비선형 확장. 동일 데이터, 동일 평가.

```
Input (46) → Linear(46,32) → ReLU → Dropout(0.1)
          → Linear(32,24) → ReLU → Dropout(0.1)
          → Linear(24,16) [Bottleneck]
          → Linear(16,24) → ReLU → Dropout(0.1)
          → Linear(24,32) → ReLU
          → Linear(32,46) [Output]
```

| 파라미터 | 값 | 근거 |
|---|---|---|
| Encoder | 46→32→24→16 | Track B: 95% 분산 26 components, 16은 ~74% 보존 (적절한 information bottleneck) |
| Decoder | 16→24→32→46 | 대칭 구조 |
| Activation | ReLU (hidden), None (output) | 표준 |
| Loss | MSE | Reconstruction error = anomaly score |
| Batch size | 4096 | CPU 최적 |
| Epochs | 50 | Early stopping (val loss, patience=5) |
| Optimizer | Adam, lr=1e-3 | 표준 |
| Input normalization | StandardScaler (fit on train normal) | 필수 — 46-dim 스케일 다름 |
| Training data | **200K normal events** (통일) | 모든 아키텍처 동일 조건 |
| Seed | 42 | 재현성 |

**기대**: PCA 대비 비선형 경계 학습 → 같은 FPR에서 더 높은 TPR 가능
**리스크**: 46-dim tabular data는 이미 선형 분리 가능할 수 있어 비선형 이점이 작을 수 있음

### Architecture B: LSTM Autoencoder (LSTM-AE) — 시계열 패턴

**목적**: 시간적 의존성 학습으로 보수적 운영점에서 T1110 탐지 개선.

```
[시계열 윈도우: (batch, seq_len=32, n_channels=6)]

Encoder:
  LSTM(input=6, hidden=64, layers=1, bidirectional=True) → (batch, 32, 128)
  → Take last hidden → Linear(128, 32) [Bottleneck]

Decoder:
  RepeatVector(32) → (batch, 32, 32)
  LSTM(input=32, hidden=64, layers=1) → (batch, 32, 64)
  → Linear(64, 6) → (batch, 32, 6) [Reconstruction]
```

| 파라미터 | 값 | 근거 |
|---|---|---|
| Input | (batch, 32, 6) | 32 time steps × 6 channels at 60s bins |
| Encoder LSTM | hidden=64, **layers=1**, bidirectional | CPU 속도를 위해 1-layer (2-layer 대비 2배 빠름) |
| Bottleneck | 32-dim | 시계열 압축 |
| Decoder LSTM | hidden=64, layers=1 | 시퀀스 복원 |
| Loss | MSE per timestep | 시간별 복원 오차 합산 |
| Batch size | 256 | 시퀀스 데이터 |
| Epochs | 50 | Early stopping (patience=5) |
| Optimizer | Adam, lr=1e-3, ReduceOnPlateau | |
| Gradient clipping | max_norm=1.0 | LSTM 안정성 |
| Training data | **200K normal windows** (from labeled/train normal period) | |
| Channels | QUERY, CONNECT, AUTH_FAILURE, CONNECT_FAILED, SERVER_WARNING, QUIT | labeled/train에 모두 존재 |

**주의**: normal_only 데이터에는 AUTH_FAILURE가 없음. labeled/train의 정상 구간 (is_attack=False) 사용.

### Architecture C: Transformer Autoencoder (TAE) — 선택적 (시간 허용 시)

**목적**: Attention으로 장거리 의존성 학습. LSTM-AE와 비교.

```
Encoder:
  Linear(6, 64) + PositionalEncoding(64)
  TransformerEncoderLayer(d_model=64, nhead=4, dim_ff=128) × 2
  → Mean pooling → Linear(64, 16) [Bottleneck]

Decoder:
  Linear(16, 64) → Repeat(32)
  TransformerDecoderLayer(d_model=64, nhead=4, dim_ff=128) × 2
  → Linear(64, 6) [Reconstruction]
```

| 파라미터 | 값 |
|---|---|
| d_model | 64 |
| nhead | 4 |
| num_layers | 2 |
| Bottleneck | 16 |
| 나머지 | LSTM-AE와 동일 |

**선택적**: LSTM-AE 결과에 따라 진행 여부 결정. CPU에서 Transformer 학습은 느릴 수 있음.

### Architecture D: Dual-Path (FAE + LSTM-AE 결합)

```
[이벤트] ─── FAE ──────── SPE_event ──┐
                                       ├── max(z_a, z_b) → CUSUM → alert
[시계열] ─── LSTM-AE ──── SPE_seq ────┘
```

**Score 결합**:
```python
z_a = (spe_event - mu_a) / std_a  # FAE Z-score
z_b = (spe_seq - mu_b) / std_b    # LSTM-AE Z-score
combined = max(z_a, z_b)           # OR 방식 (어느 채널이든 이상이면 탐지)
# alpha 가중 평균도 테스트: alpha * z_a + (1-alpha) * z_b
# alpha는 val에서 grid search [0.3, 0.4, 0.5, 0.6, 0.7]
```

---

## 3. 데이터 준비 (Step 0)

### Per-event (FAE용)
```python
# features_v3에서 직접 로드
train_feats = np.load('data/features_v3/train_features.npy', mmap_mode='r')
train_anom = np.load('data/features_v3/train_anomaly_labels.npy')
# 200K normal 샘플링 (seed=42)
normal_idx = np.where(train_anom == 0)[0]
rng = np.random.RandomState(42)
sample_idx = rng.choice(normal_idx, 200000, replace=False)
# StandardScaler fit on sample
```

### 시계열 (LSTM-AE용) — 신규 구축 필요
```python
# labeled/train parquet → 60s bins × 6 channels
# 정상 구간 식별 (is_attack == False)
# 슬라이딩 윈도우 (32 bins, step 8)
# train: 정상 윈도우만
# val/test: 전체 (공격 포함)
# .npy로 저장하여 재사용
```

예상 시간: ~15분 (데이터 로드 + 비닝 + 윈도우링)

---

## 4. 학습 프로토콜

### 공통 사항
- **정상 데이터만으로 학습** (unsupervised anomaly detection)
- StandardScaler: fit on train normal only
- Early stopping: patience=5 on val reconstruction loss
- Random seed: 42 (PyTorch, NumPy 모두)
- **학습 전 micro-benchmark**: 1 epoch on 10K samples → 전체 시간 추정

### Anomaly Score
```
score = MSE(input, reconstruction)  # per-sample
threshold = val에서 최적화 (Max F1 또는 target FPR)
```

### 학습 데이터 크기 (모든 아키텍처 통일)
| 용도 | 크기 | 소스 |
|---|---|---|
| Training | 200K normal | features_v3 train (FAE) / labeled parquet normal (LSTM) |
| Validation | 50K (25K normal + 25K attack) | features_v3 val / labeled val |
| Test | 전체 1.92M | features_v3 test |

---

## 5. 평가 계획

### 메트릭 (PCA+SPE와 동일)
- AUC-ROC, PR-AUC
- F1 at optimal threshold
- TPR at FPR=[0.1%, 1%, 5%]
- **T1110 탐지율 at FPR<=5%** (핵심 개선 지표)
- Per-attack-type detection rate

### 비교 테이블
| 모델 | 유형 | AUC (현재) | AUC (기대) |
|---|---|---|---|
| PCA+SPE (k=30) | 선형 | 0.926 | - |
| FAE (16-dim bottleneck) | 비선형 | - | 0.93+ |
| LSTM-AE (시계열) | 시간적 비선형 | - | 0.85-0.90 |
| DPAE (FAE+LSTM) | 결합 | - | 0.94+ |

### 공정 비교 조건
- 동일 train/val/test 분할
- 동일 학습 데이터 크기 (200K)
- 동일 threshold 최적화 방법 (val Max F1)
- LOSO 8-fold는 최종 DPAE에만 적용 (시간 절약)

---

## 6. 구현 순서

| Step | 내용 | 예상 시간 | 판단 기준 |
|---|---|---|---|
| **0** | 데이터 준비 (시계열 윈도우 구축) | 15분 | |
| **1** | FAE 구현 + 학습 + 평가 | 30분 | AUC > 0.926이면 성공 |
| **2** | LSTM-AE 구현 + 학습 + 평가 | 1-2시간 | T1110@FPR5% > 10%이면 성공 |
| **2.5** | (micro-bench 후 판단) TAE는 시간 여유 시에만 | 1-2시간 | LSTM-AE 대비 개선 시만 진행 |
| **3** | DPAE 결합 + alpha 최적화 | 30분 | 종합 AUC > 0.94이면 성공 |
| **4** | LOSO 8-fold (DPAE만) | 1-2시간 | std < 0.05이면 안정적 |
| **5** | 결과 문서화 | 30분 | |

**총 예상: 4-7시간** (CPU, early stopping에 따라 변동)

**중단 기준**: FAE가 PCA와 동등하고 LSTM-AE가 T1110을 개선하지 못하면 Step 2.5 이후 중단.

---

## 7. 리스크 및 대응

| 리스크 | 확률 | 영향 | 대응 |
|---|---|---|---|
| FAE가 PCA와 동등/열등 | 중간 | 낮음 | 46-dim tabular 데이터는 이미 선형 분리 가능할 수 있음. 이 경우 PCA 유지. |
| LSTM-AE CPU 학습 너무 느림 | 중간 | 높음 | layers=1으로 축소, 데이터 100K로 감소, micro-bench 선행 |
| T1110 여전히 미탐지 | 낮음 | 중간 | AUTH_FAILURE 채널 단독 LSTM-AE로 시도 |
| 과적합 (train loss ↓ val loss ↑) | 중간 | 중간 | Early stopping + Dropout + 데이터 증강 (jitter) |
| 메모리 부족 | 낮음 | 높음 | 배치 크기 축소, 데이터 샘플링 |

---

## 8. 성공 기준

| 기준 | 임계값 | 측정 방법 |
|---|---|---|
| FAE AUC >= PCA AUC | >= 0.926 (test) | roc_auc_score |
| FAE가 **동일 FPR에서** PCA보다 높은 TPR | TPR@FPR=5% 개선 | roc_curve 비교 |
| LSTM-AE T1110 탐지율 (FPR<=5%) | > 10% | per-attack detection rate |
| DPAE 종합 AUC | > 0.94 (test) | 결합 후 roc_auc_score |
| DPAE LOSO std | < 0.05 | 8-fold std |

---

## References

### 핵심 논문
- Malhotra et al. (2016): "LSTM-based Encoder-Decoder for Multi-Sensor Anomaly Detection"
- Audibert et al. (2020): "USAD" (KDD 2020) — Two-phase adversarial AE
- Xu et al. (2022): "Anomaly Transformer" (ICLR 2022)
- Tuli et al. (2022): "TranAD" (VLDB 2022)
- Zhang et al. (2019): "SpecAE" (CIKM 2019)

### 구현
- PyTorch: nn.LSTM, nn.TransformerEncoder, nn.Linear
- torch.optim.Adam, torch.optim.lr_scheduler.ReduceLROnPlateau
- sklearn.preprocessing.StandardScaler (입력 정규화)
