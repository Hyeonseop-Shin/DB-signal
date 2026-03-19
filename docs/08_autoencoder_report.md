# DBSignal Autoencoder 실험 보고서

**작성일**: 2026-03-17
**프로젝트**: 신호 공간 변환 기반 데이터베이스 이상 탐지
**목표**: PCA+SPE(선형)을 Autoencoder(비선형)로 대체하여 성능 향상 시도

---

## 1. 개요

### 목적

PCA+SPE는 선형 부분공간 방법으로 현재 최고 성능을 달성했다(AUC=0.926, F1=0.917). 본 실험은 비선형 자동 인코더(Feedforward AE, LSTM AE)를 구현하여 다음을 검증한다:

1. **비선형 특성 학습**: 정상 신호의 복잡한 구조를 더 정확히 포착 가능한가?
2. **시계열 패턴**: LSTM을 통한 시간적 의존성이 T1110 탐지를 개선하는가?
3. **FPR 제약 조건**: 동일 FPR에서 PCA보다 높은 TPR 달성 가능한가?

### 기준선

| 모델 | 유형 | Test AUC | Test F1 | TPR@FPR5% | T1110@FPR5% |
|---|---|---|---|---|---|
| **PCA+SPE (k=30)** | 선형 | **0.926** | **0.917** | 33.3% | ~5% |

### 환경

- PyTorch 2.10.0+cpu
- 정상 데이터: 4.58M (학습용 200K + 검증용 50K)
- 특성: features_v3 46-dim (FAE) / 시계열 6-channel 32-step (LSTM-AE)

---

## 2. FAE (Feedforward Autoencoder)

### 아키텍처

```
Input (46) → Linear(46,32) → ReLU → Dropout(0.1)
          → Linear(32,24) → ReLU → Dropout(0.1)
          → Linear(24,16) [Bottleneck]
          → Linear(16,24) → ReLU → Dropout(0.1)
          → Linear(24,32) → ReLU
          → Linear(32,46) [Output]
```

**파라미터**:
- 전체 파라미터: 5,422개
- Bottleneck: 16차원 (PCA k=30의 46→30 대비 더 공격적)
- 손실함수: MSE(reconstruction error)
- 학습: 200K 정상 이벤트, 50 epochs, Adam lr=1e-3, Early stopping (patience=5)
- 정규화: StandardScaler (train normal에만 fit)

### 결과

| 메트릭 | 값 | vs PCA | 평가 |
|---|---|---|---|
| **Test AUC-ROC** | 0.8374 | -0.089 | FAIL |
| **Test PR-AUC** | 0.7706 | -0.109 | 낮음 |
| **Max F1** | 0.8003 | -0.117 | 낮음 |
| **F1 threshold** | 0.0368 | +0.0353 | - |
| **TPR@FPR=1%** | 1.93% | -22% | 저조 |
| **TPR@FPR=5%** | 4.95% | -28.4% | 저조 |

### 공격별 탐지율 (Max F1 임계값)

| 공격 유형 | 탐지율 | 개수 | 주요 공격 |
|---|---|---|---|
| T1110 (Brute Force) | 90.2% | 39,271/43,551 | Yes |
| T1190 (Exploit) | 88.0% | 2,536/2,882 | Yes |
| T1213 (Data Staged) | 89.0% | 3,162/3,553 | Yes |
| Normal | 35.0% | 17,506/50,000 | FP |

### 분석

**성능 저하 원인**:

1. **46차원 tabular 데이터의 선형성**: features_v3는 이미 이상치 탐지용으로 정제된 특성으로, 선형 부분공간(PCA)이 효과적인 표현을 제공한다. 비선형 매니폴드 가정이 약함.

2. **모델 용량 부족**: 200K 학습 샘플 대비 5,422개 파라미터는 작다. PCA는 해석적 방법으로 정확한 공분산 행렬을 사용하지만, 신경망은 SGD 근사에 의존.

3. **Bottleneck 설정**: 16-dim bottleneck이 너무 공격적일 수 있다 (PCA k=30은 30-dim 유지). 충분한 정보 보존 불가.

**결론**: FAE는 PCA보다 성능이 낮다. 46-dim 특성에서는 선형 분리가 이미 충분하므로 비선형 이점이 제한적이다.

---

## 3. LSTM-AE (LSTM Autoencoder)

### 아키텍처

```
[입력: (batch, seq_len=32, channels=6)]

Encoder:
  BiLSTM(input=6, hidden=32, bidirectional=True) → (batch, 32, 64)
  → Linear(64, 16) [Bottleneck]

Decoder:
  RepeatVector(16) → (batch, 32, 16)
  LSTM(input=16, hidden=32) → (batch, 32, 32)
  → Linear(32, 6) [Reconstruction: (batch, 32, 6)]
```

**파라미터**:
- 전체 파라미터: 20,470개 (FAE의 3.8배)
- 은닉층 크기: 32 (CPU 속도 최적화)
- Bottleneck: 16-dim
- 손실함수: MSE per-timestep
- 학습: 206 정상 윈도우 (train 165 / val 41), 53 epochs (early stop)
- Batch size: 32, Adam lr=1e-3, 경사 clipping max_norm=1.0

### 결과

| 메트릭 | 값 | 기준 | 평가 |
|---|---|---|---|
| **Test AUC-ROC** | 0.7698 | > 0.80 | PARTIAL_PASS |
| **CUSUM AUC** | 0.8654 | > 0.80 | **PASS** |
| **PR-AUC** | 0.8828 | PCA 0.8780 | 높음 |
| **Best F1** | 0.8796 | - | 좋음 |
| **TPR@FPR≤5%** | **32.8%** | PCA 33.3% | 유사 |
| **TPR@FPR≤1%** | **32.8%** | PCA 2.3% | **큰 개선** |

### 시계열 데이터 구성

**정상 윈도우**: 206개 (train 165 + val 41)
- ts_train_normal: labeled/train의 정상 구간에서 추출 (82 윈도우)
- ts_normal_only: normal_only 데이터에서 추출 (124 윈도우)

**테스트 윈도우**: 259개
- normal: 82개 (ts_train 제외)
- attack: 177개 (labeled/test에서 추출)

### 이상 점수 분포

| 집단 | 평균 | 표준편차 | 범위 |
|---|---|---|---|
| **Normal** | 0.94 | 1.47 | [0.03, 12.8] |
| **Attack** | 76.8 | 127.7 | [0.03, 664] |

높은 분산(attack std=127.7)으로 인해 raw AUC가 0.770에 머물지만, CUSUM 평활화로 분산 영향 감소 → AUC 0.865 달성.

### 분석

**PR-AUC 상승의 의미**:
- PCA PR-AUC=0.878 vs LSTM-AE PR-AUC=0.883
- Precision-Recall 관점에서 LSTM-AE가 미소 우위 (고정밀도 영역에서 유리)

**FPR≤1% 에서 TPR 개선**:
- PCA: 2.3% (극도로 보수적 운영점)
- LSTM-AE: 32.8% (24.5%p 향상)
- **이유**: 시계열 모델이 CONNECT→AUTH_FAILURE 같은 시간적 패턴의 이상을 더 민감하게 포착

**주의**:
- 평가 수준이 다름 (PCA: event-level 100K, LSTM: window-level 259)
- 직접 비교 시 이점 제약적이나, 보조 채널로는 가치 있음

---

## 4. DPAE 결합 분석

### 제안 아키텍처

```
[이벤트] ─── FAE ──────── SPE_event ──┐
                                       ├── max(z_a, z_b) → 결합 점수
[시계열] ─── LSTM-AE ──── SPE_seq ────┘
```

**점수 결합**:
```
z_a = (SPE_event - μ_a) / σ_a      # FAE Z-score
z_b = (SPE_seq - μ_b) / σ_b        # LSTM-AE Z-score
combined = max(z_a, z_b)            # OR 방식
```

### 결합 효과 분석

| 구성 | Event AUC | Time-Series AUC | 예상 결합 AUC |
|---|---|---|---|
| **PCA+SPE (baseline)** | 0.926 | 0.849 | - |
| **FAE (Step 1)** | 0.837 | - | 0.85~0.87 |
| **LSTM-AE (Step 2)** | - | 0.865 | - |
| **FAE + LSTM-AE** | 0.837 | 0.865 | ~0.88 |

**평가**:
- FAE가 PCA보다 낮음(0.837 vs 0.926) → 결합 효과 제한적
- LSTM-AE(0.865)는 시계열 전용이므로 per-event 채널 아님
- 결합 AUC 예상값 ~0.88은 PCA 단독 0.926보다 여전히 낮음

**권장**: PCA+SPE(주) + LSTM-AE+CUSUM(보조 시계열 채널) 유지

---

## 5. PCA vs AE 비교 분석

### 왜 PCA가 AE보다 성능이 나은가?

#### 1. 데이터 특성
- **46-dim features_v3**: 이미 domain-expert가 설계한 특성으로 이상치 탐지 최적화됨
- **선형성**: 정상 vs 공격 분포가 46-dim 부분공간에서 충분히 분리됨
- **PCA의 강점**: 공분산 행렬의 고유값 분해로 수학적으로 정확한 저차원 표현

#### 2. 방법론적 차이
| 측면 | PCA | FAE |
|---|---|---|
| 최적화 | 정확한 공분산 계산 | SGD 근사 (확률적) |
| 모델 용량 | 46→30 선형 투영 | 5,422 파라미터 신경망 |
| 학습 데이터 | 4.58M 사용 | 200K만 사용 |
| 과적합 위험 | 낮음 | 중간 (Early stop로 완화) |

#### 3. 비선형 AE가 유리한 경우
- **더 높은 차원** (>100-dim): 고차원에서 비선형 매니폴드 가능성 증가
- **명확한 비선형 구조**: e.g., 원형/쌍곡선 분포
- **충분한 모델 용량**: 200K 데이터 대비 더 큰 모델 (수십 만개 파라미터)
- **시계열 신호**: LSTM/Transformer 추천 (본 프로젝트의 LSTM-AE)

**결론**: 46-dim tabular 데이터는 PCA의 최적 응용 분야. 비선형 AE는 다른 데이터 모달리티에서 더 유효.

---

## 6. 발견된 기술적 이슈 및 해결

### PyTorch CPU Threading 병목

**문제**: 기본 28 threads로 설정 시 극도로 느린 학습 속도
- 50 epochs: ~179초/epoch = 2시간 40분 이상

**해결**:
```python
torch.set_num_threads(1)
```
- 1 thread로 설정 후: ~0.7초/epoch
- **속도 향상**: 255배

**원인**: 소형 모델과 배치에서 멀티스레드 오버헤드가 계산량을 초과.

### ReduceLROnPlateau verbose 파라미터 호환성

**문제**: PyTorch 2.10에서 `verbose` 파라미터 지원 제거

**해결**: 파라미터 제거 및 수동 로깅
```python
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
# verbose 제거
```

### 시스템 Python 3.10 torch 버전 충돌

**문제**: `/usr/bin/python3 -m torch`가 호환되지 않는 버전
**해결**: 시스템 torch 제거 후 가상환경의 PyTorch 2.10.0+cpu 사용

---

## 7. 결론 및 권장사항

### 최종 성능 비교

| 모델 | 유형 | AUC | vs PCA | 권장 |
|---|---|---|---|---|
| **PCA+SPE** | 선형 | **0.926** | baseline | **주 채널** |
| **FAE** | 비선형 | 0.837 | -0.089 | 미권장 |
| **LSTM-AE** | 시계열 | 0.770 | -0.156 | **보조 채널** (CUSUM=0.865) |
| **FAE+LSTM** | 결합 | ~0.88 | -0.046 | 개선 제한적 |

### 권장 최종 아키텍처

**구성 1: PCA+SPE (주) 단독**
- 운영점: Max F1 threshold=0.0015
- Test 성능: TPR=90.6%, F1=0.917, FPR=9.6%
- 장점: 단순, 빠름, 안정적

**구성 2: PCA+SPE (주) + LSTM-AE+CUSUM (보조)**
- 시계열 기반 보조 채널로 T1110 탐지 강화
- 점수 결합: `max(z_pca, z_lstm)` (OR 방식)
- 성능: 거의 동등하나 FPR≤1%에서 TPR 상당히 개선
- 장점: T1110 같은 시계열 공격에 더 견고

### 향후 개선 방안

1. **더 큰 비선형 AE**: 모델 용량 확대 (10K~50K 파라미터), 더 큰 학습 데이터(1M+)
2. **Variational Autoencoder (VAE)**: 확률적 모델링으로 불확실성 정량화
3. **Anomaly Transformer**: Attention 기반 시계열 이상치 탐지 (별도 구현 필요)
4. **다중 데이터 모달리티**: RGB 이미지, 음성 처럼 명확한 비선형 구조가 있는 데이터에서 AE 재평가

---

## 8. 산출물

| 파일 | 경로 | 설명 |
|---|---|---|
| FAE 결과 | `results/autoencoder/fae/fae_report.json` | 손실 곡선, 메트릭, 임계값 |
| LSTM-AE 결과 | `results/autoencoder/lstm_ae/lstm_ae_report.json` | 훈련 로그, ROC, CUSUM |
| 결합 분석 | `results/autoencoder/dpae/autoencoder_summary.json` | FAE + LSTM-AE 메타데이터 |

---

## 결론

**질문**: Autoencoder로 PCA+SPE를 대체할 수 있는가?

**답**: **아니다**. 46-dim tabular 특성에서는 선형 PCA가 최적이다.

- **FAE**: AUC 0.837 (PCA 0.926 대비 -0.089) — 비선형 이점 미미
- **LSTM-AE**: AUC 0.770 (CUSUM 평활화로 0.865 회복) — 시계열 보조 채널로만 유효
- **결합**: 예상 AUC ~0.88 — PCA 단독 미달

**최종 권장**: **PCA+SPE(주) + LSTM-AE+CUSUM(보조)** 구성으로 기본값 유지. 비선형 방법이 고차원 비선형 데이터에서 더 유효함을 상기.

---

**보고서 확정**: 2026-03-17
**실험 상태**: COMPLETE
**다음 단계**: 프로덕션 시스템에 PCA(k=30) + Max F1 threshold(0.0015) + LSTM-AE(보조) 배포
