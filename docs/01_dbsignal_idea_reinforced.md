# DBSignal: 신호 공간 변환 기반 데이터베이스 이상 탐지

## Context

DB 트랜잭션 패턴을 변환 공간(frequency domain 등)으로 옮겨 "DB를 대표하는 signal"을 구축하고, 이 baseline signal과의 차이를 통해 이상탐지를 수행하는 아이디어를 구체화한다. 핵심은 raw log가 아닌 **변환된 공간에서 관찰**함으로써 이상 신호를 더 명확하게 포착하는 것이다.

---

## 1. 아이디어 구체화

### 1.1 핵심 파이프라인

```
[DB Transactions] → [Time Series 변환] → [Transform Domain 변환] → [Baseline Signal 구축]
                                                                         ↓
[현재 구간 Signal] → [Transform Domain 변환] → [Baseline과 비교] → [이상 판정]
```

**단계별 설명:**
1. 트랜잭션 타입별로 시간 구간(bin)당 발생 횟수를 시계열 $v_i[n]$으로 수집
2. 각 시계열에 변환(Wavelet/FFT 등) 적용 → 특성 벡터 추출
3. 전체 트랜잭션 타입의 특성 벡터를 합성 → **DB Composite Signal**
4. 충분한 기간 관측 시 이 signal은 안정적(stationary)
5. 현재 구간의 signal과 baseline signal 간 거리를 측정 → 임계값 초과 시 이상 판정

### 1.2 수학적 기반

#### Wiener-Khinchin 정리
정상 과정(WSS)에서 **Power Spectral Density(PSD) = 자기상관함수의 Fourier 변환**. 트랜잭션의 자기상관을 모델링하면 PSD를 자동으로 얻는다. 이는 DB workload의 스펙트럼 분석에 직접적 이론적 근거를 제공한다.

#### Parseval 정리
변환 전후 총 에너지 보존. 시간 도메인의 트랜잭션 에너지와 주파수 도메인의 에너지가 동일하므로, **에너지 기반 이상 점수 산정**이 도메인 간 일관성을 유지한다.

#### Ergodicity 가정
시간 평균 ≈ 앙상블 평균. 안정적 사용자/애플리케이션 환경에서 합리적 가정이며, 실용적으로 PSD 추정이 가능해지는 전제 조건이다.

---

## 2. 진동수 매핑: 두 가지 해석

### 해석 A: 경험적 시간 주파수 (Empirical) — **권장**

각 트랜잭션 타입 $T_i$의 시계열 $v_i[n]$에 FFT/DWT를 적용하여 **자연적으로 존재하는 주기성을 발견**한다.

- billing 트랜잭션 → 월간/일간 피크가 자연스럽게 드러남
- 타입당 여러 주파수 성분이 포착됨
- **장점**: 실제 데이터에 기반하며 추가 정보 손실이 없음
- DB 분야에서도 audit trail의 주기적 패턴을 FFT로 발견하는 연구가 존재 [R1]

### 해석 B: 합성 주파수 할당 (Synthetic) — **비권장**

각 트랜잭션 타입에 고유 반송파 주파수 $f_i$를 할당하고, 볼륨이 진폭을 조절하는 FDM(Frequency-Division Multiplexing) 방식:

$$s(t) = \sum_i A_i(t) \sin(2\pi f_i t)$$

**문제점**: 복조(demodulation)하면 결국 $A_i(t)$를 직접 추적하는 것과 수학적으로 동치. 변환이 분석적 이득을 주지 않는다.

**결론**: 해석 A가 수학적으로 올바른 접근. **Composite Signature = 전체 트랜잭션 타입의 다차원 PSD 벡터**.

---

## 3. 변환 도메인 선택

frequency-domain에 고정하지 않는다는 방향성에 따라 5가지 도메인을 분석하였다.

### 3.1 Wavelet Transform (DWT) — **1순위 권장**

이산 웨이블릿 변환은 시간과 주파수(스케일)를 **동시에 해석**한다.

**DB 이상 탐지에 특히 적합한 이유:**
- DB 이상은 **특정 시간 규모**에서 발생 (DDoS → 초, 성능 저하 → 분, 배치 실패 → 시간)
- Fourier와 달리 **언제** 이상이 발생했는지 시간 위치까지 파악 가능
- 4-6 해상도 레벨의 DWT로 다중 스케일 분석 수행

**검증된 선행 연구:**
- Barford et al. (2002)의 네트워크 트래픽 이상 탐지가 대표적 [R2]. 트래픽을 Low/Mid/High 주파수 대역으로 분해하여 각 대역별 이상 점수를 산출. **로컬 분산의 급격한 증가**로 이상을 노출하는 것이 효과적임을 입증
- Huang (2006)의 실시간 DWT 기반 네트워크 이상 탐지 [R3]
- DWT + Dual Graph Attention Network을 결합한 다변량 IoT 시계열 이상 탐지 [R4]
- DWT + Maximum Likelihood Estimation 기반 시계열 이상 탐지 [R5]

**사용 가능한 Wavelet 함수:**
- **Haar**: 가장 단순, 계단형 변화 탐지에 적합
- **Daubechies (db4~db8)**: 일반적 시계열에 권장, 주파수 해상도와 시간 해상도의 균형
- **Pseudo-spline**: Barford et al.이 특정 집계 수준에서 이상 유형별 특성을 노출하는 데 효과적임을 입증

### 3.2 Fourier Transform (FFT/DFT)

전통적 주파수 분석. 트랜잭션 시계열 $x[n]$의 DFT:

$$X[k] = \sum_{n=0}^{N-1} x[n] e^{-j2\pi kn/N}$$

Power Spectrum $|X[k]|^2$가 주요 주기성을 드러냄. 주파수 도메인에서의 이상 유형:
- **예상치 못한 새 주파수 에너지**: 자동화 작업이 새로운 주기 생성
- **예상 주파수의 에너지 소멸**: 정기 배치 작업이 중단됨

**PSD 추정 방법 비교:**

| 방법 | 특징 | 적합한 상황 |
|---|---|---|
| **Welch's method** [R6] | 겹치는 세그먼트의 periodogram 평균. bias-variance 트레이드오프 존재 | 데이터 충분, 범용적 |
| **Multitaper (Thomson, 1982)** [R7] | 직교 Slepian 테이퍼로 bias와 variance 동시 감소. Welch보다 나은 bias-variance-resolution 트레이드오프 | 짧은 데이터 레코드 |
| **AR/ARMA (parametric)** | 자기상관에 파라메트릭 모델 적합 | 데이터 제한적, 모델 가정 맞을 때 |

**한계**: 시간 위치 정보 소실 → 이상 "발생 시점" 파악 불가

### 3.3 Information-Theoretic (Entropy 기반)

분포 기반 접근으로 시간 구조 의존도가 낮다.

**Approximate Entropy (ApEn) & Sample Entropy (SampEn):**
- Pincus가 제안한 ApEn은 유한 시계열의 규칙성(regularity)을 정량화 [R8]
- Richman & Moorman이 개선한 SampEn은 이론과의 일치도가 높음 [R9]
- 정상 DB는 높은 규칙성(낮은 entropy) → 공격/장애 시 불규칙성 증가(entropy spike)

**KL Divergence / Jensen-Shannon Divergence:**
- 현재 윈도우의 트랜잭션 타입 분포 vs. baseline 분포 비교
- 유의미한 KL divergence → 이상 플래그

**Transfer Entropy (Schreiber, 2000):**
- 트랜잭션 타입 간 **방향성 있는 정보 흐름** 측정 [R10]
- 비선형 인과관계까지 포착 (Granger 인과성의 일반화)
- **DB 적용**: 정상 시 트랜잭션 A → B 트리거 관계가 존재하는데, 이 관계가 끊어지면 이상 탐지
- 예: 주문 INSERT → 재고 UPDATE가 항상 따라오는데, 재고 UPDATE가 사라지면 이상

### 3.4 Learned Embedding (Autoencoder)

정상 워크로드 패턴을 저차원 latent space로 인코딩 [R11]:
- 정상 데이터로 훈련된 autoencoder는 이상 데이터를 제대로 복원하지 못함
- **Reconstruction error = anomaly score**
- LSTM Autoencoder가 시계열의 장기 의존성 포착에 적합

**장점**: 가장 표현력이 높고 복잡한 비선형 패턴 학습 가능
**단점**: 해석력 저하, 학습 데이터에 이상이 포함되면 정확도 감소, 데이터 요구량 높음

### 3.5 Graph Spectral Domain

DB 스키마의 관계형 구조를 그래프로 표현:
- 노드: 테이블 또는 트랜잭션 타입
- 엣지: 공동 발생, 인과 의존성, FK 관계
- Graph Laplacian 고유벡터를 기저로 Graph Fourier Transform 적용

**핵심 발견 (선행 연구):**
- Laplacian의 최대 고유값과 2번째 고유값 간 관계(spectral gap)가 정상 vs 이상 그래프를 구분하는 강력한 지표 [R12]
- Community 기반 이상 탐지에서 spectral graph filter가 Laplacian을 Fourier 변환의 기저로 활용 [R13]
- **Laplacian Anomaly Detection (LAD)**: 각 시점 스냅샷의 그래프 Laplacian 스펙트럼을 저차원 임베딩으로 사용하여 동적 그래프 이상 탐지 [R14]

**DB 적용 시 novelty**: 테이블 간 쿼리 패턴 그래프의 spectral 변화로 비정상적 JOIN 패턴, 접근 패턴 변화를 탐지. 이 접근은 **DB 모니터링 분야에서 거의 연구되지 않아 진정한 novelty**.

### 3.6 도메인 비교 종합

| 도메인 | 시간 해상도 | 주파수 해상도 | 비정상성 내성 | 해석력 | 구현 복잡도 |
|---|---|---|---|---|---|
| **Wavelet (DWT)** | 높음 | 중간 | 높음 | 높음 | 중간 |
| **FFT/DFT** | 없음 | 높음 | 낮음 | 높음 | 낮음 |
| **Entropy** | 중간 | N/A | 중간 | 높음 | 낮음 |
| **Autoencoder** | 높음 | N/A | 중간 | 낮음 | 높음 |
| **Graph Spectral** | 낮음 | 중간 | 중간 | 중간 | 높음 |

---

## 4. 이상 신호 기준

### 4.1 Baseline 표현

Baseline을 단일 signal이 아닌 **signal의 분포**로 유지한다:
- 각 주파수 bin / wavelet coefficient $k$에 대해:
  - 평균: $\mu_k$
  - 분산: $\sigma_k^2$
  - (선택) 전체 경험적 분포 (비가우시안 대응)

### 4.2 이상 판정 메트릭

#### Tier 1: 단변량 통계
**Z-score per bin**: $(|X_{current}[k]|^2 - \mu_k) / \sigma_k$
- 빠르고 직관적이지만 주파수 간 교차 상관 무시
- 초기 PoC에 적합

#### Tier 2: 다변량 통계
**Mahalanobis Distance & Hotelling T²:**
- 주파수 간 상관 반영, 공분산 행렬 기반
- Hotelling T²는 다변량 관측이 baseline 분포에서 나왔는지 직접 p-value 제공 [R15]
- PCA 기반 T² + SPE(Squared Prediction Error) 조합이 프로세스 모니터링의 표준 [R16]
- 네트워크 침입 탐지에도 PCA-mix 기반 Hotelling T² 적용 사례 존재

#### Tier 3: 스펙트럼 전용 지표
**Itakura-Saito Divergence:**
- $d_{IS}(x|y) = x/y - \log(x/y) - 1$ [R17]
- 비대칭(divergence), **스케일 불변** ($d(\lambda x|\lambda y) = d(x|y)$)
- 과소추정을 과대추정보다 더 크게 벌칙 → 보수적 탐지에 적합
- 음성 탐지에서 스펙트럼 비교 표준으로 확립

**Log Spectral Distance:**
- $\text{LSD} = \sqrt{\frac{1}{K}\sum_k (\log P_1[k] - \log P_2[k])^2}$
- 대칭, 안정적. KL divergence와 함께 비교 가능

#### Tier 4: 변화점 탐지
**CUSUM (Cumulative Sum):**
- E.S. Page가 개발한 순차 분석 기법 [R18]
- 일시적 spike가 아닌 **지속적 변화**(change point) 탐지에 최적
- 누적합의 급격한 방향 전환 = 평균의 갑작스러운 변화
- p-value 기반 확률적 해석 가능 (Probabilistic CUSUM) [R19]
- 스펙트럼 거리 메트릭에 CUSUM 적용 → 스펙트럼 변화의 지속성 판단
- **Online Kernel CUSUM** [R20]: 비선형 변화까지 탐지 가능

### 4.3 이상 유형별 스펙트럼 시그니처

| 이상 유형 | 스펙트럼/변환 도메인 시그니처 | 최적 탐지 도메인 |
|---|---|---|
| SQL Injection / 공격 폭주 | 전 대역 에너지 급증 (불규칙 burst) | Wavelet (고해상도 레벨) |
| 자동화 스캐너 공격 | 공격 반복 주기에 해당하는 새로운 협대역 에너지 | FFT (새 주파수 탐지) |
| Slow Query / 자원 고갈 | 저주파 에너지 증가 (서서히 악화) | Wavelet (저해상도 레벨) |
| 배치 작업 실패 | 예상 주기에서 에너지 소멸 | FFT (기존 주파수 소실) |
| 데이터 유출 | SELECT 볼륨 비대칭 증가, READ/WRITE 비율 변화 | Entropy (분포 변화) |
| 비정상적 JOIN 패턴 | 그래프 spectral gap 변화 | Graph Spectral |
| 트랜잭션 인과 관계 파괴 | Transfer entropy 급감 | Information-Theoretic |

---

## 5. 비정상성(Non-Stationarity) 처리

실제 DB workload는 비정상적 요소를 포함한다. 이를 체계적으로 처리해야 한다.

### 5.1 주기적 패턴 (일간/주간/계절)

**STL 분해 (Seasonal-Trend decomposition using LOESS):**
- 시계열을 Trend + Seasonal + Remainder로 분해 [R21]
- LOESS(국소 가중 산점도 평활)로 계절 성분과 추세 성분 분리
- **Remainder(잔차) 에 스펙트럼 분석 적용** → 계절성에 의한 오탐 방지
- Twitter의 AnomalyDetection 패키지가 유사 접근 사용 (GESD 검정 + STL 변형) [R22]

### 5.2 추세(성장)

- 차분: $\Delta x[n] = x[n] - x[n-1]$로 추세 정상화
- 또는 STL 분해의 trend 성분 제거

### 5.3 체제 변환 (배포, 스키마 변경)

**EWMA (Exponentially Weighted Moving Average):**
- 최근 관측에 기하급수적으로 높은 가중치 부여 [R23]
- smoothing parameter $\lambda$ (보통 0.2)로 적응 속도 조절
- Adaptive EWMA (AEWMA): 현재 오차에 따라 가중치 함수를 동적 조정
- 최소 20-25개 서브그룹의 in-control baseline 관측 필요

---

## 6. 추가 고려사항

### 6.1 고차원성 (다수 트랜잭션 타입)

트랜잭션 타입이 수백 개일 경우:
- **PCA 기반 차원 축소**: Lakhina et al. (2004)이 네트워크 트래픽에서 입증 [R24]
  - 핵심 통찰: 정상 트래픽은 매우 **낮은 고유 차원**에 존재
  - PCA로 정상 부분공간(normal subspace) 분리 → 잔여 부분공간에서 이상 탐지가 용이
  - 높은 집계 수준에서 볼륨 이상이 정상 트래픽에 묻히는 문제를 해결
- 또는 타입당 상위 K개 주파수 성분만 추적 (sparse representation)

### 6.2 Cold Start

- 최소 데이터: Welch 방법 기준 10개 window (시간당 window → 최소 10시간)
- 주간 주기성 탐지: 수 주 필요
- **완화 전략**:
  - Cold start 기간에는 Chebyshev 부등식 기반 단순 통계 경계로 fallback
  - Bayesian spectral estimator + uninformative prior → 데이터 축적에 따라 갱신
  - 유사 시스템에서의 transfer learning

### 6.3 실시간 처리 가능성

- Sliding FFT (overlap-save/overlap-add): 윈도우당 $O(N \log N)$
- M개 트랜잭션 타입, 윈도우 크기 N: 업데이트당 $O(MN\log N)$
- CUSUM 및 스펙트럼 거리 계산: $O(N)$ per step
- **결론**: 일반적 DB 트랜잭션 카디널리티에서 실시간 처리 충분히 가능

### 6.4 임계값 보정

- 라벨 데이터 없는 경우: 정상 조건 스펙트럼 거리의 **경험적 null 분포**에서 백분위 기반 임계값 (예: 99.9th percentile)
- Hotelling T²: p-value를 직접 제공하여 라벨 없이 보정 가능
- SPRT (Sequential Probability Ratio Test): 오탐률과 탐지 지연에 대한 형식적 보장

---

## 7. 권장 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                    DB Transaction Log                    │
├─────────────────────────────────────────────────────────┤
│ Step 1: 트랜잭션 타입별 슬라이딩 윈도우 볼륨 시계열       │
│         v_i[n] 수집 (bin size: 1분/5분/1시간)            │
├─────────────────────────────────────────────────────────┤
│ Step 2: STL 분해 → 계절 성분 제거 → 잔차 r_i[n]          │
├─────────────────────────────────────────────────────────┤
│ Step 3: DWT 적용 (Daubechies db4, 4-6 해상도 레벨)       │
│         → 웨이블릿 계수 벡터 W_i                         │
├─────────────────────────────────────────────────────────┤
│ Step 4: 전체 W_i 연결 → PCA 차원 축소                    │
│         → composite feature vector                       │
├─────────────────────────────────────────────────────────┤
│ Step 5: EWMA 기반 baseline 분포 유지 (평균, 공분산)       │
├─────────────────────────────────────────────────────────┤
│ Step 6: Mahalanobis 거리 / Hotelling T² 계산             │
├─────────────────────────────────────────────────────────┤
│ Step 7: CUSUM으로 누적 이탈 추적                         │
│         → 임계값 초과 시 이상 경보                        │
└─────────────────────────────────────────────────────────┘
```

---

## 8. 기존 연구와의 차별점 (Novelty)

### 8.1 기존 DB 이상 탐지 접근법

| 접근법 | 대표 연구 | 한계 |
|---|---|---|
| **Log 기반 시퀀스 모델** | DeepLog (Du et al., 2017) [R25] — LSTM으로 로그 시퀀스 패턴 학습, 예측 기반 이상 탐지 | 변환 공간 미사용, raw 시퀀스 의존 |
| **통계적 쿼리 비율 모니터링** | ARDA 등 | 스펙트럼 분해 없음, 주파수 패턴 미포착 |
| **HMM/클러스터링** | DB-Spec 등 | raw feature vector 기반, 변환 도메인 미활용 |
| **Workload 주기 패턴 마이닝** | Fan et al. (2015) [R1] | 패턴 발견에 초점, 실시간 이상 탐지 메커니즘 부재 |

### 8.2 본 접근법의 신규성

1. **DB workload를 다채널 composite signal로 명시적 프레이밍**: DB 모니터링 분야에서 거의 연구되지 않음. 네트워크 트래픽에서 검증된 방법론의 DB 도메인 전이.
2. **다중 변환 도메인 앙상블 가능성**: Wavelet + Entropy + Graph Spectral을 결합하면 다양한 이상 유형에 대한 포괄적 탐지 가능.
3. **Graph Spectral Domain 확장**: 테이블 관계 그래프의 Laplacian 스펙트럼 변화로 이상 탐지하는 접근은 **진정한 novelty**.
4. **Transfer Entropy 기반 인과 관계 모니터링**: 트랜잭션 간 정보 흐름의 변화로 비즈니스 로직 위반을 탐지하는 것은 기존 DB 모니터링에 없는 접근.

### 8.3 가장 유사한 선행 연구 (네트워크 도메인)

- **Barford et al. (2002)** [R2]: DWT로 네트워크 트래픽 이상 탐지 — 본 연구의 가장 직접적 영감
- **Lakhina et al. (2004)** [R24]: PCA로 네트워크 전체 트래픽 이상 진단 — PCA 기반 차원 축소의 근거
- **Matrix Profile (Yeh et al., 2016)** [R26]: 서브시퀀스 유사도 기반 이상 탐지 — 스펙트럼 분석 대안으로 비교 대상

---

## 9. 대안적 접근: Matrix Profile

스펙트럼 분석의 대안으로 **Matrix Profile** [R26]도 고려할 가치가 있다:
- 모든 서브시퀀스 쌍의 z-정규화 유클리드 거리를 계산
- 가장 가까운 이웃이 "멀리" 있는 서브시퀀스 = 이상(discord)
- **STUMPY** 라이브러리로 $O(n^2)$ 효율적 계산 가능 [R27]
- 명시적 스펙트럼 변환 없이도 시계열 이상 탐지의 SOTA
- **비교 실험에서 baseline으로 사용 권장**

---

## 10. 구현 로드맵

### Phase 1: PoC 데이터 준비
- 실제 또는 합성 DB 트랜잭션 로그 확보
- DB workload 주기 패턴 마이닝 기법 참고 [R1]

### Phase 2: 단일 트랜잭션 타입 파일럿
- 한 타입의 시계열에 FFT/DWT 적용
- 스펙트럼 시각화 및 주기성 확인
- scipy.signal.welch, PyWavelets 활용

### Phase 3: Composite Signal 구축
- 다수 타입 결합, PCA 적용 (sklearn)
- Lakhina et al.의 부분공간 분리 방법론 적용

### Phase 4: 이상 주입 실험
- 알려진 이상 패턴 주입 (burst, periodic, gradual)
- 탐지율(TPR)과 오탐률(FPR) 측정
- 이상 유형별 스펙트럼 시그니처 검증

### Phase 5: 온라인 탐지 파이프라인
- Sliding window + CUSUM 구현
- EWMA 기반 baseline 적응 메커니즘

### Phase 6: 비교 실험
- Wavelet vs FFT vs Entropy vs Matrix Profile
- 이상 유형별 최적 변환 도메인 식별

---

## 11. 검증 방법

- 합성 데이터에 알려진 이상 패턴 주입 → TPR/FPR 측정
- 네트워크 트래픽 이상탐지 벤치마크 데이터셋 활용 비교 (유사 도메인)
- 변환 방법 간 A/B 비교 (Wavelet vs FFT vs Entropy vs Matrix Profile)
- Itakura-Saito vs Log Spectral Distance vs Mahalanobis 등 메트릭 비교
- Cold start 기간의 fallback 전략 효과 검증

---

## References

**[R1]** "Predicting database workloads through mining periodic patterns in database audit trails"
- Vietnam Journal of Computer Science, Springer, 2015
- https://link.springer.com/article/10.1007/s40595-015-0042-0

**[R2]** Barford, Kline, Plonka, Ron — "A Signal Analysis of Network Traffic Anomalies"
- ACM SIGCOMM Internet Measurement Workshop, Marseille, France, 2002
- https://dl.acm.org/citation.cfm?id=637210
- DWT로 네트워크 트래픽을 Low/Mid/High 주파수 대역으로 분해. Pseudo-spline 필터가 이상 유형별 특성을 노출하는 데 효과적임을 입증.

**[R3]** Huang — "Wavelet-based Real Time Detection of Network Traffic Anomalies"
- WENS 2006
- https://cse.sc.edu/~huangct/wens06.pdf

**[R4]** "Anomaly detection for multivariate time series in IoT using discrete wavelet decomposition and dual graph attention networks"
- Computers & Security, ScienceDirect, 2024
- https://www.sciencedirect.com/science/article/abs/pii/S0167404824003808

**[R5]** "Time Series Anomaly Detection with Discrete Wavelet Transforms and Maximum Likelihood Estimation"
- ResearchGate, 2019
- https://www.researchgate.net/publication/330400907

**[R6]** Welch's Method — Power Spectral Density Estimation
- SciPy 구현: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html
- Stanford CCRMA 해설: https://ccrma.stanford.edu/~jos/sasp/Welch_s_Method.html
- Wikipedia: https://en.wikipedia.org/wiki/Welch's_method
- 겹치는 세그먼트의 modified periodogram 평균으로 PSD 추정. 분산 감소 but bias 증가의 트레이드오프.

**[R7]** Thomson — Multitaper Spectral Estimation
- Wikipedia: https://en.wikipedia.org/wiki/Multitaper
- LLNL 기술 보고서: https://www.osti.gov/servlets/purl/1560107
- 직교 Slepian 함수(DPSS) 기반. Welch 대비 더 나은 bias-variance-resolution 트레이드오프.

**[R8]** Pincus — Approximate Entropy (ApEn)
- 유한 시계열의 규칙성 정량화. Kolmogorov-Sinai entropy와 기반 유사.
- Tutorial: https://pmc.ncbi.nlm.nih.gov/articles/PMC7515030/

**[R9]** Richman & Moorman — "Physiological time-series analysis using approximate entropy and sample entropy"
- American Journal of Physiology, 2000
- https://journals.physiology.org/doi/full/10.1152/ajpheart.2000.278.6.H2039
- SampEn이 ApEn보다 이론과의 일치도가 높고, 자기 매칭(self-matching) 편향 제거.

**[R10]** Schreiber — "Measuring Information Transfer" (Transfer Entropy)
- Physical Review Letters, 2000
- https://www.researchgate.net/publication/12332442_Measuring_Information_Transfer
- 비대칭 정보 흐름 측정. Granger 인과성의 비선형 일반화.

**[R11]** Autoencoder 기반 시계열 이상 탐지
- Keras 공식 튜토리얼: https://keras.io/examples/timeseries/timeseries_anomaly_detection/
- 포괄적 서베이: https://www.sciencedirect.com/science/article/pii/S2666827024000483
- Reconstruction error 기반 이상 점수. Latent space의 저차원 표현이 정상 패턴을 압축.

**[R12]** "SpectralGap: Graph-Level Out-of-Distribution Detection via Laplacian Eigenvalue Gaps"
- IJCAI 2025
- https://arxiv.org/html/2505.15177v2
- Laplacian 고유값 gap이 정상 vs 이상 그래프 구분에 효과적.

**[R13]** "Community-based anomaly detection using spectral graph filtering"
- Applied Soft Computing, ScienceDirect, 2022
- https://arxiv.org/abs/2201.09936

**[R14]** "Anomaly Detection in Dynamic Graphs: A Comprehensive Survey"
- arXiv, 2024
- https://arxiv.org/html/2406.00134v1
- LAD(Laplacian Anomaly Detection) 등 그래프 스펙트럼 기반 동적 이상 탐지 방법론 정리.

**[R15]** Hotelling T² — Multivariate Statistical Process Control
- GitHub (Python 구현): https://github.com/dionresearch/hotelling
- SPC for Excel 해설: https://www.spcforexcel.com/knowledge/variable-control-charts/hotelling-t2-control-chart/
- PCA 기반 T² + SPE: https://towardsdatascience.com/multivariate-process-control-by-principal-component-analysis-using-t²-and-q-errors-c94908d14b04/

**[R16]** PCA-mix 기반 Hotelling T² for Intrusion Detection
- IET Information Security, 2022
- https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ise2.12051

**[R17]** Itakura-Saito Divergence
- Wikipedia: https://en.wikipedia.org/wiki/Itakura%E2%80%93Saito_distance
- R 구현 (seewave): https://rdrr.io/cran/seewave/man/itakura.dist.html
- 스케일 불변 ($d(\lambda x|\lambda y) = d(x|y)$), 비대칭. 스펙트럼 비교의 표준 지표.

**[R18]** CUSUM (Cumulative Sum Control Chart)
- Wikipedia: https://en.wikipedia.org/wiki/CUSUM
- E.S. Page가 개발. 순차 분석 기법으로 지속적 변화 탐지에 최적.

**[R19]** Probabilistic CUSUM for Change Point Detection
- Towards Data Science: https://towardsdatascience.com/probabilistic-cusum-for-change-point-detection-121f793ab3a1/
- 누적합의 확률적 해석. p-value 기반 변화점 판정.

**[R20]** "Online Kernel CUSUM for Change-Point Detection"
- arXiv:2211.15070, 2022
- https://arxiv.org/abs/2211.15070
- 커널 통계량 기반 비선형 변화점 탐지.

**[R21]** STL Decomposition
- GeeksforGeeks 해설: https://www.geeksforgeeks.org/data-analysis/seasonal-decomposition-of-time-series-by-loess-stl/
- R anomalize 패키지: https://business-science.github.io/anomalize/articles/anomalize_methods.html

**[R22]** Twitter AnomalyDetection
- STL 변형 + GESD(Generalized Extreme Studentized Deviate) 검정 기반.
- anomalize 패키지 비교: https://cran.r-project.org/web/packages/anomalize/vignettes/anomalize_methods.html

**[R23]** EWMA Control Chart
- NIST 핸드북: https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm
- Wikipedia: https://en.wikipedia.org/wiki/EWMA_chart
- Adaptive EWMA: https://www.tandfonline.com/doi/abs/10.1198/004017003000000023

**[R24]** Lakhina, Crovella, Diot — "Diagnosing Network-Wide Traffic Anomalies"
- ACM SIGCOMM, Portland, Oregon, 2004, pp. 219-230
- https://www.cs.bu.edu/faculty/crovella/paper-archive/sigc04-network-wide-anomalies.pdf
- PCA로 정상 트래픽 부분공간 분리. 높은 집계에서 묻히는 볼륨 이상을 잔여 부분공간에서 탐지.

**[R25]** Du et al. — "DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning"
- ACM CCS, 2017
- https://dl.acm.org/doi/10.1145/3133956.3134015
- LSTM 기반 로그 시퀀스 이상 탐지. 예측 기반 방식의 선구적 연구.

**[R26]** Yeh et al. — "Matrix Profile I: All Pairs Similarity Joins for Time Series"
- ICDM, 2016
- UCR Matrix Profile Page: https://www.cs.ucr.edu/~eamonn/MatrixProfile.html
- Matrix Profile XXIV (KDD 2022): https://dl.acm.org/doi/abs/10.1145/3534678.3358074
- 서브시퀀스 유사도 기반 이상 탐지의 SOTA.

**[R27]** STUMPY — Matrix Profile Python Library
- GitHub: https://github.com/stumpy-dev/stumpy
- 문서: https://stumpy.readthedocs.io/en/latest/Tutorial_The_Matrix_Profile.html

**추가 서베이 논문:**
- "Time Series Analysis in Frequency Domain: A Survey" (arXiv, 2025): https://arxiv.org/html/2504.07099v4
- "Deep Learning for Time Series Anomaly Detection: A Survey" (ACM Computing Surveys): https://dl.acm.org/doi/full/10.1145/3691338
- "Time Series Anomaly Detection in the Frequency Domain with Statistical Reliability" (arXiv, 2025): https://arxiv.org/html/2502.03062v1
- "Deep learning for anomaly detection in log data: A survey" (ScienceDirect, 2023): https://www.sciencedirect.com/science/article/pii/S2666827023000233
- "SpecAE: Spectral AutoEncoder for Anomaly Detection" (CIKM, 2019): https://dl.acm.org/doi/10.1145/3357384.3358074
- "Real-Time Workload Pattern Analysis for Large-Scale Cloud Databases" (VLDB): https://dl.acm.org/doi/10.14778/3611540.3611557
- "Query-based Workload Forecasting for Self-Driving Database Management Systems" (SIGMOD, 2018): https://www.pdl.cmu.edu/PDL-FTP/Database/sigmod18-ma.pdf
