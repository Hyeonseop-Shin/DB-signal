# DBSignal 논문화 타당성 분석

**분석일**: 2026-03-17
**분석 대상**: DBSignal 프로젝트 전체 (V1-V9 실험, 고도화, 검증, AE 비교, AUC 돌파)
**분석 문서**: docs/01~10, research/, results/breakthrough/, results/validation/

---

## 1. 논문화 적절성 평가

### 1.1 신규성 (Novelty)

#### 1.1.1 "신호 도메인 변환을 DB 이상 탐지에 적용" — 중간 수준 신규성

Barford et al. (2002)이 네트워크 트래픽에 DWT를 적용한 것이 직접적 선행 연구이며, Lakhina et al. (2004)의 PCA 부분공간 분리도 네트워크 도메인에서 확립된 방법론이다. DBSignal은 이들을 **DB 트랜잭션 도메인으로 전이(domain transfer)**한 것으로, 완전한 신규 방법론은 아니지만 적용 도메인의 차별성은 존재한다.

**핵심 판단**: 네트워크 트래픽과 DB 트랜잭션 로그의 구조적 차이(이벤트 타입 다양성, 세션 구조, 쿼리 내용 등)를 고려할 때, 단순 적용이 아닌 도메인 적응(domain adaptation)으로 프레이밍할 수 있다. 다만 방법론 자체의 혁신성은 제한적이다.

**웹 검색 결과**: 2024-2025 문헌에서 "database anomaly detection + wavelet/signal processing"의 직접적 조합은 발견되지 않았다. DWT 기반 이상 탐지는 주로 IoT, 산업 장비, 네트워크 트래픽에 집중되어 있으며, DB 트랜잭션 로그에 대한 스펙트럼 분석 적용은 문헌에서 거의 부재하다. 이 점은 novelty 주장을 지지한다.

#### 1.1.2 "다중 모달리티 앙상블(per-event + session + query content)" — 높은 신규성

AUC 0.926에서 0.970으로의 돌파가 핵심이다. 이 돌파의 본질은 **모달리티 갭 분석(modality gap analysis)** 에 있다:
- Per-event 특성의 이론적 성능 천장을 분포 중첩(66.7% 공격이 정상 p95 이내)으로 정량적으로 증명
- 세 가지 직교 채널(Extended PCA, Temporal/Session, Query Content)의 결합으로 천장 돌파
- 각 채널이 서로 다른 공격 모달리티를 담당하는 구조적 설계

**경쟁 연구와의 비교**: 최근 ACM WWW 2025의 FFAD(Fine-grained Multi-modal Association and Frequency Domain Analysis)가 유사한 접근(다중 모달 + 주파수 도메인)을 웹 서비스에 적용했다. LogMS(Frontiers, 2024)도 다중 소스 정보 융합을 로그 이상 탐지에 적용한다. 그러나 DB 트랜잭션에 특화된 다중 모달리티 앙상블은 문헌에서 부재하다.

#### 1.1.3 SCSSAD 개념 — 잠재적으로 높은 신규성 (미구현)

Session Spectral Signature(세션 내 이벤트 특성 벡터 수열에 DWT 적용)는 연구 문서(`.omc/research/auc_breakthrough_research.md`)에서 제안되었으나 아직 구현/검증되지 않았다. 구현 시 강한 novelty claim이 가능하나, 현재 상태로는 논문에 포함 불가.

#### 1.1.4 Transfer Entropy의 DB 적용 — 중간-높은 신규성

V9에서 검증된 Transfer Entropy 기반 인과 구조 변화 탐지(p=2.9e-21)는 DB 모니터링 분야에서 거의 연구되지 않은 접근이다. 웹 검색 결과, Entropy Causal Graphs(CGAD, ACM TIST 2025)가 TE를 다변량 시계열 이상 탐지에 적용했으나, DB 트랜잭션 간 인과 관계에 특화된 적용은 발견되지 않았다.

#### 1.1.5 신규성 종합 판정

| 요소 | 신규성 수준 | 근거 |
|------|-----------|------|
| DWT/FFT/SampEn의 DB 적용 | 중간 | 네트워크에서 확립, DB는 새로운 도메인 |
| 모달리티 갭 분석 + 다채널 돌파 | **높음** | 정량적 천장 분석 + 직교 채널 설계 |
| Transfer Entropy의 DB 인과 탐지 | 중간-높음 | DB 분야 미개척, 검증 완료 |
| PCA 부분공간의 DB 전이 | 낮음 | Lakhina et al. 직접 전이 |
| SCSSAD | 높음 (잠재) | 미구현, 논문용 추가 실험 필요 |
| 9개 체계적 검증 실험 | 중간 | 방법론 비교의 폭이 강점 |

**종합**: 단일 방법론의 혁신보다는 **체계적 검증의 폭**과 **모달리티 갭 분석을 통한 성능 돌파**에 novelty가 있다. 순수 방법론 논문보다는 **시스템 논문** 또는 **실증 연구(empirical study)**로 프레이밍하는 것이 적절하다.

---

### 1.2 실험적 엄밀성 (Rigor)

#### 1.2.1 강점

| 항목 | 상세 | 평가 |
|------|------|------|
| 실험 수 | V1-V9, 9개 체계적 검증 실험 | 우수 |
| PASS/FAIL 기준 | 사전 정의된 정량적 판정 기준 | 우수 |
| 하이퍼파라미터 탐색 | 1,188개 조합 체계적 sweep | 우수 |
| 교차 검증 | LOSO 8-fold (mean AUC=0.937+/-0.039) | 우수 |
| Holdout 검증 | Val/Test 분리, Train-Test gap <1% | 우수 |
| 방법론 비교 | DWT, FFT, SampEn, MP, PCA, FAE, LSTM-AE, CUSUM, Mahalanobis 등 | 우수 |
| 공격 유형별 분석 | 15개 MITRE ATT&CK 기법별 탐지율 | 우수 |
| 실패 분석 | V6/V8 FAIL의 근본 원인 분석 포함 | 우수 |
| 합성 데이터 검증 | TabDDPM 증강의 한계를 정직하게 보고 | 우수 |

#### 1.2.2 약점

| 항목 | 문제 | 심각도 |
|------|------|--------|
| **단일 데이터셋** | DB-Forensic-Hybrid만 사용 | **높음** |
| **LOSO의 한계** | 8개 소스가 동일 시스템에서 생성 — 진정한 외부 검증 아님 | 중간 |
| **통계적 유의성 검정 부재** | AUC 차이에 대한 bootstrap CI 또는 DeLong test 없음 | **높음** |
| **누락 베이스라인** | DeepLog, LogBERT, Isolation Forest, OCSVM 비교 없음 | **높음** |
| **Breakthrough의 정보 누출 가능성** | Extended PCA의 `is_auth_failure`, `session_pattern` 등은 공격 라벨과 강한 상관 — 사실상 semi-supervised | 중간-높음 |
| **시간 범위 제한** | 정상 17시간, 공격 35시간 — 계절성/추세 검증 불가 | 중간 |

#### 1.2.3 Breakthrough 결과의 비판적 검토

AUC 0.970 달성의 핵심 특성을 면밀히 살펴보면:

- `is_auth_failure`, `is_connect_failed`: 이벤트 타입 자체가 T1110 공격의 직접적 지표
- `session_pattern` (CONNECT->CONNECT_FAILED->AUTH_FAILURE): T1110에 거의 결정론적으로 매핑
- `is_dictionary_user`: brute force 사전 공격의 직접 지표
- `has_my010926`: MY-010926 에러 코드는 99% brute force 특이적

이 특성들은 **domain knowledge에 기반한 feature engineering**이며, 이것 자체는 유효한 접근이다. 그러나 논문에서는 이것이 **unsupervised anomaly detection**이 아닌 **semi-supervised 또는 knowledge-driven detection**에 가깝다는 점을 정직하게 프레이밍해야 한다. 특히 `session_pattern`과 `is_dictionary_user`는 T1110의 정의 그 자체에 가까우므로, 이를 포함한 AUC=0.970은 "미지 공격 탐지" 능력을 증명하지 않는다.

**권장**: 논문에서는 (1) 순수 unsupervised 결과(PCA+SPE AUC=0.926)와 (2) knowledge-augmented 결과(AUC=0.970)를 명확히 분리 제시해야 한다.

#### 1.2.4 엄밀성 종합 판정

**강점이 약점을 상당히 상회한다.** 9개 실험의 체계성, 1,188개 HP sweep, LOSO 교차 검증은 탄탄한 실험 설계를 보여준다. 그러나 **단일 데이터셋**, **누락 베이스라인**, **통계적 유의성 검정 부재**는 top venue 제출 전에 반드시 보완해야 한다.

---

### 1.3 결과의 유의성 (Significance)

#### 1.3.1 절대적 성능

| 지표 | DBSignal 값 | 평가 |
|------|-----------|------|
| Unsupervised AUC | 0.926 (PCA+SPE) | 우수 |
| Knowledge-augmented AUC | 0.970 (14-dim 가중 앙상블) / 0.976 (23-dim 전체) | 매우 우수 |
| LOSO 평균 AUC | 0.937 +/- 0.039 | 안정적 |
| T1110 탐지율 | 100% (앙상블) | 최고 |
| T1190/T1213 탐지율 | 99.9% (앙상블) | 최고 |
| TPR@FPR1% | 66.3% (앙상블) | 우수 |
| F1 (Max) | 0.928 (앙상블) / 0.917 (PCA+SPE) | 우수 |
| 공격 분류 macro-F1 | 0.925 (KNN, 4-class) | 우수 |

#### 1.3.2 경쟁력 평가

DB/로그 이상 탐지 분야의 최근 성능과 비교:

| 연구 | 방법 | 데이터셋 | AUC/F1 | 비고 |
|------|------|---------|--------|------|
| DeepLog (2017) | LSTM 시퀀스 | HDFS, OpenStack | F1~0.95 | 로그 시퀀스 예측 |
| LogBERT (2021) | BERT 사전학습 | HDFS, BGL | F1~0.97 | 대규모 사전학습 |
| OneLog (2024) | CNN end-to-end | 5개 벤치마크 | F1~0.94 | 문자 수준 학습 |
| CGAD (2025) | TE + GCN | SMD, SMAP 등 | 다양 | 인과 그래프 기반 |
| **DBSignal** | **DWT/PCA/TE 앙상블** | **DB-Forensic-Hybrid** | **AUC=0.970** | **DB 특화** |

**주의**: 직접 비교는 데이터셋이 다르므로 공정하지 않다. DBSignal의 강점은 **DB 트랜잭션에 특화된 최초의 체계적 signal-domain 접근**이라는 점에 있지, 절대적 수치 우위가 아니다.

#### 1.3.3 실용적 기여

- **인사이트 1**: "해상도가 알고리즘 선택보다 중요하다" (bin_size, window_size가 성능 변동의 주 요인)
- **인사이트 2**: "PCA(선형)가 AE(비선형)를 압도한다" (46-dim 정제 특성에서)
- **인사이트 3**: "모달리티 갭이 성능 천장의 근본 원인" (per-event 66.7% 분포 중첩)
- **인사이트 4**: "Transfer Entropy가 비즈니스 로직 위반을 탐지한다" (2.39배 변화, p<0.0001)
- **인사이트 5**: "느린 EWMA(lambda=0.01)가 공격 탐지에 유리하다" (baseline이 공격을 학습하지 않아야 함)

이러한 실용적 인사이트들은 학술적 기여와 별도로 **산업계에 대한 가치**를 제공한다.

---

### 1.4 데이터셋 (Dataset)

#### 1.4.1 DB-Forensic-Hybrid 평가

| 항목 | 값 | 평가 |
|------|-----|------|
| 규모 | 14.5M 이벤트 (labeled train, 10GB) / 516K 이벤트 (normal_only, 231MB) | 중간-대 |
| 공격 기법 | 15개 MITRE ATT&CK 기법 | 우수 |
| 시간 범위 | 정상 17시간, 라벨 35시간 | **부족** |
| 이벤트 타입 | 10종 | 적절 |
| DB 종류 | 4개 (dvwa, ecommerce, banking, healthcare) | 적절 |
| 소스 IP | **모두 127.0.0.1 (loopback)** | **심각한 제약** |
| 테이블 정보 | 99.8% null | **심각한 제약** |
| 공개 여부 | **불확실** (검색 결과 미발견) | **문제** |

#### 1.4.2 데이터셋의 핵심 한계

1. **단일 소스 IP**: 모든 트래픽이 127.0.0.1에서 발생 — IP 기반 탐지 전략이 불가능하며, 실제 환경과 괴리가 있다
2. **짧은 시간 범위**: 17-35시간은 일간/주간 패턴 포착 불가 — V6(STL)의 초기 실패가 이를 증명
3. **T1110의 비중**: 전체 공격의 87.2% — 단일 공격 유형에 성능이 과도하게 의존
4. **데이터셋 공개 여부**: 웹 검색에서 "DB-Forensic-Hybrid"라는 이름의 공개 데이터셋을 찾을 수 없었다. 만약 비공개 데이터셋이라면, 재현성에 심각한 문제가 된다

#### 1.4.3 단일 데이터셋 평가의 충분성

**결론: 불충분하다.** Top venue(VLDB, SIGMOD, CCS 등)에서는 최소 2-3개 데이터셋에서의 평가를 기대한다. 다만, DB 트랜잭션 이상 탐지에 특화된 공개 벤치마크가 거의 없다는 현실적 제약이 있으므로, 다음 중 하나를 보완해야 한다:

- **추가 공개 데이터셋**: HDFS, BGL(시스템 로그) 또는 합성 DB 워크로드
- **데이터셋 공개**: DB-Forensic-Hybrid를 공개하고 벤치마크로 기여
- **다른 DB 시스템의 로그**: MySQL 외 PostgreSQL, MongoDB 등

---

### 1.5 재현가능성 (Reproducibility)

| 항목 | 상태 | 평가 |
|------|------|------|
| 코드 공개 | src/ 디렉토리에 모든 실험 코드 존재 | 우수 |
| 파라미터 문서화 | 모든 실험의 파라미터가 JSON으로 기록 | 우수 |
| 의존성 | numpy, scipy, pandas, pywavelets, sklearn, stumpy 등 표준 패키지 | 우수 |
| 데이터 공개 | **불확실** — DB-Forensic-Hybrid의 공개 가능 여부 미확인 | **문제** |
| 실험 재현 절차 | progress.md에 전체 절차 기록 | 우수 |
| 난수 시드 | seed=42 일관 사용 | 우수 |

**종합**: 코드와 절차의 재현가능성은 우수하나, **데이터셋 접근성**이 핵심 불확실성이다.

---

### 1.6 종합 판정

| 차원 | 점수 (10점) | 근거 |
|------|-----------|------|
| 신규성 | 6.5/10 | 방법론 전이 + 모달리티 갭 분석이 강점, 근본적 방법론 혁신은 제한적 |
| 실험 엄밀성 | 7.5/10 | 체계적 설계 우수, 통계 검정/베이스라인 부족 |
| 결과 유의성 | 7.0/10 | AUC 0.970 우수, 단일 데이터셋/semi-supervised 성격 주의 |
| 데이터셋 | 5.0/10 | 단일, loopback IP, 짧은 시간, 공개 여부 불확실 |
| 재현가능성 | 7.0/10 | 코드 우수, 데이터 접근성 불확실 |
| **종합** | **6.6/10** | **출판 가능하나, 보완 없이는 top venue는 어려움** |

**판정**: **조건부 출판 가능**. 보완 사항(아래 2절)을 해결하면 중상위 venue(ICDE, IEEE TDSC, CIKM 등) 투고 가능. Top venue(VLDB, SIGMOD, CCS)는 추가 데이터셋과 베이스라인이 필수.

---

## 2. 보완 필요 사항

### 2.1 필수 보완 (Must-have)

#### M1. 베이스라인 비교 추가 [노력: 2-3주]

현재 누락된 핵심 베이스라인:

| 베이스라인 | 유형 | 필요성 | 구현 난이도 |
|----------|------|--------|-----------|
| **Isolation Forest** | 전통 ML | 반드시 필요 (tabular AD 표준) | 낮음 (sklearn) |
| **One-Class SVM** | 전통 ML | 반드시 필요 | 낮음 (sklearn) |
| **DeepLog** | Deep Learning (시퀀스) | 강력히 권장 | 중간 (LSTM 구현) |
| **LogBERT** | Transformer 기반 | 권장 | 높음 (사전학습 필요) |
| **Local Outlier Factor** | 밀도 기반 | 권장 | 낮음 (sklearn) |
| **DAGMM** | Deep AE + GMM | 선택 | 중간 |

**최소**: Isolation Forest + OCSVM + DeepLog (또는 LSTM baseline)

#### M2. 통계적 유의성 검정 [노력: 1주]

- AUC 차이에 대한 **Bootstrap 95% CI** (1,000회 리샘플링)
- 또는 **DeLong test** for AUC comparison
- LOSO fold 간 **paired t-test** 또는 **Wilcoxon signed-rank test**
- 앙상블 vs 단일 채널의 McNemar test

#### M3. 추가 데이터셋 평가 [노력: 3-4주]

최소 1개 추가 데이터셋 필요. 후보:

| 데이터셋 | 유형 | 장점 | 단점 |
|---------|------|------|------|
| **HDFS** (Xu et al., 2009) | 시스템 로그 | 표준 벤치마크 | DB 특화 아님 |
| **BGL** (Blue Gene/L) | 시스템 로그 | 대규모 | DB 특화 아님 |
| **합성 DB 워크로드** | DB 로그 생성 | DB 특화 가능 | 인위적 |
| **공개 MySQL 감사 로그** | DB 로그 | 가장 관련 | 라벨 부재 |

**권장**: (1) DB-Forensic-Hybrid 공개 + (2) HDFS/BGL에서 signal-domain 방법론 적용성 검증

#### M4. Unsupervised vs Knowledge-Augmented 분리 [노력: 1주]

논문에서 두 결과를 명확히 구분:
- **순수 Unsupervised**: PCA+SPE (AUC=0.926) — 정상 데이터만으로 학습
- **Knowledge-Augmented**: 다채널 앙상블 (AUC=0.970) — 도메인 지식(event type, session pattern, error code) 활용

이 구분 없이 AUC=0.970만 보고하면 리뷰어로부터 "이것은 규칙 기반 탐지 아닌가?"라는 비판을 받을 수 있다.

### 2.2 권장 보완 (Nice-to-have)

#### N1. Ablation Study [노력: 1주]

각 채널/특성의 기여도를 체계적으로 분석:
- Channel A만, B만, C만, A+B, A+C, B+C, A+B+C
- Extended PCA의 14차원에서 각 특성 그룹 제거 실험
- 가중치 alpha(0.0~1.0) sweep의 체계적 분석

#### N2. SCSSAD 구현 [노력: 2주]

세션 내 이벤트 시퀀스에 DWT를 적용하는 SCSSAD를 구현하면 가장 강한 novelty claim이 가능하다. 이는 기존 어떤 연구에서도 시도하지 않은 접근이다.

#### N3. 더 긴 시간 범위의 데이터 수집 [노력: 수주]

최소 수주 이상의 정상 데이터를 확보하면:
- V6(STL)의 계절성 분해 효과 재검증
- 일간/주간 패턴 포착
- EWMA의 장기 적응성 검증

#### N4. 실시간 처리 성능 벤치마크 [노력: 1주]

- 이벤트당 처리 시간(latency) 측정
- 처리량(throughput) 측정
- 메모리 사용량 프로파일링
- 실시간 배포 가능성 정량화

#### N5. 설명가능성(Explainability) 분석 [노력: 1-2주]

- 각 채널이 탐지한 이상의 유형 분석
- False positive 사례 분석
- 운영자에게 제공할 경보 정보의 유용성 평가

---

## 3. 논문 방향 제안

### 3.1 Option A: "Signal-Domain Anomaly Detection for Database Transactions"

**초점**: DWT/FFT/SampEn 등 신호 변환 기법의 DB 트랜잭션 적용

**제안 제목**:
"DBSignal: Signal-Domain Transformation for Database Transaction Anomaly Detection"

**스토리라인**:
1. DB 트랜잭션 로그는 구조화된 다채널 신호로 모델링 가능 (V1 검증)
2. DWT/SampEn이 FFT보다 이상 탐지에 효과적 (V2 검증)
3. 정상 트래픽은 저차원 PCA 부분공간에 거주 (V3 검증)
4. Transfer Entropy가 트랜잭션 인과 관계 파괴를 탐지 (V9 검증)
5. 9가지 변환 방법론의 체계적 비교 및 실용 지침 제공

**장점**:
- 이론적 기반이 탄탄 (Wiener-Khinchin, Parseval, Ergodicity)
- 9개 실험의 체계성이 강점
- 신호 처리 커뮤니티에 접근 가능

**단점**:
- 방법론 자체의 혁신성이 제한적 (네트워크 도메인 전이)
- AUC=0.926 수준에서 멈추면 성능 경쟁력 부족
- 단일 데이터셋 문제 지속

**타겟 venue**: ICDE, EDBT, DASFAA (DB 시스템), IEEE TDSC (보안)
**채택 가능성**: 중간 (40-50%)
**추가 작업량**: 2-3주 (베이스라인 + 통계 검정)

---

### 3.2 Option B: "Breaking the Per-Event Detection Ceiling via Multi-Modal Ensemble"

**초점**: 모달리티 갭 분석 + 다채널 앙상블을 통한 성능 돌파

**제안 제목**:
"Beyond Per-Event Features: Multi-Modal Anomaly Detection for Database Intrusion via Modality Gap Analysis"

**스토리라인**:
1. Per-event 특성 기반 이상 탐지의 이론적 성능 천장을 정량적으로 증명 (66.7% 분포 중첩, T1110의 SPE ratio=1.7x)
2. 천장의 근본 원인은 "모달리티 갭" — per-event 특성으로 포착 불가능한 시계열/세션/쿼리 신호의 존재
3. 세 가지 직교 채널(Extended PCA, Temporal/Session, Query Content)의 설계 근거
4. AUC 0.926 -> 0.970 돌파, 주요 공격(T1110/T1190/T1213) 99%+ 탐지

**장점**:
- **가장 강한 스토리**: "왜 기존 방법이 실패하는가"를 정량적으로 분석하고 해법을 제시
- 모달리티 갭 분석은 다른 도메인에도 일반화 가능한 프레임워크
- AUC 0.970은 경쟁력 있는 결과
- 실패 분석(PCA > AE)도 흥미로운 발견

**단점**:
- Knowledge-augmented 성격을 정직하게 인정해야 함
- 단일 데이터셋 문제
- "규칙 기반 아닌가?" 비판에 대한 방어 필요

**타겟 venue**: KDD, CIKM (ML/데이터 마이닝), ACSAC, RAID (보안)
**채택 가능성**: 중간-높음 (50-60%)
**추가 작업량**: 3-4주 (베이스라인 + ablation + 통계 검정)

---

### 3.3 Option C: "Comprehensive Evaluation of Transform-Domain Methods for DB Intrusion Detection"

**초점**: 7가지 변환 방법론의 체계적 비교 평가 + 실용 지침

**제안 제목**:
"A Systematic Evaluation of Signal-Domain Methods for Database Intrusion Detection: From Wavelets to Transfer Entropy"

**스토리라인**:
1. DB 이상 탐지에 신호 처리 방법론이 적용 가능한지 체계적으로 검증
2. 7가지 방법(DWT, FFT, SampEn, Matrix Profile, PCA, Graph Spectral, Transfer Entropy)의 강점/약점 비교
3. 6가지 이상 메트릭(Z-score, Mahalanobis, Hotelling T2, Itakura-Saito, LSD, CUSUM)의 비교
4. 1,188개 하이퍼파라미터 조합의 민감도 분석
5. 실무자를 위한 방법론 선택 가이드라인

**장점**:
- 실험의 폭과 체계성이 최대 강점
- 실패 사례(V6/V8 초기 FAIL, PCA > AE)의 교훈이 커뮤니티에 가치
- 재현 가능한 벤치마크로 후속 연구 촉진
- 리뷰어가 "충분한 비교가 없다"고 비판하기 어려움

**단점**:
- 방법론적 기여(novelty)가 가장 약함 — "기존 방법을 적용했을 뿐"이라는 비판 가능
- 서베이/벤치마크 논문은 게재 난이도가 다름
- 단일 데이터셋 문제가 벤치마크 논문에서는 더 치명적

**타겟 venue**: ACM Computing Surveys, IEEE TDSC, Information Sciences, Computers & Security
**채택 가능성**: 중간 (40-50%), 저널이 적합
**추가 작업량**: 4-5주 (추가 데이터셋 + 베이스라인 + 통계 분석)

---

### 3.4 권장 방향

**1순위 권장: Option B (Multi-Modal Modality Gap Analysis)**

이유:
1. **가장 강한 novelty 스토리**: 성능 천장의 정량적 분석 -> 모달리티 갭 식별 -> 직교 채널 설계 -> 돌파는 명확하고 설득력 있는 narrative
2. **가장 높은 결과**: AUC 0.970, T1110/T1190/T1213 99%+ 탐지
3. **일반화 가능한 프레임워크**: 모달리티 갭 분석 방법론은 다른 도메인(네트워크, IoT)에도 적용 가능
4. **보안 커뮤니티에 직접 기여**: MITRE ATT&CK 매핑, 공격 유형별 분석이 실무적 가치

**권장 투고 전략**:
- **1차**: KDD 또는 CIKM (ML/데이터 마이닝)
- **2차**: ACSAC 또는 RAID (보안)
- **3차**: IEEE TDSC 또는 Computers & Security (저널)

**Option A의 요소를 Option B에 통합하는 것이 최적이다.** 즉, signal-domain 기법(V1-V9)을 배경으로 두고, 모달리티 갭 분석과 다채널 돌파를 핵심 기여로 프레이밍한다. V1-V9의 체계적 비교는 "배경 검증(Background Verification)" 섹션으로 포함한다.

---

## 4. 경쟁 논문 분석

### 4.1 신호 처리 + 이상 탐지

| 논문 | 연도 | 핵심 기법 | 데이터 | 결과 | DBSignal과의 비교 |
|------|------|---------|-------|------|-----------------|
| Barford et al. | 2002 | DWT 네트워크 트래픽 | UW traces | 질적 평가 | DBSignal의 직접적 영감, DB 도메인은 미개척 |
| WETEN | 2026 | Wavelet + null-range 보상 | 다중 벤치마크 | SOTA | 시계열 일반, DB 특화 아님 |
| DWT+DualGAT | 2024 | DWT + Graph Attention | IoT 다변량 | 우수 | IoT 특화, DB 구조 미고려 |
| MWNet | 2024 | M-band learnable wavelet | 기계 이상 | 우수 | 산업 장비 특화 |

**DBSignal의 차별점**: 기존 wavelet/signal 연구는 네트워크/IoT/산업 장비에 집중. DB 트랜잭션에 대한 체계적 적용은 문헌에서 부재.

### 4.2 DB/로그 이상 탐지

| 논문 | 연도 | 핵심 기법 | 데이터 | 결과 | DBSignal과의 비교 |
|------|------|---------|-------|------|-----------------|
| DeepLog | 2017 | LSTM 시퀀스 예측 | HDFS, OpenStack | F1~0.95 | 로그 시퀀스, signal domain 미사용 |
| LogBERT | 2021 | BERT 사전학습 | HDFS, BGL | F1~0.97 | 대규모 사전학습 필요, DB 미특화 |
| OneLog | 2024 | CNN end-to-end | 5개 벤치마크 | F1~0.94 | 문자 수준, signal domain 미사용 |
| LogMS | 2024 | 다중 소스 융합 | - | - | 유사한 다중 소스 접근, 비교 필요 |
| FFAD | 2025 | 다중 모달 + 주파수 | 웹 서비스 | - | 가장 유사, 웹 서비스 vs DB 차이 |

**DBSignal의 차별점**: (1) signal-domain 변환을 DB에 적용, (2) 모달리티 갭의 정량적 분석, (3) Transfer Entropy의 인과 구조 탐지

### 4.3 Transfer Entropy + 이상 탐지

| 논문 | 연도 | 핵심 기법 | 데이터 | DBSignal과의 비교 |
|------|------|---------|-------|-----------------|
| CGAD | 2025 | TE + GCN 인과 그래프 | SMD, SMAP 등 | TE를 그래프 구조 학습에 사용, DBSignal은 직접 이상 점수로 사용 |
| Schreiber | 2000 | Transfer Entropy 원본 | 이론 | DBSignal의 이론적 근거 |

**DBSignal의 차별점**: TE를 DB 트랜잭션 인과 관계에 직접 적용하여 비즈니스 로직 위반을 탐지하는 것은 문헌에서 거의 전무.

### 4.4 DB-Forensic-Hybrid 데이터셋

웹 검색에서 이 이름의 공개 데이터셋/논문을 찾지 못했다. 이는 두 가지 가능성을 시사한다:
1. **비공개/내부 데이터셋**: 이 경우 재현성 문제가 있으며, 공개를 적극 고려해야 한다
2. **매우 최근 생성**: 아직 인덱싱되지 않았을 수 있다

만약 이 데이터셋을 공개할 수 있다면, **데이터셋 기여(dataset contribution)**가 논문의 추가적 가치가 된다. 15개 MITRE ATT&CK 기법이 포함된 DB 트랜잭션 벤치마크는 커뮤니티에 상당한 기여이다.

### 4.5 문헌 갭(Gap) 요약

| 갭 | 상태 | DBSignal의 기여 |
|-----|------|----------------|
| DB 트랜잭션에 signal-domain 분석 | **미개척** | 최초 체계적 적용 및 검증 |
| Per-event 탐지의 이론적 한계 분석 | **부분 존재** (일반론) | 정량적 분포 중첩 분석 |
| DB에서 TE 기반 인과 이상 탐지 | **미개척** | V9에서 검증 (p=2.9e-21) |
| DB 이상 탐지 벤치마크 데이터셋 | **부족** | DB-Forensic-Hybrid 공개 시 기여 |
| Signal vs ML vs DL 체계적 비교 (DB) | **미개척** | 7가지 방법론 비교 |

---

## 5. 실행 계획 (논문 작성까지)

### 5.1 단계별 로드맵

```
Phase 1: 필수 보완 (4-6주)
├── Week 1-2: 베이스라인 구현 (IF, OCSVM, DeepLog 또는 LSTM baseline)
├── Week 2-3: 통계적 유의성 검정 (Bootstrap CI, DeLong test)
├── Week 3-4: Ablation study (채널별/특성별 기여도)
├── Week 4-5: 추가 데이터셋 실험 (HDFS/BGL 또는 합성 DB)
└── Week 5-6: Unsupervised vs Knowledge-Augmented 결과 분리

Phase 2: 논문 초안 (3-4주)
├── Week 7: Introduction + Related Work
├── Week 8: Methodology (Signal-Domain Pipeline + Modality Gap Analysis)
├── Week 9: Experiments + Results
├── Week 10: Discussion + Conclusion + Figures
└── Week 10: 내부 리뷰

Phase 3: 수정 및 투고 (2-3주)
├── Week 11-12: 리뷰 반영 수정
├── Week 12-13: Camera-ready 준비
└── Week 13: 투고
```

**총 예상 기간: 10-13주**

### 5.2 논문 구조 (Option B 기준)

```
1. Introduction
   - DB 이상 탐지의 중요성
   - Per-event 방법론의 성능 천장 문제 제기
   - 기여 요약: 모달리티 갭 분석 + 다채널 돌파

2. Related Work
   - 2.1 DB/Log Anomaly Detection (DeepLog, LogBERT, OneLog)
   - 2.2 Signal-Domain Anomaly Detection (Barford, Lakhina)
   - 2.3 Multi-Modal Ensemble Methods
   - 2.4 Transfer Entropy for Causal Analysis

3. Background: Signal-Domain Verification
   - 3.1 DB Transactions as Structured Signals (V1)
   - 3.2 Transform Method Comparison (V2: DWT, FFT, SampEn, MP)
   - 3.3 PCA Subspace Property (V3)
   - 3.4 Transfer Entropy Discovery (V9)

4. The Per-Event Detection Ceiling
   - 4.1 Distribution Overlap Analysis (66.7% overlap)
   - 4.2 T1110 Case Study (SPE ratio=1.7x)
   - 4.3 Theoretical Bound on Per-Event AUC

5. Multi-Modal Ensemble Design
   - 5.1 Channel A: Extended PCA (per-event + context)
   - 5.2 Channel B: Temporal/Session Scoring
   - 5.3 Channel C: Query Content Analysis
   - 5.4 Ensemble Strategy (Weighted, OR, Rank Fusion)

6. Experimental Evaluation
   - 6.1 Dataset: DB-Forensic-Hybrid (14.5M events, 15 ATT&CK techniques)
   - 6.2 Baselines: IF, OCSVM, PCA+SPE, DeepLog, (LogBERT)
   - 6.3 Overall Results (AUC, F1, TPR@FPR)
   - 6.4 Per-Attack-Type Analysis (15 MITRE techniques)
   - 6.5 LOSO 8-Fold Cross-Validation
   - 6.6 Ablation Study
   - 6.7 Hyperparameter Sensitivity (1,188 combinations)
   - 6.8 Statistical Significance Tests

7. Discussion
   - 7.1 Why PCA Outperforms Autoencoders (Negative Result)
   - 7.2 Resolution is More Important Than Algorithm Choice
   - 7.3 Limitations and Threats to Validity
   - 7.4 Deployment Considerations

8. Conclusion and Future Work
   - 8.1 Summary of Contributions
   - 8.2 SCSSAD: Future Direction
```

### 5.3 핵심 Figure 목록

1. **System Architecture**: 3채널 앙상블 파이프라인 다이어그램
2. **Modality Gap Visualization**: 정상-공격 SPE 분포 중첩 + 모달리티별 분리
3. **ROC Curves**: PCA vs IF vs OCSVM vs DeepLog vs Ensemble (동일 축)
4. **Per-Attack Heatmap**: 15 ATT&CK 기법 x 방법론별 탐지율
5. **LOSO Box Plot**: 8-fold AUC 분포
6. **Ablation Bar Chart**: 채널 조합별 AUC
7. **HP Sensitivity**: bin_size/window_size vs AUC (열지도)
8. **Transfer Entropy Matrix**: 정상 vs 공격 TE 행렬 비교

### 5.4 우선순위 행동 항목

| 순위 | 항목 | 예상 기간 | 영향 |
|------|------|---------|------|
| 1 | Isolation Forest + OCSVM 베이스라인 | 3-5일 | 리뷰어 핵심 요구 충족 |
| 2 | Bootstrap CI for AUC differences | 2-3일 | 통계적 엄밀성 확보 |
| 3 | Ablation study (채널별) | 3-5일 | 각 기여의 정당화 |
| 4 | DB-Forensic-Hybrid 공개 가능성 확인 | 1일 | 재현성 + 데이터셋 기여 |
| 5 | DeepLog (또는 LSTM) 베이스라인 | 5-7일 | DL 비교 필수 |
| 6 | 추가 데이터셋 (HDFS 또는 합성) | 1-2주 | 일반화 증명 |
| 7 | Unsupervised/Knowledge-Aug 분리 | 2-3일 | 정직한 프레이밍 |
| 8 | 논문 초안 작성 | 3-4주 | 최종 산출물 |

---

## 부록: 웹 검색 참고 소스

### 신호 처리 + 이상 탐지
- [WETEN: wavelet-enhanced encoding for time series AD](https://link.springer.com/article/10.1007/s11227-026-08279-x) (2026)
- [DWT + Dual Graph Attention for IoT](https://www.sciencedirect.com/science/article/abs/pii/S0167404824003808) (2024)
- [Deep Anomaly Detection in Multivariate Time Series Survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC11723367/) (2024)
- [M-band wavelet network for machine AD](https://www.sciencedirect.com/science/article/abs/pii/S088832702400387X) (2024)

### DB/로그 이상 탐지
- [DeepOP: MITRE ATT&CK Sequence Prediction](https://www.mdpi.com/2079-9292/14/2/257) (2025)
- [IDS/IPS Dataset Evaluation with MITRE ATT&CK](https://www.sciencedirect.com/science/article/pii/S0167404825004663) (2025)
- [GNN, Transformers, RL for Network Threat Detection](https://www.mdpi.com/2079-9292/14/21/4163) (2025)

### 다중 모달 + 앙상블
- [FFAD: Multi-modal Association + Frequency Domain (ACM WWW 2025)](https://dl.acm.org/doi/10.1145/3701716.3715221) (2025)
- [LogMS: multi-stage log AD with multi-source fusion](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2024.1401857/full) (2024)
- [Deep Learning for Time Series AD Survey (ACM Computing Surveys)](https://dl.acm.org/doi/full/10.1145/3691338) (2024)

### Transfer Entropy
- [Entropy Causal Graphs for Multivariate TS AD (ACM TIST)](https://dl.acm.org/doi/10.1145/3757922) (2025)
- [Entropy-Based AD for Cybersecurity Threats](https://link.springer.com/chapter/10.1007/978-3-032-09945-7_10) (2025)

### DB 포렌식
- [Where do Databases and Digital Forensics meet? (ACM SIGMOD Record)](https://dl.acm.org/doi/10.1145/3631504.3631508) (2023)
- [A Unified Forensic Model for Database Forensics](https://www.mdpi.com/2079-9292/11/9/1347) (2022)

---

**분석 작성**: 2026-03-17
**분석 상태**: 완료
**다음 단계**: 필수 보완 사항(M1-M4) 순서대로 실행 후 논문 초안 작성
