# 논문 투고 대상 학회/저널 조사

**조사일**: 2026-03-17
**논문 프로필**: Multi-modal signal-domain anomaly detection for DB transactions
**핵심 키워드**: DWT, FFT, SampEn, Transfer Entropy, PCA, anomaly detection, database security, MITRE ATT&CK

---

## 1. 추천 순위 (Top 5)

아래는 DBSignal 논문의 기여도, 현재 완성도, 마감일 실현 가능성을 종합적으로 고려한 추천 순위이다.

| 순위 | 학회/저널 | 마감일 | 적합도 | 근거 |
|------|----------|--------|--------|------|
| **1** | **RAID 2026** | 2026-04-16 | ★★★★★ | 침입탐지 특화, 실증연구 환영, B등급이지만 분야 최적합 |
| **2** | **NDSS 2027 (Cycle 1)** | 2026-04-23 | ★★★★☆ | A* 보안학회, DB 보안 주제 수용, 4월 마감 실현 가능 |
| **3** | **CIKM 2026** | 2026-05-25 | ★★★★☆ | A등급 데이터마이닝, 이상탐지 주제 적합, 여유있는 마감 |
| **4** | **IEEE TDSC** (저널) | 상시 투고 | ★★★★☆ | IF=7.94, 보안+시스템 교차분야, 마감 압박 없음 |
| **5** | **ACSAC 2026** | ~2026-06 (예상) | ★★★★☆ | 응용 보안 특화, 실용적 기여 중시, 수용율 ~24% |

### 추천 전략 요약

- **즉시 준비 가능 (4-5주 보완 후)**: RAID 2026 (4/16) 또는 NDSS 2027 Cycle 1 (4/23)
- **충분한 준비 후**: CIKM 2026 (5/25), ACSAC 2026 (~6월), ICDM 2026 (8/16)
- **병행 투고 (저널)**: IEEE TDSC 또는 Computers & Security (상시)

---

## 2. Security 학회

### 2.1 ACM CCS 2026 (Computer and Communications Security)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 33rd ACM Conference on Computer and Communications Security |
| **등급** | CORE A* / CCF A |
| **마감일 (Cycle 1)** | ~~2026-01-14~~ (종료) |
| **마감일 (Cycle 2)** | **2026-04-29** (초록: 04-22) |
| **학회 일시** | 2026-11-15 ~ 11-19 |
| **장소** | The Hague, Netherlands |
| **페이지 제한** | 12 pages (references 제외) |
| **리뷰 기간** | ~4개월 |
| **수용율** | ~20% (역대 평균) |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: 최정상 보안 학회로, DB 보안 및 침입탐지 주제를 포함한다.

**부적합 이유**: CCS는 방법론의 근본적 혁신(cryptographic, systems-level)을 기대하는 경향이 강하다. DBSignal의 "기존 기법의 도메인 전이" 성격은 novelty 기준을 충족하기 어려울 수 있다. 또한 단일 데이터셋 문제는 top venue에서 치명적 약점이 된다. Cycle 2 마감(4/29)까지 필수 보완(베이스라인, 통계 검정, 추가 데이터셋)을 완료하기는 시간적으로 빠듯하다.

**권장**: 현재 상태로는 비추천. 추가 데이터셋 + 베이스라인 보완 후 CCS 2027 Cycle 1을 목표로 삼는 것이 현실적이다.

---

### 2.2 USENIX Security 2026

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 35th USENIX Security Symposium |
| **등급** | CORE A* / CCF A |
| **마감일 (Cycle 1)** | ~~2025-08-26~~ (종료) |
| **마감일 (Cycle 2)** | ~~2026-02-05~~ (종료) |
| **학회 일시** | 2026-08-12 ~ 08-14 |
| **장소** | Baltimore, MD, USA |
| **페이지 제한** | 13 pages (references/appendix 제외) |
| **리뷰 기간** | ~5개월 |
| **수용율** | ~17-18% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: 시스템 보안 연구에 강점이 있는 top venue.

**부적합 이유**: 두 Cycle 모두 마감. USENIX Security 2027을 노려야 하며, 마감은 2026년 8-9월경으로 예상된다.

**권장**: USENIX Security 2027 (예상 마감: 2026-08~09) 장기 목표로 설정.

---

### 2.3 NDSS 2027 (Network and Distributed System Security)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | Network and Distributed System Security Symposium 2027 |
| **등급** | CORE A* / CCF A |
| **마감일 (Cycle 1)** | **2026-04-23** (초록: 04-16) |
| **마감일 (Cycle 2)** | **2026-08-06** (초록: 07-30) |
| **학회 일시** | 2027-02-23 ~ 02-27 |
| **장소** | San Diego, CA, USA |
| **페이지 제한** | 13 pages (통상) |
| **리뷰 기간** | Cycle 1: ~2.5개월 (통보 07-02), Cycle 2: ~2.5개월 (통보 10-22) |
| **수용율** | ~17-20% |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 네트워크/시스템 보안에서 이상탐지 연구를 활발히 수용한다. DB 트랜잭션 모니터링은 분산 시스템 보안의 중요 주제이며, MITRE ATT&CK 매핑이 실용적 가치를 제공한다. Cycle 1 (4/23) 또는 Cycle 2 (8/6) 중 선택 가능.

**부적합 이유**: A* 학회이므로 novelty 기준이 높다. 단일 데이터셋은 약점이 될 수 있으나, SMD 벤치마크 실험이 보완한다.

**권장**: **강력 추천 (Cycle 2)**. Cycle 1(4/23)은 시간이 촉박하므로, Cycle 2(8/6)를 주 목표로 삼되, 보완 작업이 빠르게 진행되면 Cycle 1도 고려 가능. 약 5주간 필수 보완(M1-M4) 집중 후 투고.

---

### 2.4 ACSAC 2026 (Annual Computer Security Applications Conference)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | Annual Computer Security Applications Conference 2026 |
| **등급** | CORE A / CCF B |
| **마감일** | **~2026-06월 초** (예상, 2025년 기준 05-30) |
| **학회 일시** | 2026-12-07 ~ 12-11 |
| **장소** | Los Angeles, CA, USA |
| **페이지 제한** | 10 pages (통상) |
| **리뷰 기간** | ~3-4개월 |
| **수용율** | ~24% |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: "응용 보안"에 특화된 학회로, 실용적 시스템/방법론을 높이 평가한다. DBSignal의 체계적 검증(9개 실험, 1,188 HP 조합)과 실용적 인사이트(해상도 > 알고리즘, PCA > AE 등)가 강점이 된다. 수용율(~24%)이 top venue보다 높아 채택 가능성이 상대적으로 우수하다.

**부적합 이유**: B등급 학회이므로 연구 임팩트 측면에서 제한적.

**권장**: **강력 추천**. NDSS/CCS 불채택 시 2차 투고 대상으로 적합. 또는 보완 작업 완료 후 직접 투고도 고려.

---

### 2.5 RAID 2026 (Research in Attacks, Intrusions and Defenses)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 29th International Symposium on Research in Attacks, Intrusions and Defenses |
| **등급** | CORE B / CCF B |
| **마감일** | **2026-04-16** (AoE) |
| **학회 일시** | 2026-10-11 ~ 10-14 |
| **장소** | Lancaster, UK |
| **페이지 제한** | 18 pages (LNCS format, 통상) |
| **리뷰 기간** | ~3-4개월 |
| **수용율** | ~25-30% |
| **DBSignal 적합도** | ★★★★★ (매우 높음) |

**적합 이유**: 침입탐지에 특화된 학회로, DBSignal의 주제와 완벽히 일치한다. 신호 처리 기반 이상탐지, MITRE ATT&CK 매핑, 다채널 앙상블 등 모든 기여가 RAID의 범위에 포함된다. 실증 연구를 환영하며, 단일 데이터셋 문제에 대해 top venue보다 관대할 수 있다. 마감(4/16)까지 약 4주의 준비 기간이 있다.

**부적합 이유**: B등급이라 학술적 임팩트가 제한적. 그러나 침입탐지 커뮤니티에서의 가시성은 높다.

**권장**: **최우선 추천**. 분야 적합도가 가장 높고, 마감이 실현 가능하며, 수용율도 합리적이다. 현재 상태에서 최소한의 보완(통계 검정 + IF/OCSVM 베이스라인)만으로도 투고 가능.

---

### 2.6 DIMVA 2026 (Detection of Intrusions and Malware, and Vulnerability Assessment)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 23rd Conference on Detection of Intrusions and Malware & Vulnerability Assessment |
| **등급** | CORE B / CCF C |
| **마감일 (Cycle 2)** | **2026-02-11** (종료) |
| **포스터 마감** | **2026-04-27** (rolling) |
| **학회 일시** | 2026-07-01 ~ 07-03 |
| **장소** | Chania, Greece |
| **페이지 제한** | 20 pages (LNCS format) |
| **리뷰 기간** | ~2-3개월 |
| **수용율** | ~30% |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 멀웨어/침입탐지에 특화. DBSignal의 주제와 잘 맞는다.

**부적합 이유**: Paper submission Cycle 2(2/11)가 이미 종료. 포스터(4/27 rolling)만 가능하며, 포스터는 full paper 성과로 인정받기 어렵다.

**권장**: 포스터 투고를 통한 예비 발표 고려. 또는 DIMVA 2027을 장기 목표로 설정.

---

### 2.7 AsiaCCS 2026 (ACM ASIA Conference on Computer and Communications Security)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 21st ACM ASIA Conference on Computer and Communications Security |
| **등급** | CORE A / CCF C |
| **마감일 (Cycle 2)** | ~~2025-12-12~~ (종료) |
| **학회 일시** | 2026년 (IIT Kharagpur, India) |
| **페이지 제한** | 12 pages (ACM format, references 제외) |
| **리뷰 기간** | ~3개월 |
| **수용율** | ~20-25% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: 아시아 보안 학회로, 실증적 보안 연구를 수용한다.

**부적합 이유**: 두 Cycle 모두 마감 종료.

**권장**: AsiaCCS 2027을 장기 목표로 설정 (예상 마감: 2026년 8-12월).

---

## 3. ML/Data Mining 학회

### 3.1 KDD 2026 (Knowledge Discovery and Data Mining)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | ACM SIGKDD Conference on Knowledge Discovery and Data Mining 2026 |
| **등급** | CORE A* / CCF A |
| **마감일 (Cycle 1)** | ~~2025-07-31~~ (종료) |
| **마감일 (Cycle 2)** | ~~2026-02-01~~ (종료, 추정) |
| **학회 일시** | 2026-08-09 ~ 08-13 |
| **장소** | Jeju, Korea |
| **페이지 제한** | 9 pages (references 제외) |
| **리뷰 기간** | ~4개월 |
| **수용율** | ~20% (Research Track) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 이상탐지(anomaly detection)가 핵심 주제 중 하나. 모달리티 갭 분석 + 다채널 앙상블 스토리가 KDD에 적합. Applied Data Science Track도 고려 가능.

**부적합 이유**: 두 Cycle 모두 마감 종료. KDD 2027을 목표로 해야 한다.

**권장**: KDD 2027 Cycle 1 (예상 마감: 2026년 7-8월) 장기 목표. 그때까지 추가 데이터셋 + 베이스라인 + ablation 보완 완료.

---

### 3.2 CIKM 2026 (Conference on Information and Knowledge Management)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 35th ACM International Conference on Information and Knowledge Management |
| **등급** | CORE A / CCF B |
| **초록 마감** | **2026-05-18** |
| **논문 마감** | **2026-05-25** |
| **통보** | 2026-08-06 |
| **학회 일시** | 2026-10-26 ~ 10-30 |
| **장소** | Rome, Italy |
| **페이지 제한** | 9 pages (short: 4 pages) |
| **리뷰 기간** | ~2.5개월 |
| **수용율** | ~25% (full paper) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 정보 관리 + 데이터 마이닝의 교차 분야 학회로, DB 이상탐지 주제가 자연스럽다. 이상탐지, 시계열 분석, 앙상블 방법론 모두 CIKM의 범위에 포함. 마감(5/25)까지 약 10주의 여유가 있어 필수 보완(M1-M4) 전체를 완료할 수 있다. 수용율(~25%)도 합리적.

**부적합 이유**: A* 대비 임팩트가 낮지만, B등급 학회 중에서는 최상위.

**권장**: **강력 추천**. 마감까지 충분한 준비 시간이 있고, 주제 적합도가 높다. NDSS와 병행하여 준비 가능 (투고 시점이 겹치지 않음).

---

### 3.3 ICDM 2026 (IEEE International Conference on Data Mining)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | IEEE International Conference on Data Mining 2026 |
| **등급** | CORE A* / CCF B |
| **마감일** | **2026-08-16** (예상) |
| **학회 일시** | 2026-11-12 ~ 11-15 |
| **장소** | Shenyang, China |
| **페이지 제한** | 8 pages (regular), 4 pages (short) |
| **리뷰 기간** | ~2-3개월 |
| **수용율** | ~20% (regular paper) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 데이터 마이닝 top venue. 이상탐지가 핵심 주제. 마감(8/16)까지 약 5개월의 충분한 준비 기간.

**부적합 이유**: 8 pages로 제한이 빡빡하여 9개 실험의 체계적 비교를 충분히 서술하기 어려울 수 있다.

**권장**: NDSS/CIKM 이후 3차 대안으로 적합. 또는 CIKM/NDSS 불채택 시 빠른 재투고 가능.

---

### 3.4 ECML-PKDD 2026 (European Conference on Machine Learning)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases 2026 |
| **등급** | CORE A / CCF B |
| **마감일 (Cycle 1)** | ~~2025-10-30~~ (종료) |
| **마감일 (Cycle 2)** | ~~2026-01-15~~ (종료) |
| **학회 일시** | 2026-09-07 ~ 09-11 |
| **장소** | Naples, Italy |
| **페이지 제한** | 16 pages (LNCS format) |
| **리뷰 기간** | Journal track — acceptance by 2026-07-15 |
| **수용율** | ~25% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: ML 방법론 + 응용을 모두 다루며, 이상탐지가 주요 주제.

**부적합 이유**: 두 Cycle 모두 마감 종료.

**권장**: ECML-PKDD 2027을 장기 목표로 설정.

---

### 3.5 AAAI 2027

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 41st AAAI Conference on Artificial Intelligence |
| **등급** | CORE A* / CCF A |
| **초록 마감** | **2026-07-25** |
| **논문 마감** | **2026-08-01** |
| **학회 일시** | 2027-02-16 ~ 02-23 |
| **장소** | Montreal, Quebec, Canada |
| **페이지 제한** | 7 pages + 1 page references (통상) |
| **리뷰 기간** | ~3개월 (통보: 2026-11-03) |
| **수용율** | ~23-25% |
| **DBSignal 적합도** | ★★☆☆☆ (낮음) |

**적합 이유**: AI 최정상 학회, 이상탐지를 Applied ML 트랙에서 수용.

**부적합 이유**: AAAI는 알고리즘적 혁신을 강하게 기대한다. DBSignal은 기존 방법론의 도메인 전이/조합이므로 novelty 기준에 미달할 가능성이 높다. 7 pages 제한은 DBSignal의 체계적 실험을 담기에 매우 부족.

**권장**: 비추천. ML 방법론 혁신이 부족하다.

---

### 3.6 IJCAI-ECAI 2026

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 35th International Joint Conference on Artificial Intelligence (joint with ECAI) |
| **등급** | CORE A* / CCF A |
| **마감일** | ~~2026-01-19~~ (종료) |
| **학회 일시** | 2026-08-15 ~ 08-21 |
| **장소** | Bremen, Germany |
| **페이지 제한** | 7 pages + 2 pages references |
| **수용율** | ~15-20% |
| **DBSignal 적합도** | ★★☆☆☆ (낮음) |

**적합 이유**: AI 전반을 다루며, 응용 AI 트랙이 존재.

**부적합 이유**: 마감 종료. 또한 AAAI와 동일한 이유로 novelty 기준 미달 우려.

**권장**: 비추천.

---

### 3.7 SDM 2026 (SIAM International Conference on Data Mining)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | SIAM International Conference on Data Mining 2026 |
| **등급** | CORE A / CCF B |
| **마감일** | 미확인 (학회: 2026-11-19~20) |
| **학회 일시** | 2026-11-19 ~ 11-20 |
| **장소** | Salt Lake City, UT, USA |
| **페이지 제한** | 9 pages (통상) |
| **수용율** | ~25% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: 데이터 마이닝 전문 학회. 이상탐지 주제 수용.

**부적합 이유**: 정확한 마감일 미확인. 통상 학회 6개월 전(~5월)이 마감이나, 공식 CFP를 확인해야 한다.

**권장**: 마감일 확인 후 고려. CIKM/ICDM과 유사한 tier이므로 대안으로 적합.

---

## 4. Database 학회

### 4.1 VLDB 2026/2027 (Very Large Data Bases)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 52nd International Conference on Very Large Data Bases |
| **등급** | CORE A* / CCF A |
| **마감일** | **매월 1일** rolling (PVLDB Volume 19) |
| **VLDB 2026 마감** | **2026-06-15** (이 날짜까지 accepted된 논문이 VLDB 2026에 발표) |
| **VLDB 2027 마감** | 2026-06-15 이후 accepted 논문은 VLDB 2027으로 이월 |
| **학회 일시 (2026)** | 2026-08-31 ~ 09-04 |
| **장소 (2026)** | Boston, MA, USA |
| **페이지 제한** | 12 pages (references 제외) |
| **리뷰 기간** | ~1.5개월 (매월 제출, 다음달 15일 통보) |
| **수용율** | ~25% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: DB 최정상 학회. 매월 rolling deadline으로 마감 압박이 적다. DB 트랜잭션 모니터링/이상탐지가 범위에 포함.

**부적합 이유**: VLDB는 DB 시스템 자체의 혁신(쿼리 최적화, 스토리지, 인덱싱 등)에 집중하는 경향이 강하다. DBSignal은 "DB 위의 보안 분석"이므로, DB 커뮤니티보다 보안/ML 커뮤니티에 더 적합하다. 또한 추가 데이터셋 없이는 게재 가능성이 낮다.

**권장**: 조건부 추천. DB 시스템 + 보안 교차 논문으로 프레이밍하되, 추가 데이터셋(최소 1개)과 베이스라인 완비가 전제. 5월 1일 제출 시 6월 15일 전 통보 가능 (VLDB 2026 발표). 그러나 보안 학회가 더 적합하므로 우선순위는 낮다.

---

### 4.2 SIGMOD 2027

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 2027 ACM SIGMOD/PODS Conference |
| **등급** | CORE A* / CCF A |
| **마감일 (Round 1)** | **2026-01-17** (종료) |
| **마감일 (Round 2)** | **2026-04-17** |
| **마감일 (Round 3)** | **2026-07-17** |
| **마감일 (Round 4)** | **2026-10-17** |
| **학회 일시** | 2027-06-13 ~ 06-19 |
| **장소** | Huntington Beach, CA, USA |
| **페이지 제한** | 12 pages + 4 pages references (통상) |
| **리뷰 기간** | ~3-4개월 per round |
| **수용율** | ~20% |
| **DBSignal 적합도** | ★★☆☆☆ (낮음) |

**적합 이유**: DB 최정상 학회. 다수의 rolling round 제공.

**부적합 이유**: VLDB와 동일한 이유로, DB 시스템 혁신보다는 보안 분석에 가까운 DBSignal과의 적합도가 낮다. SIGMOD는 쿼리 처리, 데이터 관리 시스템에 더 집중한다.

**권장**: 비추천. 보안 또는 ML 학회가 더 적합.

---

### 4.3 ICDE 2027 (International Conference on Data Engineering)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | IEEE International Conference on Data Engineering 2027 |
| **등급** | CORE A / CCF A |
| **마감일** | 미발표 (ICDE 2026은 2025-11월 마감) |
| **학회 일시** | 미정 (통상 4-5월) |
| **페이지 제한** | 12 pages (통상) |
| **리뷰 기간** | ~3-4개월 |
| **수용율** | ~20-25% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: VLDB/SIGMOD 다음 tier의 DB 학회로, 데이터 엔지니어링 + 응용에 더 개방적. DBSignal의 "DB 트랜잭션 분석 파이프라인"이 data engineering으로 프레이밍 가능.

**부적합 이유**: 아직 CFP 미발표. 예상 마감은 2026년 10-11월경.

**권장**: 장기 대안으로 보류. 보안/ML 학회 불채택 시 고려.

---

### 4.4 EDBT 2027 (Extending Database Technology)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 30th International Conference on Extending Database Technology |
| **등급** | CORE B / CCF B |
| **마감일 (Cycle 1)** | ~~2026-03-10~~ (종료) |
| **마감일 (Cycle 2)** | **2026-09-10** (초록: 09-03) |
| **학회 일시** | 2027-04-06 ~ 04-09 |
| **장소** | Lille, France |
| **페이지 제한** | 12 pages (통상) |
| **리뷰 기간** | ~3개월 (통보: 2026-12-01) |
| **수용율** | ~25-30% |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: DB 학회 중 응용 연구에 가장 개방적. Cycle 2(9/10) 마감 이용 가능.

**부적합 이유**: B등급으로 임팩트 제한적. 보안/ML 학회가 더 적합.

**권장**: RAID/CIKM 불채택 시 대안.

---

## 5. 저널

### 5.1 IEEE TDSC (Transactions on Dependable and Secure Computing)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | IEEE Transactions on Dependable and Secure Computing |
| **출판사** | IEEE |
| **Impact Factor** | **7.94** (2024, JCR) |
| **CiteScore** | 13.5 |
| **SJR** | Q1 |
| **투고** | **상시** (continuous submission) |
| **리뷰 기간** | 3-6개월 (초기 결정), 수정 후 재심 포함 6-12개월 |
| **페이지 제한** | 14 pages (regular), 6 pages (short) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 보안 + 시스템 신뢰성의 교차 분야에 특화. DBSignal의 "DB 트랜잭션 모니터링을 통한 침입탐지"가 정확히 TDSC의 범위에 부합. IF=7.94로 보안 분야 상위 저널. 마감 압박 없이 충분히 보완 후 투고 가능. 14 pages로 9개 실험 전체를 상세히 기술 가능.

**부적합 이유**: 리뷰 기간이 길어(6-12개월) 출판까지 시간이 오래 걸린다.

**권장**: **강력 추천 (학회와 병행)**. 학회 투고와 동시에 준비하되, 학회 결과를 보고 저널 투고를 결정. 또는 학회 불채택 시 확장판을 TDSC에 투고.

---

### 5.2 IEEE TKDE (Transactions on Knowledge and Data Engineering)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | IEEE Transactions on Knowledge and Data Engineering |
| **출판사** | IEEE |
| **Impact Factor** | **10.4** (2025, JCR) |
| **SJR** | Q1 |
| **투고** | **상시** |
| **리뷰 기간** | 3-6개월 (초기), 6-12개월 (최종) |
| **페이지 제한** | 14 pages (regular) |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: IF=10.4로 매우 높은 영향력. 데이터 마이닝 + 이상탐지 주제 수용.

**부적합 이유**: TKDE는 data management/mining 알고리즘에 집중. DBSignal은 보안 응용에 가깝기 때문에 TDSC가 더 적합.

**권장**: TDSC의 대안. 모달리티 갭 분석 + 앙상블 방법론을 data mining 관점으로 프레이밍할 경우 고려.

---

### 5.3 ACM TIST (Transactions on Intelligent Systems and Technology)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | ACM Transactions on Intelligent Systems and Technology |
| **출판사** | ACM |
| **Impact Factor** | **6.6** (2025, JCR) |
| **SJR** | Q1 |
| **투고** | **상시** |
| **리뷰 기간** | 3-6개월 |
| **페이지 제한** | ~25 pages (ACM format) |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: Intelligent Systems 전반을 다루며, 이상탐지가 범위에 포함. 최근 CGAD(Entropy Causal Graphs) 논문이 TIST에 게재되어, Transfer Entropy 기반 접근의 선례가 존재.

**부적합 이유**: IF가 TDSC/TKDE보다 낮고, 보안 특화가 아님.

**권장**: 3순위 저널 대안.

---

### 5.4 Computers & Security (Elsevier)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | Computers & Security |
| **출판사** | Elsevier |
| **Impact Factor** | **5.4** (JCR) / **7.98** (Scopus 기준) |
| **CiteScore** | 10.1 |
| **SJR** | Q1 |
| **투고** | **상시** |
| **리뷰 기간** | 2-4개월 (초기), 4-8개월 (최종) |
| **페이지 제한** | 제한 없음 (통상 15-25 pages) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: 컴퓨터 보안 전문 저널로 가장 넓은 범위를 수용. 실증적 보안 연구, 이상탐지, DB 보안 모두 범위에 포함. 페이지 제한 없이 전체 실험을 상세히 기술 가능. TDSC보다 리뷰 속도가 빠른 편.

**부적합 이유**: IF가 TDSC보다 낮다.

**권장**: 추천 (TDSC 대안). 빠른 출판을 원하거나, TDSC 불채택 시 좋은 대안.

---

### 5.5 Journal of Information Security and Applications (Elsevier)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | Journal of Information Security and Applications |
| **출판사** | Elsevier |
| **Impact Factor** | **3.7** (JCR) |
| **SJR** | Q1 |
| **투고** | **상시** |
| **리뷰 기간** | 2-4개월 |
| **DBSignal 적합도** | ★★★☆☆ (중간) |

**적합 이유**: 정보 보안 응용에 특화. DBSignal의 실용적 측면을 강조할 수 있다.

**부적합 이유**: IF=3.7로 상대적으로 낮다. TDSC나 Computers & Security보다 임팩트가 제한적.

**권장**: 최종 대안. TDSC, C&S 모두 불채택 시 고려.

---

## 6. 워크숍

### 6.1 AISec 2026 (Workshop on Artificial Intelligence and Security)

| 항목 | 내용 |
|------|------|
| **정식 명칭** | 19th ACM Workshop on Artificial Intelligence and Security |
| **병행 학회** | ACM CCS 2026 |
| **마감일** | 미발표 (통상 CCS 2-3개월 전, ~2026-08 예상) |
| **학회 일시** | CCS 2026과 동일 (2026-11월) |
| **장소** | The Hague, Netherlands |
| **페이지 제한** | 12 pages (통상) |
| **DBSignal 적합도** | ★★★★☆ (높음) |

**적합 이유**: AI + 보안 교차 분야의 대표적 워크숍. DBSignal의 ML 기반 이상탐지가 정확히 이 범위에 해당. CCS 본학회보다 수용 기준이 완화되어 있어, 채택 가능성이 더 높다. CCS 커뮤니티에 예비 발표 기회를 제공.

**부적합 이유**: 워크숍 논문은 full paper보다 학술적 인정도가 낮다.

**권장**: CCS 본학회가 어려운 경우 좋은 대안. 또는 full paper와 별도로 포지션 페이퍼를 투고하여 가시성을 확보하는 전략.

---

### 6.2 DSML / MLSys Workshops

| 항목 | 내용 |
|------|------|
| **마감일** | 학회별 상이, 통상 본학회 2-3개월 전 |
| **DBSignal 적합도** | ★★☆☆☆ (낮음) |

**적합 이유**: ML 시스템 워크숍에서 실용적 파이프라인을 발표할 수 있다.

**부적합 이유**: DBSignal의 핵심 기여는 보안/이상탐지이므로, ML 시스템 워크숍보다 보안 워크숍이 더 적합.

**권장**: 우선순위 낮음. AISec이 더 적합.

---

## 7. 마감일 타임라인

아래는 2026-03-17 이후 투고 가능한 학회/저널을 마감일 순으로 정리한 것이다.

```
2026-03-17 현재
    |
    v
[2026-04-16] RAID 2026 ........................ ★★★★★ 최우선
[2026-04-17] SIGMOD 2027 Round 2 .............. ★★☆☆☆
[2026-04-23] NDSS 2027 Cycle 1 ................ ★★★★☆ (촉박)
[2026-04-27] DIMVA 2026 (포스터만) ............. ★★☆☆☆
[2026-04-29] ACM CCS 2026 Cycle 2 ............. ★★★☆☆
    |
[2026-05-18] CIKM 2026 (초록) ................. ★★★★☆
[2026-05-25] CIKM 2026 (논문) ................. ★★★★☆
[2026-05 ~ 06] ACSAC 2026 (예상) ............... ★★★★☆
    |
[2026-06-15] VLDB 2026 (마지막 rolling) ........ ★★★☆☆
    |
[2026-07-17] SIGMOD 2027 Round 3 .............. ★★☆☆☆
[2026-07-25] AAAI 2027 (초록) ................. ★★☆☆☆
[2026-08-01] AAAI 2027 (논문) ................. ★★☆☆☆
[2026-08-06] NDSS 2027 Cycle 2 ................ ★★★★☆ 추천
[2026-08 경] AISec 2026 (예상) ................. ★★★★☆
[2026-08-16] ICDM 2026 ....................... ★★★★☆
    |
[2026-09-10] EDBT 2027 Cycle 2 ................ ★★★☆☆
[2026-10-17] SIGMOD 2027 Round 4 .............. ★★☆☆☆
    |
[상시 투고]  IEEE TDSC ......................... ★★★★☆
[상시 투고]  IEEE TKDE ......................... ★★★☆☆
[상시 투고]  Computers & Security .............. ★★★★☆
[상시 투고]  ACM TIST .......................... ★★★☆☆
[상시 투고]  JISA .............................. ★★★☆☆
[매월 1일]   VLDB 2027 (rolling) ............... ★★★☆☆
```

---

## 8. 권장 전략

### 8.1 시나리오별 투고 전략

#### 시나리오 A: 최소 보완 후 빠른 투고 (4-5주)

**목표**: RAID 2026 (마감: 2026-04-16)

**필요 보완**:
- [M2] Bootstrap CI + DeLong test (1주)
- [M1 일부] Isolation Forest + OCSVM 베이스라인 (1주)
- [M4] Unsupervised vs Knowledge-Augmented 분리 (1주)
- 논문 초안 작성 (2-3주, 병행)

**장점**: 가장 빠른 출판 경로. 분야 적합도 최고.
**단점**: 추가 데이터셋 보완 없이 투고. B등급 학회.

#### 시나리오 B: 충분한 보완 후 상위 학회 투고 (8-10주)

**목표**: CIKM 2026 (마감: 2026-05-25) + NDSS 2027 Cycle 2 (마감: 2026-08-06)

**필요 보완**:
- [M1] 전체 베이스라인 (IF, OCSVM, LSTM baseline) — 2-3주
- [M2] 통계 검정 — 1주
- [M3] SMD 벤치마크 결과 통합 (이미 완료, 정리만) — 1주
- [M4] 결과 분리 — 1주
- [N1] Ablation study — 1-2주
- 논문 작성 — 3-4주 (병행)

**장점**: A등급 이상 학회에 충분한 품질. 두 학회에 순차적 시도 가능.
**단점**: 시간 투자가 크다.

#### 시나리오 C: 학회 + 저널 병행

**목표**: RAID 2026 (short-term) + IEEE TDSC (long-term)

**전략**:
1. RAID 2026에 컨퍼런스 버전 투고 (4월, 최소 보완)
2. 채택 시: 확장판을 IEEE TDSC에 저널 논문으로 투고 (추가 데이터셋 + 전체 베이스라인 포함)
3. 불채택 시: 리뷰 피드백 반영 후 CIKM 또는 NDSS에 재투고

**장점**: 빠른 출판과 높은 임팩트를 모두 달성 가능.
**단점**: 두 번의 논문 작성 노력이 필요.

---

### 8.2 최종 권장: 시나리오 C (학회 + 저널 병행)

**1단계 (즉시 ~ 4월 중순)**:
- RAID 2026에 투고 (마감: 04-16)
- 최소 보완: 통계 검정, IF/OCSVM 베이스라인, 결과 분리
- SMD 벤치마크 결과(이미 완료)를 cross-domain validation으로 포함

**2단계 (4월 ~ 5월)**:
- RAID 결과와 무관하게 CIKM 2026 준비 (마감: 05-25)
- RAID 버전에서 ML/데이터마이닝 관점으로 재프레이밍
- Ablation study 추가

**3단계 (5월 ~ 8월)**:
- NDSS 2027 Cycle 2 준비 (마감: 08-06)
- 추가 데이터셋(HDFS/BGL 또는 합성 DB) 실험 완료
- DeepLog/LSTM 베이스라인 추가
- 보안 커뮤니티 관점으로 재프레이밍

**4단계 (병행)**:
- IEEE TDSC에 확장 저널 논문 투고
- 학회 버전의 2배 분량으로 전체 실험 상세 기술
- 학회 리뷰 피드백 반영

---

### 8.3 논문 버전별 프레이밍

| 버전 | 대상 학회 | 프레이밍 | 강조점 |
|------|----------|---------|--------|
| **Security** | RAID, NDSS, CCS, ACSAC | DB 침입탐지 시스템 | MITRE ATT&CK, 공격 유형별 탐지, 실용적 배포 |
| **Data Mining** | CIKM, KDD, ICDM | 다중 모달 이상탐지 방법론 | 모달리티 갭 분석, 앙상블 설계, 방법론 비교 |
| **DB Systems** | VLDB, ICDE, EDBT | DB 트랜잭션 모니터링 파이프라인 | 신호 변환, 시스템 아키텍처, 처리 성능 |
| **Journal** | IEEE TDSC, C&S | 종합 (위 모든 관점 통합) | 9개 실험 전체, 상세 분석, 재현가능성 |

---

### 8.4 주의사항

1. **이중 투고 금지**: 동일 논문을 동시에 두 학회에 투고하는 것은 학술 윤리 위반이다. 순차적으로 투고하거나, 상당히 다른 버전(>30% 차이)을 각각 투고해야 한다.
2. **학회 -> 저널 확장**: 학회 논문의 확장 저널 논문은 일반적으로 허용되지만, 저널 규정을 반드시 확인해야 한다. IEEE TDSC는 학회 논문의 확장판(최소 30% 신규 내용)을 수용한다.
3. **ArXiv 선공개**: 학회 투고 전 ArXiv에 preprint를 공개하는 것은 대부분의 학회에서 허용된다 (CCS, NDSS, RAID 모두 허용). 선점(priority) 확보와 커뮤니티 피드백 수집에 유리하다.

---

**조사 상태**: 완료
**다음 단계**: 시나리오 C에 따라 RAID 2026 투고 준비 착수 (마감까지 약 30일)
